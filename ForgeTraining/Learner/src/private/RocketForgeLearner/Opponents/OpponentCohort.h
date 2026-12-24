#pragma once

#include <RocketForgeLearner/Versions/PolicyVersionManager.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace RocketForge {
	/** Tracks one opponent category's share with a bounded, exponentially-decayed sample history. */
	class OpponentSampleTracker {
	public:
		OpponentSampleTracker(float targetFraction, uint64_t sampleWindow) :
				_targetFraction(std::clamp(targetFraction, 0.f, 1.f)),
				_sampleWindow(std::max<uint64_t>(sampleWindow, 1)) {}

		void Reset() {
			_categorySamples = 0;
			_totalSamples = 0;
		}

		/** Adds samples, then scales both counts down so the history never holds more than sampleWindow samples. */
		void AddSamples(uint64_t category, uint64_t total);

		float GetSampleFraction() const { return _totalSamples > 0 ? (float)(_categorySamples / _totalSamples) : 0.f; }

		float GetTargetFraction() const { return _targetFraction; }

	private:
		float _targetFraction;
		double _sampleWindow;
		double _categorySamples = 0;
		double _totalSamples = 0;
	};

	/** Tracks timestep rotation boundaries and retains rotations delayed by draining episodes. */
	class OpponentRotationClock {
	public:
		explicit OpponentRotationClock(uint64_t intervalTimesteps) : _intervalTimesteps(intervalTimesteps) {
			if (intervalTimesteps == 0)
				throw std::invalid_argument("Opponent rotation interval must be positive");
		}

		/** Adds one pending rotation per interval boundary crossed since the last call; the first call only anchors the interval. */
		void Observe(uint64_t totalTimesteps);

		bool IsPending() const { return _pendingRotations > 0; }

		/** Marks one pending rotation done; does nothing when none is pending. */
		void ConsumeOne() {
			if (_pendingRotations > 0)
				_pendingRotations--;
		}

		void ClearPending() { _pendingRotations = 0; }

		uint64_t GetPendingCount() const { return _pendingRotations; }

		/** The next interval boundary; before the first Observe, the first boundary after timestep 0. */
		uint64_t GetNextRotationTimestep() const {
			return _initialized ? (_lastObservedBucket + 1) * _intervalTimesteps : _intervalTimesteps;
		}

	private:
		uint64_t _intervalTimesteps;
		uint64_t _lastObservedBucket = 0;
		uint64_t _pendingRotations = 0;
		bool _initialized = false;
	};

	/** Selectable versions can rotate while an active episode finishes with the retired version. */
	template <typename Key>
	class OpponentCohort {
	public:
		const std::vector<Key>& GetSelectable() const { return _selectable; }

		const std::optional<Key>& GetDraining() const { return _draining; }

		uint64_t GetRotationCount() const { return _rotations; }

		uint64_t GetPendingRotationCount() const { return _rotationClock.GetPendingCount(); }

		uint64_t GetNextRotationTimestep() const { return _rotationClock.GetNextRotationTimestep(); }

	protected:
		OpponentCohort(int capacity, uint64_t interval, uint64_t seed) :
				_selectableCapacity(capacity),
				_rotationClock(interval),
				_randomEngine(seed) {
			if (capacity <= 0)
				throw std::invalid_argument("Opponent cohort capacity must be positive");
		}

		int _selectableCapacity;
		OpponentRotationClock _rotationClock;
		mutable std::mt19937_64 _randomEngine;
		std::vector<Key> _selectable;
		std::optional<Key> _draining;
		uint64_t _rotations = 0;

		size_t RandomIndex(size_t count) const { return std::uniform_int_distribution<size_t>(0, count - 1)(_randomEngine); }

		static bool HasActiveArena(const Key& key, const std::map<Key, int>& activeArenaCounts) {
			auto itr = activeArenaCounts.find(key);
			return itr != activeArenaCounts.end() && itr->second > 0;
		}

		bool IsUsed(const Key& key) const {
			return std::find(_selectable.begin(), _selectable.end(), key) != _selectable.end() ||
				(_draining.has_value() && _draining.value() == key);
		}

		void Prune(const std::set<Key>& available, const std::map<Key, int>& counts) {
			std::erase_if(_selectable, [&](const Key& key) { return !available.contains(key) && !HasActiveArena(key, counts); });

			if (_draining && !HasActiveArena(*_draining, counts))
				_draining.reset();
		}

		void Replace(size_t slot, const Key& incoming, const std::map<Key, int>& counts) {
			const Key outgoing = _selectable[slot];
			_selectable[slot] = incoming;

			if (HasActiveArena(outgoing, counts) && std::find(_selectable.begin(), _selectable.end(), outgoing) == _selectable.end())
				_draining = outgoing;

			_rotationClock.ConsumeOne();
			_rotations += incoming != outgoing;
		}
	};

	/**
	 * Maintains selectable recent opponents plus one optional drain-only version.
	 * New episodes never select the draining version,
	 * while arenas already using it may finish normally before its inference slot is recycled.
	 * PFSP draws logical slots with replacement. Arenas sharing a version use the same inference weights.
	 */
	class RecentOpponentStack : public OpponentCohort<PolicyVersionKey> {
	public:
		RecentOpponentStack(int selectableCapacity, uint64_t rotationIntervalTimesteps, uint64_t randomSeed) :
				OpponentCohort(selectableCapacity, rotationIntervalTimesteps, randomSeed) {}

		/**
		 * Observes the timestep, drops versions that are neither available nor in use, fills free slots,
		 * and makes at most one pending rotation, which waits while a version drains or the cohort isn't full.
		 * A non-null drawShares switches to PFSP draws with replacement and must hold a share for every available version.
		 */
		void Update(
			std::vector<PolicyVersionKey> availableVersions,
			const std::map<PolicyVersionKey, int>& activeArenaCounts,
			uint64_t totalTimesteps,
			const std::map<PolicyVersionKey, double>* drawShares = nullptr
		);

		/** A random selectable version; nullopt when none is selectable. */
		std::optional<PolicyVersionKey> SelectForEpisode();

		/** The selectable versions and the draining one, which version pruning must keep; PFSP draws can repeat a version. */
		std::vector<PolicyVersionKey> GetProtectedVersions() const;

	private:
		std::optional<PolicyVersionKey> SelectForSlot(
			const std::vector<PolicyVersionKey>& availableVersions,
			const std::map<PolicyVersionKey, double>* drawShares
		) const;
	};

	/** Static policy metadata needed by the bounded opponent cohort. */
	struct StaticOpponentCandidate {
		int versionIndex = -1;
		int maxTeamSize = 1;
	};

	/** Keeps a random bounded set of static policies selectable while allowing one removed policy to drain from active episodes. */
	class StaticOpponentCohort : public OpponentCohort<int> {
	public:
		/**
		 * The cohort draws from candidates for its whole life.
		 * Candidates with a negative version index are dropped, a repeated version keeps its largest team size,
		 * and a team size below 1 counts as 1.
		 */
		StaticOpponentCohort(
			std::vector<StaticOpponentCandidate> candidates,
			int selectableCapacity,
			uint64_t rotationIntervalTimesteps,
			uint64_t randomSeed
		);

		/**
		 * Observes the timestep, releases the draining version once no arena uses it,
		 * fills free slots so that one version supports the largest team size, and makes at most one pending rotation,
		 * which waits while a version drains or the cohort isn't full and never removes the last version for the largest team size.
		 */
		void Update(const std::map<int, int>& activeArenaCounts, uint64_t totalTimesteps);

		/** Whether some selectable version supports teamSize players per side. */
		bool HasCompatibleVersion(int teamSize) const;

		/** A random selectable version that supports teamSize players per side; nullopt when none does. */
		std::optional<int> SelectForEpisode(int teamSize);

	private:
		std::vector<StaticOpponentCandidate> _candidates;
		std::set<int> _candidateVersions;
		std::map<int, int> _maxTeamSizeByVersion;
		int _maxAvailableTeamSize = 1;

		/** Sorts by version index and merges or drops candidates as the constructor's contract describes. */
		static std::vector<StaticOpponentCandidate> NormalizeCandidates(std::vector<StaticOpponentCandidate> values);

		/** The version's largest team size; 0 when it isn't a candidate. */
		int MaxTeamSize(int versionIndex) const;

		std::optional<int> SelectRandomUnused(bool requireMaximumCompatibility) const;

		/** A random (incoming version, slot to replace) pair that keeps a version for the largest team size; nullopt when there is none. */
		std::optional<std::pair<int, int>> SelectRandomReplacement() const;
	};
}
