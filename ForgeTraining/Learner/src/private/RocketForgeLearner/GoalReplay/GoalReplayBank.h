#pragma once
#include <RocketForgeLearner/GoalReplay/GoalReplayConfig.h>
#include <RLGymCPP/StateSetters/ArenaSnapshot.h>

#include <map>
#include <vector>

namespace RocketForge {
	/**
	 * Banked goal-replay states, pooled by car layout and lead-time bucket.
	 * Choose only reads, so arena workers may call it at once; every other member needs the bank to itself.
	 */
	class GoalReplayBank {
	public:
		struct Entry {
			RLGC::ArenaSnapshot snapshot;

			/** The team that scored the goal this state led up to. */
			RocketSim::Team scoringTeam = RocketSim::Team::BLUE;

			uint64_t id = 0;
			uint64_t bankedAt = 0;
			int uses = 0;
		};

		enum class AdmitResult { Banked, Duplicate, BucketFull };

		/** An empty bank; the config fixes its buckets and how long and how often each state can replay. */
		explicit GoalReplayBank(const GoalReplayConfig& config);

		/** The configured bucket count, the same for every car layout. */
		int BucketCount() const { return _config.bucketCount; }

		/** The bucket of a state saved leadTicks before its goal, or -1 when it fits none. */
		int BucketOf(uint64_t leadTicks) const;

		/** Banks entry unless its bucket is full or the layout already holds a state with its fingerprint; timesteps dates it. */
		AdmitResult Admit(uint64_t layout, int bucket, Entry entry, uint64_t timesteps);

		/**
		 * A state for an arena with this car layout: a uniform choice among the buckets that hold one, then among its states.
		 * Null when the layout has none. Draws from RocketSim::Math's current random engine.
		 * The entry stays valid until the bank next changes.
		 */
		const Entry* Choose(uint64_t layout) const;

		/** Counts a replay of the state with this id, and drops the state once it has used up its replays. */
		void CountUse(uint64_t layout, uint64_t id);

		/** Drops the states banked more than the maximum age before timesteps, and returns how many. */
		int Expire(uint64_t timesteps);

		/** Banked states in a bucket, across every layout. */
		int StatesInBucket(int bucket) const;

	private:
		using Buckets = std::vector<std::vector<Entry>>;

		GoalReplayConfig _config;
		std::vector<uint64_t> _bucketEdgeTicks;

		std::map<uint64_t, Buckets> _layouts;

		uint64_t _nextId = 1;
	};
}
