#pragma once
#include <RocketSim/Engine.h>
#include <RocketSim/GameMode.h>

#include <cmath>
#include <cstdint>

namespace RocketForge {
	/**
	 * Restarts some training episodes from moments saved a few seconds before goals.
	 * Each normal-gameplay episode born from a kickoff saves its state every bucket width, from a random phase.
	 * When it ends in a goal, one saved state from each lead-time bucket that has any is banked.
	 * A reset then continues a banked state with replayProbability, choosing uniformly among the buckets that hold one,
	 * and otherwise falls back to the stage's state setter.
	 */
	struct GoalReplayConfig {
		static constexpr int MAX_BUCKETS = 16;

		/** Chance that a reset continues a banked state instead of running the stage's state setter. */
		float replayProbability = 0.75f;

		/** Lead time, in seconds before the goal, where the first bucket starts. */
		float firstLeadSeconds = 3;

		/** Width of each lead-time bucket in seconds, which is also how often a source episode saves its state. */
		float bucketSeconds = 3;

		/** Buckets [first, first + width), and so on; the last bucket includes its end. */
		int bucketCount = 4;

		/** Most banked states per bucket for each car layout; a full bucket turns new states away until some expire. */
		int statesPerBucket = 32;

		/** Replays a banked state starts before it is dropped. */
		int maxUses = 4;

		/** Learner timesteps a banked state stays in the bank, so old play stops being replayed. */
		int64_t maxAgeTimesteps = 2'000'000;

		/** A single override can be checked before the stage's other settings are known. */
		const char* FieldValidationError() const {
			if (!std::isfinite(replayProbability) || replayProbability < 0 || replayProbability > 1)
				return "Goal replay probability must be between 0 and 1";
			if (!std::isfinite(firstLeadSeconds) || firstLeadSeconds < 0)
				return "Goal replay first lead must be zero or more seconds";
			if (!std::isfinite(bucketSeconds) || bucketSeconds <= 0)
				return "Goal replay bucket width must be positive";
			if (bucketCount < 1 || bucketCount > MAX_BUCKETS)
				return "Goal replay needs between 1 and 16 buckets";
			if (statesPerBucket < 1 || maxUses < 1 || maxAgeTimesteps < 1)
				return "Goal replay states per bucket, uses and maximum age must be positive";
			return nullptr;
		}

		/** Checks the settings against the arenas they will run in. */
		const char* ValidationError(RocketSim::EngineId engine, RocketSim::GameMode gameMode, int tickSkip) const {
			if (const char* error = FieldValidationError())
				return error;

			const RocketSim::EngineInfo& engineInfo = RocketSim::GetEngineInfo(engine);
			if (!engineInfo.supportsExactSnapshot)
				return "Goal replay needs an engine that can snapshot and restore an arena exactly, such as RocketSim v2 or v3; "
					   "this stage's engine doesn't declare that it does";
			if (gameMode == RocketSim::GameMode::DROPSHOT)
				return "Goal replay doesn't support dropshot, whose floor tiles aren't saved";
			if (bucketSeconds * TICKS_PER_SECOND < tickSkip)
				return "The goal replay bucket width must be at least one policy step (Tick Skip ticks)";
			return nullptr;
		}

		/** Ticks of a lead time; the bank measures lead times in ticks. */
		static uint64_t Ticks(float seconds) { return static_cast<uint64_t>(std::llround(seconds * TICKS_PER_SECOND)); }

	private:
		static constexpr float TICKS_PER_SECOND = 120;
	};
}
