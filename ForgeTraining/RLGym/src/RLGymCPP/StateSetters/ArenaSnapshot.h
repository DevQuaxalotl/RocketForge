#pragma once
#include "../Gamestates/GameState.h"

#include <memory>
#include <vector>

namespace RLGC {
	/**
	 * Everything an arena needs to carry on from a finished policy step as if it had never stopped:
	 * the physics of the ball, cars and boost pads, the controls each car still holds through the next action delay,
	 * and the parts of the step's game state that an arena alone can't rebuild.
	 * Cars are matched by their order in the arena, so the destination must have the same cars in the same order.
	 * Capturing again into the same snapshot reuses its storage.
	 */
	struct ArenaSnapshot {
		struct CarEntry {
			CarState state;
			CarContinuation continuation;
			CarControls controls;

			/** The player's prevAction, and the touch flags that the step's tick range decides. */
			Action prevAction;
			bool ballTouchedStep = false, ballTouchedTick = false;
		};

		/** A pad's state with locked cars named by their index in the arena, or -1. */
		struct PadEntry {
			bool isActive = true;
			float cooldown = 0;
			int lockedCarIndex = -1;
			int prevLockedCarIndex = -1;
		};

		uint64_t tickCount = 0;
		BallState ball;
		BallContinuation ballContinuation;
		std::vector<CarEntry> cars;
		std::vector<PadEntry> pads;

		/** The EnvSet's runtime actions for the arena; empty when it kept none. */
		std::vector<Action> policyActions;

		float deltaTime = 0;

		/** Index of the car that last touched the ball, or -1. */
		int lastTouchCarIndex = -1;

		/** Hash of the ball's and cars' physics and boost, equal for exact duplicates. */
		uint64_t fingerprint = 0;

		struct BackendSnapshot;

		/** Optional engine-native backend copy for engines whose setters don't carry every internal field (e.g. RocketSim v3). */
		std::shared_ptr<const BackendSnapshot> backendSnapshot;

		/** state must be arena's game state after its last step; policyActions may be null. */
		void Capture(Arena& arena, const GameState& state, const std::vector<Action>* policyActions);

		/**
		 * Puts the physics and held controls into arena, which must hold the same cars in the same order.
		 * The arena's tick count never moves back: tick-stamped fields are shifted when it is ahead of the snapshot.
		 */
		void RestoreArena(Arena& arena) const;

		/**
		 * After RestoreArena and a GameState built from the arena, fills in what that state could not read from the arena,
		 * and the EnvSet's runtime actions when policyActions is non-null.
		 */
		void RestoreStepState(Arena& arena, GameState& state, std::vector<Action>* policyActions) const;
	};

	/** A key equal for arenas with the same cars in the same order: teams and bodies. */
	uint64_t CarLayoutKey(Arena& arena);
}
