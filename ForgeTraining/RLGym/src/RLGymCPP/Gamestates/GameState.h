#pragma once
#include "Player.h"
#include "../CommonValues.h"
#include "../BasicTypes/Action.h"

namespace RLGC::BallPrediction {
	class Context;
}

namespace RLGC {
	struct ScoreLine {
		int teamGoals[2] = { 0,0 };

		int operator[](size_t index) const {
			return teamGoals[index];
		}

		int& operator[](size_t index) {
			return teamGoals[index];
		}
	};

	// https://github.com/AechPro/rocket-league-gym-sim/blob/main/rlgym_sim/utils/gamestates/game_state.py
	struct GameState {
		
		GameState* prev = NULL;

		RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR;

		float deltaTime = 0; // Time that has passed since last update

		/** Seconds elapsed since the episode this state belongs to began */
		float episodeTime = 0;

		/** Whether the ball is in a goal, or was after any tick since the last update */
		bool goalScored = false;

		int lastTouchCarID = -1;
		std::vector<Player> players;

		BallState ball;

		std::vector<int> boostPadIndexMap;
		std::vector<bool> boostPads, boostPadsInv;
		std::vector<float> boostPadTimers, boostPadTimersInv;

		/**
		 * Dropshot floor damage, one RocketSim::DropshotTileState::STATE_* value per tile, in DropshotTileLayout's order.
		 * The inverted copy is the floor seen from orange's side. Both are empty in other modes.
		 */
		std::vector<uint8_t> dropshotTiles, dropshotTilesInv;

		// Ball prediction data set by RLBot
		std::vector<BallState> ballPredData;

		// Last arena we updated with
		// Can be used to determine current arena from within reward function, for example
		// NOTE: Could be null
		Arena* lastArena = NULL;

		// Last tick count when updated
		uint64_t lastTickCount = 0;

		/**
		 * The predictor of the model whose observation is being built, set only for the duration of that build.
		 * Mutable because builders receive the state as const; one state's observations are built on one thread.
		 */
		mutable BallPrediction::Context* predictionContext = nullptr;

		void* userInfo = NULL;

		GameState() {
			boostPadIndexMap = std::vector<int>(CommonValues::BOOST_LOCATIONS_AMOUNT, true);
			boostPads = std::vector<bool>(CommonValues::BOOST_LOCATIONS_AMOUNT, true);
			boostPadsInv = std::vector<bool>(CommonValues::BOOST_LOCATIONS_AMOUNT, true);
			boostPadTimers = std::vector<float>(CommonValues::BOOST_LOCATIONS_AMOUNT, 0);
			boostPadTimersInv = std::vector<float>(CommonValues::BOOST_LOCATIONS_AMOUNT, 0);
		}
		explicit GameState(Arena* arena) {
			UpdateFromArena(arena, std::vector<Action>(arena->_cars.size()), NULL);

			// A state built straight from an arena starts an episode;
			// the update above had no prior tick count, so its deltaTime is not elapsed episode time
			episodeTime = 0;
		}

		const auto& GetBoostPads(bool inverted) const {
			return inverted ? boostPadsInv : boostPads;
		}

		const auto& GetBoostPadTimers(bool inverted) const {
			return inverted ? boostPadTimersInv : boostPadTimers;
		}

		const auto& GetDropshotTiles(bool inverted) const { return inverted ? dropshotTilesInv : dropshotTiles; }

		// Called before updating to reset the per-step state
		void ResetBeforeStep();

		void UpdateFromArena(Arena* arena, const std::vector<Action>& actions, GameState* prev);

		bool IsEmpty() const {
			return players.empty();
		}

		void MakeEmpty() {
			players.clear();
		}

		// Get ball state at given amount of seconds into the future
		BallState GetFutureBallState(const float time) const;

		/** Whether lastArena's own ball prediction is the same predictor as `engine` would be for this exact state. */
		bool CanUseArenaBallPrediction(RocketSim::EngineId engine) const;

		// Helper functions to replace CommonValues for multi mode support
		/** Dropshot has no boost pads, so it has no locations and GetBoostLocations() returns null. */
		int GetBoostLocationAmount() const;
		const Vec* GetBoostLocations() const;

		/** The arena's farthest reach in x and y, and its ceiling height. Each throws std::logic_error in a mode with no arena walls. */
		const float GetXWall() const;
		const float GetYWall() const;
		const float GetCeiling() const;

		/** Center of the goal `team` defends. Throws std::logic_error in Dropshot, where the ball scores through the floor. */
		const Vec GetGoalPos(const RocketSim::Team team) const;

		/** Copies the arena's Dropshot floor into both views of the tiles; in any other game mode, leaves the views empty. */
		void UpdateDropshotTiles(const Arena& arena);

	protected:
		bool boostPadIndexMapBuilt = false;

		void BuildBoostPadIndexMap();
	};

	/**
	 * Gives arena's Dropshot floor the damage in tiles, which are in GameState::dropshotTiles order.
	 * Does nothing outside Dropshot, or when tiles doesn't hold one entry per tile.
	 */
	void SetDropshotFloor(Arena& arena, const std::vector<uint8_t>& tiles);
}