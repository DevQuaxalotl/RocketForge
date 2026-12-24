#pragma once

#include <RLGymCPP/Gamestates/GameState.h>
#include <RocketForgeLearner/Metrics/Report.h>

#include <array>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace RocketForge {
	/** One callback's Dropshot history, independent of the trainer's rewards and simulator state. */
	class DropshotMetrics {
	public:
		/** Observe every normal gameplay step, including the terminal state before kickoff repairs. */
		void Observe(size_t arena, const RLGC::GameState& state, bool terminal);

		/** Merge the batch by team size, retaining unfinished touches and hole timers across batches. */
		void Flush(Report& report);

	private:
		struct ArenaHistory {
			std::optional<RocketSim::Team> lastTouch;
			std::array<std::optional<double>, 2> holeSeconds;
		};

		struct Totals {
			uint64_t ticks = 0, goals = 0, cracks = 0, breaks = 0;
			uint64_t resolved = 0, damage = 0;
			uint64_t impacts = 0, affected = 0;
			std::array<uint64_t, 3> charges{};
			Report::Avg open, ownOpen, finishSeconds;
			uint64_t openTileSteps = 0, crackedTileSteps = 0, steps = 0;

			/** Close the pending touch with the number of opposing tiles it changed. */
			void Resolve(ArenaHistory& history, int tiles);

			/** Attribute pre-impact touches now and return any later touch to carry into the next step. */
			std::optional<RocketSim::Team> ObserveTouches(ArenaHistory& history, const RLGC::GameState& state);

			/** Count a damaging landing once regardless of its splash radius. */
			void ObserveImpact(const RLGC::GameState& state, int side, int changes);

			/** Merge totals with the other batches of this iteration. */
			void Write(Report& report, int largerTeam, int smallerTeam) const;
		};

		std::vector<ArenaHistory> _arenas;

		/** Keyed by the larger and the smaller team's player counts. */
		std::map<std::pair<int, int>, Totals> _byTeamSizes;
	};
}
