#pragma once

#include <RocketForgeLearner/Matches/PolicyMatchRunner.h>
#include <RocketSim/Engine.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace RocketForgeTraining {
	/**
	 * A frozen set of mid-game start states for benchmark games.
	 * Games played from the same library start from the same states, so results from different runs compare directly.
	 */
	struct StartLibrary {
		/** Cars per team in every state. */
		int teamSize = 1;

		/** Simulator the states were captured in. */
		int engineVersion = 2;

		/** Game-time window, in seconds after the game's start, that each state was captured in. */
		float minCaptureSeconds = 0.0f;
		float maxCaptureSeconds = 0.0f;

		/** Run seed the capture games resolved to, so a random seed is recorded too. */
		uint64_t seed = 0;

		/** Display names of the models whose games the states came from. */
		std::vector<std::string> sourceModels;

		std::vector<RocketForge::PolicyMatchSnapshot> states;
	};

	/** Writes the library as JSON; throws std::runtime_error if the file can't be written. */
	void WriteStartLibrary(const std::filesystem::path& path, const StartLibrary& library);

	/**
	 * Reads a library WriteStartLibrary wrote.
	 * Throws std::runtime_error naming the file when it is missing, malformed or empty, or names an unknown engine or team size.
	 */
	StartLibrary ReadStartLibrary(const std::filesystem::path& path);

	/** Throws std::runtime_error unless the library's states can start games of the team size on the engine. */
	void RequireStartLibraryFits(const StartLibrary& library, RocketSim::EngineId engine, int teamSize);

	/**
	 * The first stateCount states of capturedByGame, in game order.
	 * Throws std::runtime_error when fewer than stateCount of the gamesPlayed games reached their capture time.
	 */
	std::vector<RocketForge::PolicyMatchSnapshot> TakeCapturedStates(
		const std::map<uint64_t, RocketForge::PolicyMatchSnapshot>& capturedByGame,
		int stateCount,
		int gamesPlayed
	);

	/** A hash of the states alone, so benchmark results only combine with games from the same states. */
	std::string StartLibraryHash(const StartLibrary& library);

	/**
	 * The state that one mirrored game pair starts from.
	 * Pairs walk the library in order from an offset the run seed picks, so no state repeats until every state has played.
	 * Past that, states repeat in the same order.
	 */
	const RocketForge::PolicyMatchSnapshot& SelectLibraryStart(const StartLibrary& library, uint64_t runSeed, uint64_t pairIndex);
}
