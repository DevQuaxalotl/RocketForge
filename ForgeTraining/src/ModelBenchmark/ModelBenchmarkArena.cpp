#include "ModelBenchmarkInternal.h"
#include "BenchmarkStartingStates.h"

namespace RocketForgeTraining::ModelBenchmarkInternal
{
	ArenaSnapshot CaptureSnapshot(Arena* arena) {
		return RocketForge::CapturePolicyMatchSnapshot(arena);
	}

	void ApplySnapshot(Arena* arena, const ArenaSnapshot& snapshot) {
		RocketForge::ApplyPolicyMatchSnapshot(arena, snapshot);
	}

	std::unique_ptr<Arena> MakeArena(
		int teamSize,
		const CarConfig& blueCarConfig,
		const CarConfig& orangeCarConfig,
		EngineId engine,
		GameMode gameMode
	) {
		return RocketForge::MakePolicyMatchArena(teamSize, blueCarConfig, orangeCarConfig, engine, gameMode);
	}

	ArenaSnapshot SampleKickoffState(int teamSize, const CarConfig& carConfig, EngineId engine, GameMode gameMode) {
		return RocketForge::SamplePolicyMatchStartState(RocketForge::PolicyMatchStartType::Kickoff, teamSize, carConfig, engine, gameMode);
	}

	ArenaSnapshot SampleKickoffState(
		int teamSize,
		const CarConfig& carConfig,
		uint64_t seed,
		EngineId engine,
		GameMode gameMode,
		const std::filesystem::path& startingStateDirectory
	) {
		if (!startingStateDirectory.empty())
			return ReadBenchmarkStartingState(startingStateDirectory, teamSize, seed);

		return RocketForge::SamplePolicyMatchStartState(
			RocketForge::PolicyMatchStartType::Kickoff,
			teamSize,
			carConfig,
			seed,
			engine,
			gameMode
		);
	}
}
