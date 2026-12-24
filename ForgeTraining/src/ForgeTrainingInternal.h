#pragma once

#include <memory>
#include <string>

namespace RocketForge { class TrainingStage; }

namespace RocketForgeTraining {
	struct GlobalSettings;
	struct StageSettings;

	/**
	 * Creates a stage configured by a queue entry.
	 * A null entry uses default settings and sets no parameter overrides,
	 * so a caller can inspect a stage before its overrides are resolved.
	 */
	std::unique_ptr<RocketForge::TrainingStage> CreateQueueStage(
		const std::string& agentName,
		const std::string& stageName,
		const GlobalSettings& globals,
		const StageSettings* entry
	);

	/**
	 * Trains stage in its configured new segment until it stops; clearRunId starts a new metrics run.
	 * Stops with an error when the stage has no segment.
	 * Internal to the stage queue, not part of the public API.
	 */
	void LaunchNewStageTraining(RocketForge::TrainingStage* stage, bool clearRunId);

	/** Resumes stage in its configured segment, keeping its metrics run; stops with an error when it has no segment. */
	void LaunchContinueTraining(RocketForge::TrainingStage* stage);
}
