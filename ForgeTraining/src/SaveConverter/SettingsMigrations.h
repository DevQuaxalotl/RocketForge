#pragma once

#include "TrainingSetup/TrainingParameterOverride.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

// Settings files are migrated each time they are read, rather than by upgrade-saves,
// since presets and queues are copied, shared and edited by hand outside any Models folder.

namespace RocketForge {
	/**
	 * Brings a forge_settings.json, preset or param test up to date before it loads:
	 * the hyperparameter overrides of every stage, chain stage and arm, and each stage's createdVersionId.
	 */
	void MigrateForgeSettings(nlohmann::json& settings);

	/**
	 * Brings model benchmark settings up to date before they load:
	 * includeOtherSimulatorResults, the retired engine 0, allMatchups, ratings without skillMmr, maxEloUncertaintyRange and eloRangeConfidence.
	 */
	void MigrateModelBenchmarkSettings(nlohmann::json& settings);

	/**
	 * Brings overrides saved by earlier versions up to date:
	 * drops the ones that name a retired hyperparameter, rewrites renamed switches as the settings they became,
	 * moves the rating drift to the MMR scale, and gives a retired reward's weight to the reward that replaced it.
	 */
	void MigrateHyperparameterOverrides(std::vector<RocketForgeTraining::StageParameterOverride>& overrides);

	/**
	 * Brings a saved training setup's settings up to date: one "Training Precision" choice, recorded even when FP32,
	 * the rating drift on the MMR scale, and no retired settings.
	 */
	void MigrateTrainingSetupParameters(std::vector<TrainingSetupParameter>& parameters);

	/** True for a hyperparameter that earlier versions saved and later versions no longer have. */
	bool IsRetiredHyperparameter(const std::string& group, const std::string& name);

	/** The name today of a reward that was saved as name: another one for a retired class, otherwise name itself. */
	std::string CurrentRewardName(const std::string& name);
}
