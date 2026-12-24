#pragma once

#include "SaveConversion.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace RocketForge {
	/**
	 * Runs migrate on each file's JSON object and writes back the ones it changed.
	 * An error names the file; files that aren't JSON objects are left alone.
	 */
	template <typename Migrate>
	void ConvertJsonFiles(SaveConversion& conversion, const std::vector<std::filesystem::path>& files, Migrate migrate) {
		for (const std::filesystem::path& path : files) {
			nlohmann::json saved = *conversion.ReadJson(path);
			if (!saved.is_object())
				continue;

			const nlohmann::json original = saved;

			try {
				migrate(saved);
			} catch (const std::exception& error) {
				throw std::runtime_error(conversion.Relative(path) + ": " + error.what());
			}

			if (saved != original)
				conversion.WriteJson(path, saved);
		}
	}

	/**
	 * Rewrites one RUNNING_STATS.json in place: recorded critic counts and goal critic instead of file detection,
	 * a version 2 entropy calibration, and the current statistics keys.
	 * folder holds the checkpoint's network files.
	 */
	void MigrateRunningStats(nlohmann::json& stats, const std::filesystem::path& folder);

	/**
	 * Rewrites one RUNNING_STATS.json's version 2 entropy and Fisher calibrations to version 3:
	 * the identity keeps only its policy model entries, the saved settings go,
	 * and the entropy controller records whether an adaptive run calibrated it.
	 */
	void MigrateControllerCalibrations(nlohmann::json& stats);

	/** Upgrades a policy_compatibility record to POLICY_COMPATIBILITY_SCHEMA_VERSION; false when it is newer than this build's. */
	bool MigratePolicyCompatibility(nlohmann::json& compatibility);

	/** Converts twin-critic file flags in imported_model.json into counts of consecutive network files. */
	void MigrateImportedModelManifest(nlohmann::json& manifest);

	/**
	 * Rewrites one saved agent setup into the current form.
	 * recordedEngine is the simulator its training snapshot records, or 0 without one.
	 * Returns true when the setup had the agent-wide activation that replaced its heads' activations.
	 */
	bool MigrateAgentSetup(nlohmann::json& setup, int recordedEngine);

	/**
	 * Rewrites one training_setup.json: its agent setup, filled from the agent's current code when missing,
	 * the recorded simulator, the precision setting, retired settings and the auxiliary activations an agent-wide setup implied.
	 * Filling a missing setup throws when the agent isn't registered in this program.
	 */
	void MigrateTrainingSetup(nlohmann::json& snapshot);

	/**
	 * Brings one agent setup to 2-dev.3: decomposed_critic becomes critic_value_heads,
	 * and every head records the agent-wide add_layer_norm its network trained with.
	 * Throws when either switch isn't a bool.
	 */
	void MigrateCriticSetup(nlohmann::json& setup);

	/**
	 * Brings a checkpoint's or benchmark's skill estimates to the current MMR scale and stamps it:
	 * older records hold the original Gaussian units, and bare means become mean/deviation estimates.
	 * Throws for a scale version from a newer build.
	 */
	void MigrateSkillEstimates(nlohmann::json& record);

	void MigrateCheckpointStats(SaveConversion& conversion);
	void MigratePolicyVersionStats(SaveConversion& conversion);
	void MigrateBenchmarks(SaveConversion& conversion);
	void MigrateImportedModels(SaveConversion& conversion);
	void MigrateSegments(SaveConversion& conversion);

	/** The id MigrateSegments gave a segment of build, or id itself when it kept that one. */
	std::string RenamedSegmentId(const SaveConversion& conversion, const std::filesystem::path& build, const std::string& id);

	/** Where MigrateSegments left a path that was inside a segment folder it renamed, or path itself. */
	std::filesystem::path RenamedSegmentPath(const SaveConversion& conversion, const std::filesystem::path& path);

	void MigrateSkillRatings(SaveConversion& conversion);
	void MigrateSetups(SaveConversion& conversion);
	void MigrateCriticSetups(SaveConversion& conversion);
	void MigrateSegmentSetupHashes(SaveConversion& conversion);
	void MigrateControllerCheckpoints(SaveConversion& conversion);

	/**
	 * Records behaviour version 2 in every agent setup that records none, in saves written after the first public release.
	 * The first release's saves, format 1, keep no version, which reads as version 1.
	 */
	void MigrateBehaviorVersions(SaveConversion& conversion);

	/**
	 * Gives rewards saved under a retired class name the name of the class that pays the same today,
	 * so their segments keep matching their stages, and their adaptive weights and critic heads load for the same reward.
	 */
	void MigrateRewardNames(SaveConversion& conversion);

	/** Fingerprint of each folder a saved transfer could name as its teacher, keyed by that folder. */
	using TeacherFingerprints = std::map<std::filesystem::path, std::string>;

	/**
	 * Taken before the migrations run; empty when no checkpoint under the root was saved by a transfer.
	 * The conversion records them, so a rerun reads the originals' fingerprints instead of hashing converted files.
	 */
	TeacherFingerprints RecordTeacherFingerprints(SaveConversion& conversion);

	/**
	 * A teacher's fingerprint hashes its setup file, which migrations rewrite,
	 * so a transfer in progress gets the teacher's new fingerprint to stay resumable.
	 */
	void MigrateTeacherFingerprints(SaveConversion& conversion, const TeacherFingerprints& before);

	/**
	 * Writes the observation scaling into dense networks from builds where only the trainer applied it,
	 * so they play on the inputs they trained on.
	 * A checkpoint uses its own statistics; a recent version or benchmark, which saves none, uses the nearest checkpoint's.
	 */
	void MigrateObservationScaling(SaveConversion& conversion);

	/** Writes an empty lag queue into WienerAdam optimizer archives saved before the queue was persisted. */
	void MigrateOptimizerArchives(SaveConversion& conversion);
}
