#pragma once

#include <nlohmann/json.hpp>

namespace RLGC {
	struct EnvSetConfig;
}

namespace RocketForge {
	class NetworkSet;

	/**
	 * The policy compatibility schema this build writes and reads.
	 * 1: type names as the compiler printed them, which differ between Windows and Linux.
	 * 2: type names through RLGC::StableTypeName.
	 * 3: no optimizer type per model.
	 * 4: no action parser type; action_parser_policy_key alone says which parsers a policy can move between.
	 * Older records are upgraded by the save converter; a record with a higher schema came from a newer build.
	 */
	inline constexpr int POLICY_COMPATIBILITY_SCHEMA_VERSION = 4;

	/** The metadata file in each saved recent version's and benchmark's folder, which holds the compatibility record. */
	inline constexpr const char* SAVED_POLICY_STATS_FILE_NAME = "STATS.json";

	/** Key of the compatibility record in a saved policy's SAVED_POLICY_STATS_FILE_NAME. */
	inline constexpr const char* POLICY_COMPATIBILITY_JSON_KEY = "policy_compatibility";

	/**
	 * Key in SAVED_POLICY_STATS_FILE_NAME that lists the segments whose training went back to before the policy was saved.
	 * They and the segments trained from them never load it, even once they have trained past its timesteps.
	 */
	inline constexpr const char* UNUSED_BY_JSON_KEY = "unused_by";

	/**
	 * The compatibility record for a policy saved from models under envSetConfig:
	 * the schema version, the environment's timing and game mode, the shapes of the policy and the shared head,
	 * and, when envSetConfig can create an environment, its obs builder and its action parser's policy key.
	 * A saved policy loads only while its record matches the current one, as PolicyCompatibilityMatches compares them.
	 */
	nlohmann::json BuildPolicyCompatibilityJSON(const NetworkSet& models, const RLGC::EnvSetConfig& envSetConfig);

	/**
	 * Whether a policy saved with one record can play where the other is current.
	 * The largest team size doesn't count: what the networks need from it is already in their input sizes.
	 * Neither does uses_action_mask, which only older records have: the current parser masks a saved policy's actions too.
	 * A record that names the ball predictor's wrapper as its obs builder doesn't say which builder that wrapped, so any matches it.
	 */
	bool PolicyCompatibilityMatches(const nlohmann::json& saved, const nlohmann::json& current);
}
