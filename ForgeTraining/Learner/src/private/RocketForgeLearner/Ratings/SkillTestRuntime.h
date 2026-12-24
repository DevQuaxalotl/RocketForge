#pragma once

#include <RocketForgeLearner/Matches/PolicyMatchRunner.h>
#include <RocketForgeLearner/Ratings/SkillTrackerConfig.h>

#include <RLGymCPP/EnvSet/EnvSet.h>

#include <memory>
#include <string>
#include <vector>

namespace RocketForge {
	class NetworkSet;
	class PPOLearner;
	struct FixedSeriesOpponent;

	/** The largest team size the skill tracker rates; SkillRating::ModeNames ends at 3v3. */
	inline constexpr int MAX_SKILL_TEAM_SIZE = 3;

	/** One arena of the learner environment with every component it created, owned. */
	struct SkillPolicyEnvironment {
		/**
		 * What the environment attached to the arena. Declared first, so it's freed after the components that read it.
		 * Freeing it calls the environment's creator, which must still exist.
		 */
		std::shared_ptr<void> userInfo;
		std::unique_ptr<RocketSim::Arena> arena;
		std::vector<std::unique_ptr<RLGC::Reward>> rewards;
		std::vector<std::unique_ptr<RLGC::TerminalCondition>> terminalConditions;
		std::unique_ptr<RLGC::ObsBuilder> obsBuilder;
		std::unique_ptr<RLGC::ActionParser> actionParser;
		std::unique_ptr<RLGC::StateSetter> stateSetter;
	};

	/** Creates one teamSize arena of the learner environment; closes with an error when it lacks an arena, obs builder or action parser. */
	SkillPolicyEnvironment CreateSkillPolicyEnvironment(const RLGC::EnvSetConfig& envSetConfig, int teamSize);

	/** What the learner's obs builder and action parser produce for a teamSize arena, and the blue team's car. */
	struct SkillPolicyRuntimeInfo {
		RocketSim::CarConfig blueCarConfig = RocketSim::CAR_CONFIG_OCTANE;
		int obsSize = 0;
		int numActions = 0;
		bool usesActionMask = false;
	};

	/** Builds a teamSize arena and reads its runtime info; closes with an error when the arena isn't teamSize v teamSize. */
	SkillPolicyRuntimeInfo InspectSkillPolicyRuntime(const RLGC::EnvSetConfig& envSetConfig, int teamSize);

	/**
	 * Runtime group of every runtime that plays through the learner environment's obs builder and action parser.
	 * They share the components each slot's arena comes with, since building more means building whole environments.
	 */
	inline constexpr int LEARNER_RUNTIME_GROUP = 0;

	/** Builds a skill-test arena from the learner environment, optionally handing its obs/action components to LEARNER_RUNTIME_GROUP. */
	PolicyMatchArena MakeSkillPolicyMatchArena(const RLGC::EnvSetConfig& envSetConfig, int teamSize, bool attachRuntimeComponents);

	/** Builds policy-match runtimes that play through the learner's own obs builder, action parser and timing. */
	struct SkillRuntimeFactory {
		RLGC::EnvSetConfig envSetConfig;
		SkillPolicyRuntimeInfo runtimeInfo;
		int teamSize = 1;
		bool deterministic = true;
		float policyTemperature = 1.0f;

		/**
		 * A runtime in LEARNER_RUNTIME_GROUP, so slots play it through their learner environment's components.
		 * It borrows models, so it must not outlive them.
		 */
		PolicyMatchRuntime Make(const NetworkSet* models) const;

		/** A fixed-series opponent that shares each slot's learner components. */
		FixedSeriesOpponent MakeOpponent(const std::string& label, const NetworkSet* models) const;
	};

	/** A factory for teamSize games, using the skill config's determinism and the learner's inference temperature. */
	SkillRuntimeFactory MakeSkillRuntimeFactory(
		const RLGC::EnvSetConfig& envSetConfig,
		const SkillTrackerConfig& config,
		const PPOLearner& ppo,
		int teamSize
	);

	/** The longest interval between skill tests the config allows, after its minimum raises its maximum. */
	uint64_t GetSkillMaxRunIntervalTimesteps(const SkillTrackerConfig& config);

	/** Arenas a skill test runs at once: config.maxArenas when set, otherwise the training arena count, kept within 128 and 500. */
	int GetSkillMaxArenas(const SkillTrackerConfig& config, const RLGC::EnvSetConfig& envSetConfig);

	/** Policy steps a skill game may run without a goal before it ends as a no-score game; at least one. */
	int GetSkillMaxGameSteps(const SkillTrackerConfig& config, const RLGC::EnvSetConfig& envSetConfig);
}
