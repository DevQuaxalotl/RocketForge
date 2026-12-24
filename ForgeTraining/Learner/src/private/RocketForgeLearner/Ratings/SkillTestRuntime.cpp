#include "SkillTestRuntime.h"

#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Versions/PolicyVersionManager.h>

#include <RLGymCPP/StateSetters/FuzzedKickoffState.h>

#include <cmath>

using namespace RocketForge;

namespace {
	// RocketSim's physics rate, which converts the no-score limit in seconds into policy steps.
	constexpr float PHYSICS_TICKS_PER_SECOND = 120.0f;

	// Skill tests use as many arenas as training, which the machine is known to handle, within these limits.
	// Fewer would make tests slow, and more add little speed for their memory, since training's arenas stay loaded.
	constexpr int MIN_FOLLOWED_ARENAS = 128;
	constexpr int MAX_FOLLOWED_ARENAS = 500;

	RLGC::EnvCreateConfig MakeSkillEnvCreateConfig(const RLGC::EnvSetConfig& envSetConfig, int teamSize) {
		RLGC::EnvCreateConfig createConfig = envSetConfig.envCreateCfg;
		createConfig.numArenas = 1;
		createConfig.teamSizeOverride = teamSize;
		createConfig.splitFocusArenas = false;
		return createConfig;
	}

	PolicyMatchRuntimeComponents MakeSkillRuntimeComponents(const RLGC::EnvSetConfig& envSetConfig, int teamSize) {
		SkillPolicyEnvironment created = CreateSkillPolicyEnvironment(envSetConfig, teamSize);
		return PolicyMatchRuntimeComponents{std::move(created.obsBuilder), std::move(created.actionParser)};
	}
}

SkillPolicyEnvironment RocketForge::CreateSkillPolicyEnvironment(const RLGC::EnvSetConfig& envSetConfig, int teamSize) {
	RLGC::EnvCreateResult result = envSetConfig.envCreateFn(0, MakeSkillEnvCreateConfig(envSetConfig, teamSize));
	if (!result.arena || !result.obsBuilder || !result.actionParser)
		RG_ERR_CLOSE("Skill tracker failed to create benchmark runtime components");

	SkillPolicyEnvironment environment = {};
	environment.arena.reset(result.arena);
	environment.rewards.reserve(result.rewards.size());
	for (RLGC::WeightedReward& reward : result.rewards)
		environment.rewards.emplace_back(reward.reward);
	environment.terminalConditions.reserve(result.terminalConditions.size());
	for (RLGC::TerminalCondition* terminalCondition : result.terminalConditions)
		environment.terminalConditions.emplace_back(terminalCondition);
	environment.obsBuilder.reset(result.obsBuilder);
	environment.actionParser.reset(result.actionParser);
	environment.stateSetter.reset(result.stateSetter);
	environment.userInfo = std::shared_ptr<void>(result.userInfo, [release = std::move(result.releaseUserInfo)](void*) {
		if (release)
			release();
	});
	return environment;
}

SkillPolicyRuntimeInfo RocketForge::InspectSkillPolicyRuntime(const RLGC::EnvSetConfig& envSetConfig, int teamSize) {
	SkillPolicyEnvironment created = CreateSkillPolicyEnvironment(envSetConfig, teamSize);

	RLGC::FuzzedKickoffState setter;
	setter.ResetArena(created.arena.get());
	RLGC::GameState testState(created.arena.get());
	testState.userInfo = created.userInfo.get();
	created.obsBuilder->Reset(testState);

	int playersOnTeams[2] = {0, 0};
	bool foundBlueConfig = false;
	SkillPolicyRuntimeInfo info = {};

	for (RocketSim::Car* car : created.arena->_cars) {
		playersOnTeams[(int)car->team]++;

		if (car->team == RocketSim::Team::BLUE && !foundBlueConfig) {
			info.blueCarConfig = car->config;
			foundBlueConfig = true;
		}
	}

	if (playersOnTeams[0] != teamSize || playersOnTeams[1] != teamSize) {
		RG_ERR_CLOSE(
			"Skill tracker requested " << teamSize << "v" << teamSize << ", but the environment created " << playersOnTeams[0] << "v"
									   << playersOnTeams[1]
		);
	}

	RLGC::FList obsScratch;
	created.obsBuilder->BuildObsInto(testState.players[0], testState, obsScratch);
	info.obsSize = (int)obsScratch.size();
	info.numActions = created.actionParser->GetActionAmount();
	info.usesActionMask = created.actionParser->UsesActionMask();
	return info;
}

PolicyMatchArena RocketForge::MakeSkillPolicyMatchArena(
	const RLGC::EnvSetConfig& envSetConfig,
	int teamSize,
	bool attachRuntimeComponents
) {
	SkillPolicyEnvironment created = CreateSkillPolicyEnvironment(envSetConfig, teamSize);
	PolicyMatchArena arena = {};
	arena.arena = std::move(created.arena);
	arena.userInfo = std::move(created.userInfo);

	if (attachRuntimeComponents) {
		arena.runtimeComponents = {std::move(created.obsBuilder), std::move(created.actionParser)};
		arena.runtimeGroup = LEARNER_RUNTIME_GROUP;
	}

	arena.ownedRewards = std::move(created.rewards);
	arena.ownedTerminalConditions = std::move(created.terminalConditions);
	arena.ownedStateSetter = std::move(created.stateSetter);
	return arena;
}

PolicyMatchRuntime RocketForge::SkillRuntimeFactory::Make(const NetworkSet* models) const {
	PolicyMatchRuntime runtime = {};
	runtime.models = models;
	runtime.carConfig = runtimeInfo.blueCarConfig;
	runtime.obsSize = runtimeInfo.obsSize;
	runtime.numActions = runtimeInfo.numActions;
	runtime.usesActionMask = runtimeInfo.usesActionMask;
	runtime.deterministic = deterministic;
	runtime.policyTemperature = policyTemperature;
	runtime.minActionProbability = 0.0f;
	runtime.tickSkip = envSetConfig.tickSkip;
	runtime.actionDelay = envSetConfig.actionDelay;
	runtime.runtimeGroup = LEARNER_RUNTIME_GROUP;
	runtime.useCudaGraph = true;
	runtime.makeRuntimeComponents = [envSetConfig = envSetConfig, teamSize = teamSize]() {
		return MakeSkillRuntimeComponents(envSetConfig, teamSize);
	};
	return runtime;
}

FixedSeriesOpponent RocketForge::SkillRuntimeFactory::MakeOpponent(const std::string& label, const NetworkSet* models) const {
	const bool sharesLearnerComponents = true;
	return FixedSeriesOpponent{label, Make(models), sharesLearnerComponents};
}

SkillRuntimeFactory RocketForge::MakeSkillRuntimeFactory(
	const RLGC::EnvSetConfig& envSetConfig,
	const SkillTrackerConfig& config,
	const PPOLearner& ppo,
	int teamSize
) {
	SkillRuntimeFactory factory = {};
	factory.envSetConfig = envSetConfig;
	factory.runtimeInfo = InspectSkillPolicyRuntime(envSetConfig, teamSize);
	factory.teamSize = teamSize;
	factory.deterministic = config.deterministic;
	factory.policyTemperature = ppo.Config().networks.inference.temperature;
	return factory;
}

uint64_t RocketForge::GetSkillMaxRunIntervalTimesteps(const SkillTrackerConfig& config) {
	return RS_MAX(RS_MAX((uint64_t)1, config.minTimeSteps), config.maxTimeSteps);
}

int RocketForge::GetSkillMaxArenas(const SkillTrackerConfig& config, const RLGC::EnvSetConfig& envSetConfig) {
	if (config.maxArenas.has_value())
		return RS_MAX(1, *config.maxArenas);

	return RS_CLAMP(envSetConfig.numArenas, MIN_FOLLOWED_ARENAS, MAX_FOLLOWED_ARENAS);
}

int RocketForge::GetSkillMaxGameSteps(const SkillTrackerConfig& config, const RLGC::EnvSetConfig& envSetConfig) {
	return RS_MAX(1, (int)ceilf(config.maxNoScoreGameSeconds * PHYSICS_TICKS_PER_SECOND / envSetConfig.tickSkip));
}
