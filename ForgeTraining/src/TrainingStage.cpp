#include "TrainingStage.h"
#include "DropshotMetrics.h"

#include <algorithm>
#include <map>

#include <RLGymCPP/EnvSet/ArenaShare.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/Rewards/ZeroSumReward.h>
#include <RLGymCPP/TerminalConditions/NoTouchCondition.h>
#include <RLGymCPP/TerminalConditions/GoalScoreCondition.h>
#include <RLGymCPP/TerminalConditions/TimeoutCondition.h>
#include <RLGymCPP/StateSetters/CombinedState.h>
#include <RLGymCPP/StateSetters/FuzzedKickoffState.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <RLGymCPP/StateSetters/RandomState.h>
#include <RLGymCPP/TypeName.h>

#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeInference/Agents/AgentModelConfig.h>

#include "AgentModelPaths.h"
#include "StaticOpponents/StaticOpponentSelection.h"
#include "TrainingSetup/ArenaLimit.h"
#include "TrainingSetup/HyperparameterOverrides.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <regex>
#include <sstream>
#include <typeinfo>

using namespace std;
using namespace RocketForge;
using namespace RLGC; // RLGymCPP

namespace RocketForge
{
	namespace
	{
		std::string StripVersionSuffix(const std::string& name)
		{
			static const std::regex versionSuffixPattern(R"((.*?)(?:-?v\d+\.\d+)$)", std::regex_constants::icase);
			std::smatch match;
			if (std::regex_match(name, match, versionSuffixPattern) && match.size() > 1 && !match[1].str().empty())
				return match[1].str();

			return name;
		}

		// The base stage's episode cap.
		constexpr float BASE_EPISODE_TIMEOUT_SECONDS = 120;

		// The checkpoint folder a stage starts with, in the agent's Models folder;
		// a Build's training run replaces it with the segment's folders.
		constexpr const char* DEFAULT_CHECKPOINTS_FOLDER_NAME = "Temp Checkpoints";

		std::filesystem::path MakePreferredCopy(std::filesystem::path path)
		{
			path.make_preferred();
			return path;
		}

		float ParseFloatOverride(const RocketForgeTraining::StageParameterOverride& override)
		{
			float value = 0.f;
			if (!TryParseOverrideFloat(override.value, value))
				RG_ERR_CLOSE("Param Testing override \"" << override.name << "\" requires a float value, got \"" << override.value << "\"");

			return value;
		}

		/** The larger and the smaller team's player counts. */
		std::pair<int, int> CountTeamSizes(const GameState& state) {
			int playersOnTeams[2] = { 0, 0 };
			for (const Player& player : state.players)
				playersOnTeams[(int)player.team]++;

			return {RS_MAX(playersOnTeams[0], playersOnTeams[1]), RS_MIN(playersOnTeams[0], playersOnTeams[1])};
		}

		std::string MakePlayerMetricPrefix(const GameState& state) {
			const auto [higherCount, lowerCount] = CountTeamSizes(state);
			return "Player" + std::to_string(higherCount) + "v" + std::to_string(lowerCount) + "/";
		}

		struct PlayerMetricKeys
		{
			std::string inAirRatio;
			std::string ballTouchRatio;
			std::string demoedRatio;
			std::string shotRatio;
			std::string saveRatio;
			std::string passShotRatio;
			std::string speed;
			std::string distanceToBall;
			std::string speedTowardsBall;
			std::string boost;
			std::string touchHeight;
			std::string waveDashRatio;
		};

		PlayerMetricKeys MakePlayerMetricKeys(const std::string& prefix)
		{
			return {
				prefix + "In Air Ratio",
				prefix + "Ball Touch Ratio",
				prefix + "Demoed Ratio",
				prefix + "Shot Ratio",
				prefix + "Save Ratio",
				prefix + "Pass Shot Ratio",
				prefix + "Speed",
				prefix + "Distance to Ball",
				prefix + "Speed Towards Ball",
				prefix + "Boost",
				prefix + "Touch Height",
				prefix + "Wave Dash Ratio",
			};
		}

		const PlayerMetricKeys* GetCachedPlayerMetricKeys(const GameState& state)
		{
			const auto [higherCount, lowerCount] = CountTeamSizes(state);

			static const PlayerMetricKeys oneVOne = MakePlayerMetricKeys("Player1v1/");
			static const PlayerMetricKeys twoVTwo = MakePlayerMetricKeys("Player2v2/");
			static const PlayerMetricKeys threeVThree = MakePlayerMetricKeys("Player3v3/");

			if (higherCount == 1 && lowerCount == 1)
				return &oneVOne;
			if (higherCount == 2 && lowerCount == 2)
				return &twoVTwo;
			if (higherCount == 3 && lowerCount == 3)
				return &threeVThree;

			return nullptr;
		}

		// The fields mirror PlayerMetricKeys so each total can be merged under its original report key.
		struct PlayerMetricTotals {
			Report::Avg inAirRatio;
			Report::Avg ballTouchRatio;
			Report::Avg demoedRatio;
			Report::Avg shotRatio;
			Report::Avg saveRatio;
			Report::Avg passShotRatio;
			Report::Avg speed;
			Report::Avg distanceToBall;
			Report::Avg speedTowardsBall;
			Report::Avg boost;
			Report::Avg touchHeight;
			Report::Avg waveDashRatio;
		};

		void AddSample(Report::Avg& avg, double value) {
			avg.total += value;
			avg.count++;
		}

		void AddPlayerMetrics(PlayerMetricTotals& totals, const Player& player, const GameState& state) {
			AddSample(totals.inAirRatio, !player.isOnGround);
			AddSample(totals.ballTouchRatio, player.ballTouchedStep);
			AddSample(totals.demoedRatio, player.isDemoed);

			if (state.gameMode != GameMode::DROPSHOT) {
				AddSample(totals.shotRatio, player.eventState.shot);
				AddSample(totals.saveRatio, player.eventState.save);
				AddSample(totals.passShotRatio, player.eventState.shotPass);
			}

			AddSample(totals.speed, player.vel.Length());

			const Vec playerToBall = state.ball.pos - player.pos;
			AddSample(totals.distanceToBall, playerToBall.Length());
			const Vec dirToBall = playerToBall.Normalized();
			AddSample(totals.speedTowardsBall, RS_MAX(0, player.vel.Dot(dirToBall)));

			AddSample(totals.boost, player.boost);

			if (player.ballTouchedStep)
				AddSample(totals.touchHeight, state.ball.pos.z);

			AddSample(totals.waveDashRatio, player.isOnGround && player.prev && (player.prev->isFlipping && !player.prev->isOnGround));
		}

		void AddPlayerMetricTotals(Report& report, const PlayerMetricKeys& metric, const PlayerMetricTotals& totals) {
			report.AddAvg(metric.inAirRatio, totals.inAirRatio);
			report.AddAvg(metric.ballTouchRatio, totals.ballTouchRatio);
			report.AddAvg(metric.demoedRatio, totals.demoedRatio);
			report.AddAvg(metric.shotRatio, totals.shotRatio);
			report.AddAvg(metric.saveRatio, totals.saveRatio);
			report.AddAvg(metric.passShotRatio, totals.passShotRatio);
			report.AddAvg(metric.speed, totals.speed);
			report.AddAvg(metric.distanceToBall, totals.distanceToBall);
			report.AddAvg(metric.speedTowardsBall, totals.speedTowardsBall);
			report.AddAvg(metric.boost, totals.boost);
			report.AddAvg(metric.touchHeight, totals.touchHeight);
			report.AddAvg(metric.waveDashRatio, totals.waveDashRatio);
		}

		void DeleteStateSetter(WeightedStateSetter& setter)
		{
			delete setter.stateSetter;
			setter.stateSetter = nullptr;
		}

		std::string CleanStateSetterTypeName(const StateSetter* setter)
		{
			if (!setter)
				return "State Setter";

			const std::string name = StableTypeName(typeid(*setter));
			return name.empty() ? "State Setter" : name;
		}

		std::string MakeStateSetterOptionLabel(const WeightedStateSetter& setter, int displayIndex)
		{
			std::ostringstream oss;
			oss << displayIndex << ". " << CleanStateSetterTypeName(setter.stateSetter) << " (weight " << setter.weight << ")";

			return oss.str();
		}

		std::unique_ptr<StateSetter> TakeForcedStateSetter(std::vector<WeightedStateSetter>& setters, int selectedIndex)
		{
			StateSetter* selectedSetter = nullptr;
			int optionIndex = 0;

			for (WeightedStateSetter& setter : setters) {
				if (setter.weight == 0.f) {
					DeleteStateSetter(setter);
					continue;
				}

				if (optionIndex == selectedIndex) {
					selectedSetter = setter.stateSetter;
					setter.stateSetter = nullptr;
				} else {
					DeleteStateSetter(setter);
				}

				optionIndex++;
			}

			return std::unique_ptr<StateSetter>(selectedSetter);
		}
	}

	static void ReportGameplayMetrics(Learner* learner, const std::vector<GameState>& states, Report& report, DropshotMetrics& dropshot) {
		// Expensive metrics only run on a quarter of steps to limit their cost.
		const bool doExpensiveMetrics = (rand() % 4) == 0;

		// Metrics are totalled per key set and reported once, since looking a key up per player costs far more than the math.
		std::vector<std::pair<const PlayerMetricKeys*, PlayerMetricTotals>> totals;
		const auto totalsFor = [&](const PlayerMetricKeys* metric) -> PlayerMetricTotals& {
			for (auto& [keys, sums] : totals)
				if (keys == metric)
					return sums;

			return totals.emplace_back(metric, PlayerMetricTotals{}).second;
		};

		for (int arenaIdx = 0; arenaIdx < (int)states.size(); arenaIdx++) {
			const GameState& state = states[arenaIdx];
			const bool isNormalGameplay = learner && arenaIdx < (int)learner->Envs().stateSetters.size() &&
				learner->Envs().stateSetters[arenaIdx] && IsNormalGameplayEpisode(learner->Envs().stateSetters[arenaIdx]->setterType);

			if (isNormalGameplay && state.gameMode == GameMode::DROPSHOT)
				dropshot.Observe(arenaIdx, state, learner->Envs().state.terminals[arenaIdx] != 0);

			if (doExpensiveMetrics && isNormalGameplay) {
				const EnvState& envState = learner->Envs().state;
				const int firstPlayer = envState.arenaPlayerStartIdx[arenaIdx];

				const auto addTrainedPlayers = [&](PlayerMetricTotals& sums) {
					for (int i = 0; i < (int)state.players.size(); i++)
						if (envState.IsTrained(firstPlayer + i))
							AddPlayerMetrics(sums, state.players[i], state);
				};

				if (const PlayerMetricKeys* metric = GetCachedPlayerMetricKeys(state)) {
					addTrainedPlayers(totalsFor(metric));
				} else {
					PlayerMetricTotals sums;
					addTrainedPlayers(sums);
					AddPlayerMetricTotals(report, MakePlayerMetricKeys(MakePlayerMetricPrefix(state)), sums);
				}
			}

			if (state.goalScored)
				report.AddAvg("Gameplay/Goal Speed", state.ball.vel.Length());
		}

		dropshot.Flush(report);

		for (const auto& [metric, sums] : totals)
			AddPlayerMetricTotals(report, *metric, sums);
	}

	TrainingStage::TrainingStage(std::unique_ptr<Agent> inAgent)
		: agent(std::move(inAgent))
	{
		if (!agent)
			agent = std::make_unique<Agent>();

		agentTickSkip = agent->tickSkip;

		environmentCreateFunc = [this](const int index, const EnvCreateConfig& config) {
			return CreateEnvironment(index, config);
		};

		learnerConfig = {};

		if (agent->behaviorVersion < RocketForge::BEHAVIOR_VERSION_2)
			RocketForge::ApplyVersion1Defaults(learnerConfig);

		learnerConfig.compute.deviceType = RocketForge::LearnerDeviceType::AUTO;

		// The optimal count is machine-specific; more games consume more RAM.
		learnerConfig.numGames = 256;

		// -1 uses a random seed each run. The seed can have a strong effect on the outcome of a run.
		learnerConfig.randomSeed = 123;

		// Lower this if too much VRAM is being allocated.
		learnerConfig.rollout.microBatchSize = 50'000;

		// 2 epochs has been the best trade-off between training time and skill.
		learnerConfig.PPO().epochs = 2;

		// Unlike "ent_coef" in other frameworks, this scales normalized entropy,
		// so it doesn't need retuning when actions are added.
		learnerConfig.policyUpdate.entropyScale = 0.035f;

		learnerConfig.UsePPO();

		learnerConfig.sendMetrics = true;

		learnerConfig.tsPerSave = 25'000'000;

		learnerConfig.tsPerVersion = 25'000'000;

		learnerConfig.skillTracker.enabled = true;

		SyncAgentToLearnerConfig();

		UpdateConfigs();

		// Marks what the stage's constructor hasn't set, so that ReadOwnConfig finds a value it sets even when that equals the default.
		_ownConfig.reset();
		learnerConfig.rollout.batchSize = UNSET_BATCH_SIZE;
		learnerConfig.training.policy.learningRate = UNSET_LEARNING_RATE;
		learnerConfig.training.critic.learningRate = UNSET_LEARNING_RATE;
	}

	void TrainingStage::SyncAgentToLearnerConfig() {
		if (!agent)
			return;

		agentTickSkip = agent->tickSkip;
		learnerConfig.tickSkip = agent->tickSkip;
		learnerConfig.actionDelay = agent->actionDelay;
		learnerConfig.gameMode = static_cast<uint8_t>(agent->gameMode);
		learnerConfig.engine = RocketSim::EngineFromVersion(agent->trainingEngineVersion);
		learnerConfig.ballPredictionEngine = RocketSim::EngineFromVersion(agent->GetBallPredictionEngineVersion());

		learnerConfig.networks.sharedHead = RocketForge::ResolveModelConfig(*agent, agent->sharedHead);
		learnerConfig.networks.policy = RocketForge::ResolveModelConfig(*agent, agent->policy);
		learnerConfig.networks.critic = RocketForge::ResolveModelConfig(*agent, agent->critic);
		learnerConfig.networks.addLayerNorm = agent->addLayerNorm;
		learnerConfig.networks.gameMode = agent->gameMode;
		learnerConfig.critic.decomposed.enabled = agent->criticValueHeads == RocketForge::CriticValueHeads::PerReward;
		learnerConfig.auxiliaryActivation = agent->modelActivationType;
	}

	void TrainingStage::ApplyModeProfile(RocketSim::GameMode targetMode, int targetMaxTeamSize) {
		if (!agent)
			return;

		agent->gameMode = targetMode;
		agent->maxTeamSize = std::max(1, targetMaxTeamSize);

		if (!_preserveRestoredAgentSetup) {
			agent->ConfigureForMode(agent->gameMode, agent->maxTeamSize);
			SyncAgentToLearnerConfig();
		} else {
			learnerConfig.gameMode = static_cast<uint8_t>(agent->gameMode);
			learnerConfig.networks.gameMode = agent->gameMode;
		}

		ConfigureForMode(agent->gameMode, agent->maxTeamSize, weightedTeamSizes);
		_appliedModeProfile = AppliedModeProfile{agent->gameMode, agent->maxTeamSize, weightedTeamSizes};

		CalculateTeamSizeWeights();
		ForgetFocusArenaPlans();
	}

	EnvCreateResult TrainingStage::CreateEnvironment(const int index, const EnvCreateConfig& config)
	{
		auto [teamSizeA, teamSizeB] = TeamSizesForArena(index, config);
		const ScenarioRole scenarioRole = ScenarioRoleFor(index, config, teamSizeA, teamSizeB);

		const bool doSwap = (teamSizeA != teamSizeB) && RocketSim::Math::RandFloat(0, 1) < 0.5f;
		int blueSize   = doSwap ? teamSizeB : teamSizeA;
		int orangeSize = doSwap ? teamSizeA : teamSizeB;
		const int maxTeamSize = std::max(teamSizeA, teamSizeB);

		if (std::max(blueSize, orangeSize) > agent->maxTeamSize) {
			RG_ERR_CLOSE("TrainingStage: Requested team size " << std::max(blueSize, orangeSize)
				<< " exceeds Agent maxTeamSize of " << agent->maxTeamSize);
		}

		RocketSim::ArenaConfig arenaCfg = {};
		arenaCfg.engine = config.engine;
		Arena* arena = Arena::Create(config.mode, arenaCfg);

		for (int i = 0; i < blueSize; i++)
			arena->AddCar(Team::BLUE, agent->carConfig);
		for (int i = 0; i < orangeSize; i++)
			arena->AddCar(Team::ORANGE, agent->carConfig);

		EnvCreateResult result = {};
		result.actionParser = agent->MakeActionParser();
		result.obsBuilder = agent->MakeConfiguredObsBuilder();

		// EnvSet takes raw pointers, so ownership is released here.
		result.stateSetter = GetScenarioStateSetter(blueSize, orangeSize, scenarioRole).release();

		vector<unique_ptr<TerminalCondition>> ownedConditions = GetTerminalConditions();
		result.terminalConditions.reserve(ownedConditions.size());
		for (unique_ptr<TerminalCondition>& condition : ownedConditions)
			result.terminalConditions.push_back(condition.release());

		result.rewards = GetFilteredRewards(maxTeamSize);
		result.arena = arena;

		std::unique_ptr<RewardCacheBase> cache = CreateRewardCache();
		result.userInfo = cache.get();

		if (cache) {
			result.resetUserInfo = [cache = cache.get()] { cache->Reset(); };
			result.releaseUserInfo = [this, cache = cache.get()] { ReleaseRewardCache(cache); };

			std::lock_guard<std::mutex> lock(_rewardCacheMutex);
			_rewardCaches.push_back(std::move(cache));
		}

		return result;
	}

	void TrainingStage::ReadOwnConfig() {
		if (_ownConfig)
			return;

		_ownConfig.emplace();

		if (learnerConfig.rollout.batchSize != UNSET_BATCH_SIZE)
			_ownConfig->batchSize = learnerConfig.rollout.batchSize;

		if (!std::isnan(learnerConfig.training.policy.learningRate.target))
			_ownConfig->policyLearningRate = learnerConfig.training.policy.learningRate;

		if (!std::isnan(learnerConfig.training.critic.learningRate.target))
			_ownConfig->criticLearningRate = learnerConfig.training.critic.learningRate;

		CopyOwnConfig();
	}

	void TrainingStage::CopyOwnConfig() {
		learnerConfig.rollout.batchSize = _ownConfig->batchSize.value_or(timestepsPerIteration);
		learnerConfig.training.policy.learningRate = _ownConfig->policyLearningRate.value_or(learningRate);
		learnerConfig.training.critic.learningRate = _ownConfig->criticLearningRate.value_or(learningRate);
	}

	void TrainingStage::UpdateConfigs()
	{
		learnerConfig.rollout.timestepsPerIteration = timestepsPerIteration;
		ReadOwnConfig();
		CopyOwnConfig();

		learnerConfig.gameMode = (uint8_t)agent->gameMode;
		learnerConfig.networks.gameMode = agent->gameMode;
		learnerConfig.engine = RocketSim::EngineFromVersion(agent->trainingEngineVersion);
		learnerConfig.ballPredictionEngine = RocketSim::EngineFromVersion(agent->GetBallPredictionEngineVersion());
		learnerConfig.metricsProjectName = agent->agentName;
		learnerConfig.metricsGroupName = stageName;
		learnerConfig.metricsRunName = runName;

		RocketForge::LearnerRuntimeConfig& runtimeConfig = learnerConfig.runtime;
		runtimeConfig.trainingStageName = stageName;
		const std::filesystem::path agentModelsFolder = RocketForgeTraining::ResolveAgentModelsFolder(agent.get());
		runtimeConfig.checkpointFolder =
			agentModelsFolder.empty() ? std::filesystem::path() : MakePreferredCopy(agentModelsFolder / DEFAULT_CHECKPOINTS_FOLDER_NAME);
		runtimeConfig.checkpointLoadFolder = runtimeConfig.checkpointFolder;

		CalculateTeamSizeWeights();
		ForgetFocusArenaPlans();
	}

	void TrainingStage::ForgetFocusArenaPlans()
	{
		std::lock_guard<std::mutex> lock(_focusArenaPlanMutex);
		_focusArenaPlans.clear();
	}

	void TrainingStage::ApplySegmentId(const std::string& segmentId, const std::string& notes)
	{
		const std::string runPrefix = StripVersionSuffix(runName);
		runName = runPrefix + "-" + segmentId;
		learnerConfig.runtime.versionId = segmentId;
		learnerConfig.runtime.versionNotes = notes;
		UpdateConfigs();
	}

	void TrainingStage::SetParameterOverrides(const std::vector<RocketForgeTraining::StageParameterOverride>& overrides)
	{
		_parameterOverrides = overrides;
		ApplyParameterOverrides();
	}

	void TrainingStage::SetExecutionOverrides(
		const std::vector<RocketForgeTraining::StageParameterOverride>& overrides,
		const bool fitGamesToStage
	) {
		for (const RocketForgeTraining::StageParameterOverride& override : overrides) {
			const std::string error = DescribeExecutionOverrideError(override);
			if (!error.empty())
				throw OverrideTargetError(error);
		}

		_executionOverrides = overrides;
		_fitGamesToStage = fitGamesToStage;
		ReadOwnConfig();
		RestoreStageExecutionValues();
		ApplyExecutionOverrides();
	}

	void TrainingStage::ApplyParameterOverrides()
	{
		ReadOwnConfig();
		RestoreStageExecutionValues();

		std::vector<std::pair<const HyperparameterOverrideSpec*, const RocketForgeTraining::StageParameterOverride*>> applying;
		for (const RocketForgeTraining::StageParameterOverride& override : _parameterOverrides) {
			if (override.kind != RocketForgeTraining::StageParameterOverrideKind::Hyperparameter)
				continue;

			const HyperparameterOverrideSpec* spec = FindHyperparameterOverride(override.group, override.name);
			if (!spec)
				throw OverrideTargetError("Unsupported hyperparameter override: " + override.group + " / " + override.name);

			const std::string valueError = DescribeOverrideValueError(*spec, override.value);
			if (!valueError.empty())
				throw OverrideTargetError("Hyperparameter override \"" + override.name + "\" " + valueError);

			applying.emplace_back(spec, &override);
		}

		std::stable_sort(applying.begin(), applying.end(), [](const auto& a, const auto& b) { return a.first->applyOrder < b.first->applyOrder; });

		bool modeOrTeamSizeOverridden = false;
		bool modeHooksApplied = false;

		auto sameTeamSizes = [](const std::vector<WeightedTeamSize>& a, const std::vector<WeightedTeamSize>& b) {
			if (a.size() != b.size())
				return false;

			for (size_t i = 0; i < a.size(); ++i) {
				if (a[i].teamSizeA != b[i].teamSizeA || a[i].teamSizeB != b[i].teamSizeB || a[i].weight != b[i].weight)
					return false;
			}

			return true;
		};

		auto runModeHooksIfNeeded = [&]() {
			if (!modeOrTeamSizeOverridden || modeHooksApplied || !agent)
				return;

			modeHooksApplied = true;
			const bool alreadyApplied = _appliedModeProfile.has_value() && _appliedModeProfile->gameMode == agent->gameMode &&
				_appliedModeProfile->maxTeamSize == agent->maxTeamSize && sameTeamSizes(_appliedModeProfile->teamSizes, weightedTeamSizes);

			if (!alreadyApplied) {
				if (!_preserveRestoredAgentSetup) {
					agent->ConfigureForMode(agent->gameMode, agent->maxTeamSize);
					SyncAgentToLearnerConfig();
				} else {
					learnerConfig.gameMode = static_cast<uint8_t>(agent->gameMode);
				}

				ConfigureForMode(agent->gameMode, agent->maxTeamSize, weightedTeamSizes);
				_appliedModeProfile = AppliedModeProfile{agent->gameMode, agent->maxTeamSize, weightedTeamSizes};
			} else {
				learnerConfig.gameMode = static_cast<uint8_t>(agent->gameMode);
			}

			for (const WeightedTeamSize& entry : weightedTeamSizes) {
				const int requestedMax = std::max(entry.teamSizeA, entry.teamSizeB);

				if (requestedMax > agent->maxTeamSize) {
					throw OverrideTargetError(
						"Environment / Team Sizes includes " + std::to_string(entry.teamSizeA) + "v" + std::to_string(entry.teamSizeB) +
						", which exceeds Max Team Size (" + std::to_string(agent->maxTeamSize) + ")."
					);
				}
			}

			// Refresh derived team weights without calling UpdateConfigs(), which would overwrite segment checkpoint paths and W&B names.
			CalculateTeamSizeWeights();
			ForgetFocusArenaPlans();
		};

		for (const auto& [spec, override] : applying) {
			if (spec->applyOrder != OverrideApplyOrder::ModeAndTeamSize)
				runModeHooksIfNeeded();

			const std::string mismatch = DescribeAlgorithmMismatch(*spec, learnerConfig.Algorithm());
			if (!mismatch.empty())
				throw OverrideTargetError(mismatch);

			spec->apply(*this, override->value);
			if (spec->applyOrder == OverrideApplyOrder::ModeAndTeamSize)
				modeOrTeamSizeOverridden = true;
		}

		runModeHooksIfNeeded();

		ApplyExecutionOverrides();

		if (const char* error = learnerConfig.PPOHeadValidationError())
			throw OverrideTargetError(error);

		ForgetFocusArenaPlans();
	}

	StepCallbackFn TrainingStage::MakeStepCallback() const {
		return [dropshot = DropshotMetrics{},
				stageMetrics = stepCallbackFunc](Learner* learner, const std::vector<GameState>& states, Report& report) mutable {
			ReportGameplayMetrics(learner, states, report, dropshot);
			if (stageMetrics)
				stageMetrics(learner, states, report);
		};
	}

	void TrainingStage::RestoreStageExecutionValues() {
		if (_stageGames && learnerConfig.numGames == _fittedGames)
			learnerConfig.numGames = *_stageGames;

		_stageGames.reset();

		RolloutConfig& rollout = learnerConfig.rollout;
		if (rollout.stageMicroBatchSize && rollout.microBatchSize == _machineMicroBatchSize)
			rollout.microBatchSize = *rollout.stageMicroBatchSize;

		rollout.stageMicroBatchSize.reset();
	}

	void TrainingStage::ApplyFittedGames(const RocketForgeTraining::StageParameterOverride& override) {
		if (std::any_of(_parameterOverrides.begin(), _parameterOverrides.end(), IsGamesOverride))
			return;

		int& games = learnerConfig.numGames;
		const int stageGames = games;
		FindHyperparameterOverride(override.group, override.name)->apply(*this, override.value);
		const int machineGames = games;

		const double playerSteps = learnerConfig.rollout.timestepsPerIteration / AverageCarsPerArena(weightedTeamSizes);
		const int mostUseful = HighestArenas(machineGames, playerSteps / machineGames, GaeLookaheadSteps(learnerConfig.advantages));

		const bool usesEntropyGroups = learnerConfig.Algorithm() == LearnerAlgorithm::PPO && learnerConfig.PPO().useEntropyController;
		const int entropyGroups = usesEntropyGroups ? learnerConfig.PPO().useEntropyController->arenaGroups : 1;

		games = std::min(machineGames, std::max({mostUseful, stageGames, entropyGroups}));
		_stageGames = stageGames;
		_machineGames = machineGames;
		_fittedGames = games;
	}

	std::string TrainingStage::DescribeFittedGames() const {
		if (!_stageGames || _fittedGames == _machineGames)
			return {};

		const double playerSteps = learnerConfig.rollout.timestepsPerIteration / AverageCarsPerArena(weightedTeamSizes);

		std::ostringstream text;
		text << "Training " << _fittedGames << " games instead of this machine's " << _machineGames
			 << ", which would leave each player only " << std::lround(playerSteps / _machineGames) << " steps per iteration on this stage";
		return text.str();
	}

	void TrainingStage::ApplyExecutionOverrides() {
		RolloutConfig& rollout = learnerConfig.rollout;
		const int64_t stageMicroBatchSize = rollout.microBatchSize;

		for (const RocketForgeTraining::StageParameterOverride& override : _executionOverrides) {
			const HyperparameterOverrideSpec* found = FindHyperparameterOverride(override.group, override.name);

			// Process settings reach every stage in the same list, and RunTraining has already applied them.
			if (!found)
				continue;

			if (_fitGamesToStage && IsGamesOverride(override)) {
				ApplyFittedGames(override);
				continue;
			}

			const HyperparameterOverrideSpec& spec = *found;
			std::string skipReason = DescribeAlgorithmMismatch(spec, learnerConfig.Algorithm());

			// Each writer checks that its add-on is on before it writes, so a skipped override leaves nothing behind.
			if (skipReason.empty()) {
				try {
					spec.apply(*this, override.value);
				} catch (const OverrideTargetError& error) {
					skipReason = error.what();
				}
			}

			if (!skipReason.empty())
				RG_LOG("Execution override " << override.group << " / " << override.name << " skipped for this stage: " << skipReason);
		}

		if (rollout.microBatchSize != stageMicroBatchSize) {
			rollout.stageMicroBatchSize = stageMicroBatchSize;
			_machineMicroBatchSize = rollout.microBatchSize;
		}
	}

	vector<WeightedReward> TrainingStage::GetRewards() const
	{
		const int defaultMaxTeamSize = 1;
		vector<RewardSpec> rewardSpecs = GetRewardSpecs();
		if (!rewardSpecs.empty())
			return ResolveRewardSpecs(rewardSpecs, defaultMaxTeamSize);

		return {
			// Movement
			{ new AirReward(), 0.25f },

			// Player-ball
			{ new FaceBallReward(), 0.25f },
			{ new VelocityPlayerToBallReward(), 4.f },
			{ new StrongTouchReward(20, 100), 60 },

			// Ball-goal. The reward is already nearly zero-sum, so wrapped it pays about twice its weight.
			{ new ZeroSumReward(new VelocityBallToGoalReward(), 1), 2.0f },

			// Boost
			{ new PickupBoostReward(), 10.f },
			{ new SaveBoostReward(), 0.2f },

			// Game events
			{ new ZeroSumReward(new BumpReward(), 0.5f), 20 },
			{ new ZeroSumReward(new DemoReward(), 0.5f), 80 },
			{ new GoalReward(), 150 }
		};
	}

	vector<WeightedReward> TrainingStage::GetRewards(int maxTeamSize) const
	{
		vector<RewardSpec> rewardSpecs = GetRewardSpecs();
		if (!rewardSpecs.empty())
			return ResolveRewardSpecs(rewardSpecs, maxTeamSize);

		return GetRewards();
	}

	vector<WeightedReward> TrainingStage::GetConfiguredRewards() const
	{
		vector<WeightedReward> rewards = GetRewards();
		const std::vector<std::string> unmatched = ApplyRewardWeightOverrides(rewards);

		// Every run builds this list for its setup before it trains, so a mistyped name stops it here.
		if (!unmatched.empty()) {
			const std::vector<std::pair<std::string, float>> known = ListRewardWeights();

			for (const std::string& name : unmatched) {
				if (std::any_of(known.begin(), known.end(), [&name](const auto& reward) { return reward.first == name; }))
					continue;

				for (const WeightedReward& weighted : rewards)
					delete weighted.reward;

				throw std::runtime_error(
					"The override of reward weight \"" + name + "\" names a reward that stage " + stageName + " doesn't have."
				);
			}
		}

		return rewards;
	}

	std::set<int> TrainingStage::TrainedMaxTeamSizes() const {
		std::set<int> sizes;
		for (const WeightedTeamSize& teamSize : weightedTeamSizes)
			sizes.insert(std::max(teamSize.teamSizeA, teamSize.teamSizeB));

		return sizes;
	}

	std::vector<std::pair<std::string, float>> TrainingStage::ListRewardWeights() const {
		std::vector<std::pair<std::string, float>> weights;
		std::set<std::string> names;

		// A queue entry can train team sizes that the stage's own list lacks.
		std::set<int> maxTeamSizes = TrainedMaxTeamSizes();
		for (int size = 1; size <= agent->maxTeamSize; ++size)
			maxTeamSizes.insert(size);

		for (const int maxTeamSize : maxTeamSizes) {
			for (const WeightedReward& weighted : GetConfiguredRewards(maxTeamSize)) {
				const std::unique_ptr<Reward> reward(weighted.reward);
				const std::string name = reward->GetName();

				if (names.insert(name).second)
					weights.emplace_back(name, weighted.weight);
			}
		}

		return weights;
	}

	vector<WeightedReward> TrainingStage::GetConfiguredRewards(int maxTeamSize) const
	{
		vector<WeightedReward> rewards = GetRewards(maxTeamSize);
		ApplyRewardWeightOverrides(rewards);

		return rewards;
	}

	std::vector<RLGC::WeightedReward> TrainingStage::GetFilteredRewards(int maxTeamSize) const {
		vector<WeightedReward> filteredRewards = GetConfiguredRewards(maxTeamSize);

		std::erase_if(filteredRewards, [](const WeightedReward& weighted) {
			if (weighted.weight != 0.f)
				return false;

			delete weighted.reward;
			return true;
		});

		return filteredRewards;
	}

	bool TrainingStage::HasAnyReward() const {
		for (const int maxTeamSize : TrainedMaxTeamSizes()) {
			const std::vector<WeightedReward> rewards = GetFilteredRewards(maxTeamSize);

			for (const WeightedReward& weighted : rewards)
				delete weighted.reward;

			if (!rewards.empty())
				return true;
		}

		return false;
	}

	std::vector<std::string> TrainingStage::ApplyRewardWeightOverrides(vector<WeightedReward>& rewards) const {
		std::vector<std::string> unmatched;

		for (const RocketForgeTraining::StageParameterOverride& override : _parameterOverrides) {
			if (override.kind != RocketForgeTraining::StageParameterOverrideKind::RewardWeight)
				continue;

			bool matched = false;
			const float weight = ParseFloatOverride(override);

			for (WeightedReward& reward : rewards) {
				if (!reward.reward || reward.reward->GetName() != override.name)
					continue;

				reward.weight = weight;
				matched = true;
			}

			if (!matched)
				unmatched.push_back(override.name);
		}

		return unmatched;
	}

	vector<WeightedReward> TrainingStage::CombineRewards(
		const vector<WeightedReward>& baseRewards,
		const vector<WeightedReward>& newRewards) const
	{
		vector<WeightedReward> combinedRewards;
		combinedRewards.reserve(baseRewards.size() + newRewards.size());

		for (const WeightedReward& weighted : baseRewards) {
			if (weighted.weight != 0.f)
				combinedRewards.push_back(weighted);
			else if (std::ranges::find(newRewards, weighted.reward, &WeightedReward::reward) == newRewards.end())
				delete weighted.reward;
		}

		combinedRewards.insert(combinedRewards.end(), newRewards.begin(), newRewards.end());

		return combinedRewards;
	}

	vector<RewardSpec> TrainingStage::GetRewardSpecs() const
	{
		return {};
	}

	vector<RewardSpec> TrainingStage::CombineRewardSpecs(const vector<RewardSpec>& baseRewards, const vector<RewardSpec>& newRewards) const
	{
		vector<RewardSpec> combinedRewards = {};
		combinedRewards.reserve(baseRewards.size() + newRewards.size());

		for (const RewardSpec& rewardSpec : baseRewards) {
			if (rewardSpec.HasAnyWeight())
				combinedRewards.push_back(rewardSpec);
		}

		for (const RewardSpec& rewardSpec : newRewards) {
			if (rewardSpec.HasAnyWeight())
				combinedRewards.push_back(rewardSpec);
		}

		// An empty list would read as a stage without rewards of its own, which trains on the built-in ones.
		// Keeping the weightless specs leaves the stage without rewards, which settings validation refuses.
		if (combinedRewards.empty()) {
			combinedRewards = baseRewards;
			combinedRewards.insert(combinedRewards.end(), newRewards.begin(), newRewards.end());
		}

		return combinedRewards;
	}

	vector<WeightedReward> TrainingStage::ResolveRewardSpecs(const vector<RewardSpec>& rewardSpecs, int maxTeamSize) const
	{
		vector<WeightedReward> resolvedRewards = {};
		resolvedRewards.reserve(rewardSpecs.size());

		for (const RewardSpec& rewardSpec : rewardSpecs) {
			const float resolvedWeight = rewardSpec.ResolveWeight(maxTeamSize);
			if (resolvedWeight == 0.f)
				continue;

			Reward* reward = rewardSpec.ReleaseReward();
			if (!reward)
				RG_ERR_CLOSE("TrainingStage: RewardSpec reward was released before resolution");

			resolvedRewards.push_back({ reward, resolvedWeight, rewardSpec.adaptiveSettings.Resolve(maxTeamSize) });
			resolvedRewards.back().reachGated = rewardSpec.reachGated;
		}

		return resolvedRewards;
	}

	vector<unique_ptr<TerminalCondition>> TrainingStage::GetTerminalConditions() const
	{
		const float noTouchTimeoutSeconds = 15;

		vector<unique_ptr<TerminalCondition>> conditions;
		conditions.emplace_back(make_unique<NoTouchCondition>(noTouchTimeoutSeconds));
		conditions.emplace_back(make_unique<GoalScoreCondition>());

		// Caps episodes that keep touching the ball without scoring, which would otherwise never reset.
		// A first-release bot's episodes never timed out: its learner only cut the trajectory at two minutes and played on.
		if (agent->behaviorVersion >= RocketForge::BEHAVIOR_VERSION_2)
			conditions.emplace_back(make_unique<TimeoutCondition>(BASE_EPISODE_TIMEOUT_SECONDS));

		return conditions;
	}

	std::vector<DebugStateSetterOption> TrainingStage::GetDebugStateSetterOptions() const
	{
		std::vector<DebugStateSetterOption> options;
		std::vector<WeightedStateSetter> stateSetters = GetStateSetters();
		int optionIndex = 0;

		for (WeightedStateSetter& setter : stateSetters) {
			if (setter.weight == 0.f) {
				DeleteStateSetter(setter);
				continue;
			}

			options.push_back({
				.index = optionIndex,
				.name = CleanStateSetterTypeName(setter.stateSetter),
				.label = MakeStateSetterOptionLabel(setter, optionIndex + 1),
				.weight = setter.weight
			});

			DeleteStateSetter(setter);
			optionIndex++;
		}

		return options;
	}

	unique_ptr<StateSetter> TrainingStage::GetStateSetter(const bool filter) const
	{
		return GetStateSetter(1, 1, filter);
	}

	unique_ptr<StateSetter> TrainingStage::GetStateSetter(int blueSize, int orangeSize, const bool filter) const
	{
		return BuildStateSetter(blueSize, orangeSize, filter, ScenarioRole::FULL_MIX);
	}

	unique_ptr<StateSetter> TrainingStage::GetScenarioStateSetter(int blueSize, int orangeSize, ScenarioRole role) const
	{
		const bool filter = true;
		return BuildStateSetter(blueSize, orangeSize, filter, role);
	}

	unique_ptr<StateSetter> TrainingStage::BuildStateSetter(int blueSize, int orangeSize, bool filter, ScenarioRole role) const
	{
		// NOTE: A forced debug selection intentionally bypasses matchup filtering.
		// An index with no matching active setter falls back to the stage's weighted mix.
		if (_debugSettings && _debugSettings->forceSingleStateSetter) {
			vector<WeightedStateSetter> forcedStateSetters = GetStateSetters();
			const int forcedIndex = _debugSettings->forceStateSetterIndex;
			std::unique_ptr<StateSetter> forcedSetter = TakeForcedStateSetter(forcedStateSetters, forcedIndex);

			if (forcedSetter)
				return forcedSetter;
		}

		vector<WeightedStateSetter> stateSetters = GetStateSetters();

		if (filter) {
			for (auto it = stateSetters.begin(); it != stateSetters.end();) {
				const bool wrongRole = role != ScenarioRole::FULL_MIX
					&& it->stateSetter && it->stateSetter->UsesFocusCar() != (role == ScenarioRole::FOCUS);
				if (it->weight == 0.f || wrongRole || !ShouldUseStateSetter(*it, blueSize, orangeSize)) {
					DeleteStateSetter(*it);
					it = stateSetters.erase(it);
				} else {
					++it;
				}
			}
		}

		if (stateSetters.empty()) {
			const char* roleName = role == ScenarioRole::FOCUS ? " focus-arena" : role == ScenarioRole::NORMAL ? " normal-arena" : "";
			RG_ERR_CLOSE("TrainingStage: No valid" << roleName << " state setters remain for " << blueSize << "v" << orangeSize << " after filtering");
		}

		vector<pair<StateSetter*, float>> combinedStateSetters;
		combinedStateSetters.reserve(stateSetters.size());

		for (const WeightedStateSetter& setter : stateSetters) {
			if (!setter.stateSetter)
				RG_ERR_CLOSE("TrainingStage: State setter entry has a null stateSetter");

			combinedStateSetters.push_back({ setter.stateSetter, setter.weight });
		}

		return make_unique<CombinedState>(combinedStateSetters);
	}

	unique_ptr<StateSetter> TrainingStage::GetNormalGameplayStateSetter(int blueSize, int orangeSize) const
	{
		vector<WeightedStateSetter> stateSetters = GetStateSetters();

		for (auto it = stateSetters.begin(); it != stateSetters.end();) {
			const bool keep = it->weight > 0.f
				&& it->stateSetter
				&& ShouldUseStateSetter(*it, blueSize, orangeSize)
				&& IsNormalGameplayEpisode(it->stateSetter->GetSetterType());
			if (!keep) {
				DeleteStateSetter(*it);
				it = stateSetters.erase(it);
			} else {
				++it;
			}
		}

		if (stateSetters.empty())
			return nullptr;

		vector<pair<StateSetter*, float>> combinedStateSetters;
		combinedStateSetters.reserve(stateSetters.size());
		for (const WeightedStateSetter& setter : stateSetters)
			combinedStateSetters.push_back({ setter.stateSetter, setter.weight });

		return make_unique<CombinedState>(combinedStateSetters);
	}

	std::pair<int, int> TrainingStage::TeamSizesForArena(int index, const EnvCreateConfig& config) const
	{
		if (config.teamSizeOverride > 0)
			return { config.teamSizeOverride, config.teamSizeOverride };

		const float stageIndexPercent = config.numArenas > 1 ? index / float(config.numArenas - 1) : -1.f;
		return ChooseTeamSize(stageIndexPercent);
	}

	double TrainingStage::FocusShare(int teamSizeA, int teamSizeB) const
	{
		double totalWeight = 0;
		double focusWeight = 0;

		for (WeightedStateSetter& setter : GetStateSetters()) {
			if (setter.weight > 0.f && setter.stateSetter && ShouldUseStateSetter(setter, teamSizeA, teamSizeB)) {
				totalWeight += setter.weight;
				if (setter.stateSetter->UsesFocusCar())
					focusWeight += setter.weight;
			}

			DeleteStateSetter(setter);
		}

		return totalWeight > 0 ? focusWeight / totalWeight : 0;
	}

	std::vector<std::string> TrainingStage::AdaptiveRewardsWithoutSamples(int teamSizeA, int teamSizeB) const {
		if (teamSizeA != teamSizeB)
			return {};

		std::vector<std::string> names;

		for (const WeightedReward& weighted : GetFilteredRewards(teamSizeA)) {
			const std::unique_ptr<Reward> reward(weighted.reward);
			if (weighted.adaptiveSettings.enabled)
				names.push_back(reward->GetName());
		}

		// Setters can load data when they are built, so a stage without adaptive weights doesn't build them again.
		if (names.empty())
			return names;

		bool hasNormalGameplay = false;

		for (WeightedStateSetter& setter : GetStateSetters()) {
			if (setter.weight > 0.f && setter.stateSetter && ShouldUseStateSetter(setter, teamSizeA, teamSizeB))
				hasNormalGameplay = hasNormalGameplay || setter.stateSetter->CanStartNormalGameplay();

			DeleteStateSetter(setter);
		}

		if (hasNormalGameplay)
			names.clear();

		return names;
	}

	FocusArenaPlan TrainingStage::PlanFocusArenas(const EnvCreateConfig& config) const
	{
		FocusArenaPlan plan;
		plan.roles.assign(config.numArenas, ScenarioRole::NORMAL);

		std::map<std::pair<int, int>, std::vector<int>> groupIndices;
		std::vector<std::pair<int, int>> groupOrder;
		for (int index = 0; index < config.numArenas; index++) {
			const std::pair<int, int> teamSizes = TeamSizesForArena(index, config);
			std::vector<int>& indices = groupIndices[teamSizes];
			if (indices.empty())
				groupOrder.push_back(teamSizes);
			indices.push_back(index);
		}

		for (const std::pair<int, int>& teamSizes : groupOrder) {
			const std::vector<int>& indices = groupIndices[teamSizes];
			FocusArenaGroup group;
			group.teamSizeA = teamSizes.first;
			group.teamSizeB = teamSizes.second;
			group.arenas = (int)indices.size();
			group.configuredShare = FocusShare(group.teamSizeA, group.teamSizeB);
			group.focusArenas = RLGC::RoundArenaCount(group.arenas, group.configuredShare * group.arenas);
			group.realizedShare = group.focusArenas / (double)group.arenas;
			group.oversized = group.configuredShare > 0 && group.realizedShare >= 2 * group.configuredShare;
			group.droppedFocus = group.configuredShare > 0 && group.focusArenas == 0;

			// Spread over the group, so focus arenas don't share the thread pool's index batches.
			for (int focusIndex = 0; focusIndex < group.focusArenas; focusIndex++) {
				const int position = (int)((focusIndex + 0.5) * group.arenas / group.focusArenas);
				plan.roles[indices[position]] = ScenarioRole::FOCUS;
			}

			plan.groups.push_back(group);
		}

		return plan;
	}

	ScenarioRole TrainingStage::ScenarioRoleFor(int index, const EnvCreateConfig& config, int teamSizeA, int teamSizeB) const
	{
		if (!config.splitFocusArenas)
			return ScenarioRole::FULL_MIX;

		// A one-arena env draws its team sizes at random, so there is no plan to share between calls.
		if (config.numArenas <= 1) {
			const double share = FocusShare(teamSizeA, teamSizeB);
			if (share > 0 && share < 1)
				RG_LOG("WARNING: a one-arena env can't split focus scenarios into their own arena, so it trains without them");
			return share >= 1 ? ScenarioRole::FOCUS : ScenarioRole::NORMAL;
		}

		std::lock_guard<std::mutex> lock(_focusArenaPlanMutex);
		const std::pair<int, int> key = { config.numArenas, config.teamSizeOverride };
		auto found = _focusArenaPlans.find(key);
		if (found == _focusArenaPlans.end()) {
			found = _focusArenaPlans.emplace(key, PlanFocusArenas(config)).first;

			for (const FocusArenaGroup& group : found->second.groups) {
				RG_LOG("Focus arenas for " << group.teamSizeA << "v" << group.teamSizeB << ": " << group.focusArenas << " of " << group.arenas
					<< " (setter weight share " << group.configuredShare * 100 << "%, arena share " << group.realizedShare * 100 << "%)");
				if (group.oversized)
					RG_LOG("WARNING: too few " << group.teamSizeA << "v" << group.teamSizeB
						<< " arenas to split focus scenarios finely; they get more arena time than their weight");
				if (group.droppedFocus)
					RG_LOG("WARNING: the only " << group.teamSizeA << "v" << group.teamSizeB << " arena can't hold focus scenarios, so it trains without them");

				for (const std::string& name : AdaptiveRewardsWithoutSamples(group.teamSizeA, group.teamSizeB))
					RG_LOG(
						"WARNING: the adaptive weight of "
						<< name << " can't adapt in " << group.teamSizeA << "v" << group.teamSizeB
						<< ", because no state setter there counts as normal gameplay, and a new one stays at its maximum; "
						<< "set setterType to Kickoff or Random in a setter that creates ordinary play"
					);
			}
		}

		return found->second.roles[index];
	}

	vector<WeightedStateSetter> TrainingStage::GetStateSetters() const
	{
		return { { new KickoffState(), 1.f } };
	}

	vector<WeightedStateSetter> TrainingStage::CombineStateSetters(
		const vector<WeightedStateSetter>& baseSetters,
		const vector<WeightedStateSetter>& newSetters) const
	{
		vector<WeightedStateSetter> combinedSetters = baseSetters;

		combinedSetters.insert(combinedSetters.end(), newSetters.begin(), newSetters.end());

		return combinedSetters;
	}

	bool TrainingStage::ShouldUseStateSetter(const WeightedStateSetter& setter, int blueSize, int orangeSize) const
	{
		const bool isKickoffSetter = setter.stateSetter && setter.stateSetter->setterType == RLGC::StateSetterType::Kickoff;

		return !(disableKickoffsForUnfairMatchups && isKickoffSetter && blueSize != orangeSize);
	}

	void TrainingStage::ReleaseRewardCache(const void* userInfo)
	{
		std::lock_guard<std::mutex> lock(_rewardCacheMutex);
		std::erase_if(_rewardCaches, [&](const std::unique_ptr<RewardCacheBase>& cache) { return cache.get() == userInfo; });
	}

	void TrainingStage::SetDebugSettings(const ForgeDebug::DebugSettings* settings)
	{
		_debugSettings = settings;
	}

	std::pair<int, int> TrainingStage::ChooseTeamSize(const float selectionValue) const
	{
		if (_debugSettings && _debugSettings->teamSizeOverrideIndex >= 0) {
			const int overrideIndex = _debugSettings->teamSizeOverrideIndex;
			if (overrideIndex < (int)weightedTeamSizes.size()) {
				const WeightedTeamSize& teamSize = weightedTeamSizes[overrideIndex];
				return { teamSize.teamSizeA, teamSize.teamSizeB };
			}
		}

		if (_cumulativeTeamWeights.size() != weightedTeamSizes.size())
			RG_ERR_CLOSE(
				"TrainingStage: CumulativeTeamWeights size \"" << _cumulativeTeamWeights.size()
				<< "\" doesn't match WeightedTeamSizes size of " << weightedTeamSizes.size());

		const float selectedWeightValue = selectionValue >= 0.f
			? selectionValue * _totalTeamWeight
			: RocketSim::Math::RandFloat(0, _totalTeamWeight);

		for (size_t i = 0; i < weightedTeamSizes.size(); i++) {
			if (selectedWeightValue <= _cumulativeTeamWeights[i])
				return { weightedTeamSizes[i].teamSizeA, weightedTeamSizes[i].teamSizeB };
		}

		RG_ERR_CLOSE(
			"TrainingStage::ChooseTeamSize ran out of team sizes before the matching cumulative weight was found "
			"(this should never happen)");

		return { 1, 1 };
	}

	void TrainingStage::CalculateTeamSizeWeights()
	{
		_totalTeamWeight = 0.f;
		_cumulativeTeamWeights.clear();

		for (const WeightedTeamSize& teamSize : weightedTeamSizes) {
			if (teamSize.teamSizeA <= 0 || teamSize.teamSizeB <= 0) {
				RG_ERR_CLOSE("TrainingStage: Weighted Team Size \"" << teamSize.teamSizeA << "v" << teamSize.teamSizeB
					<< "\" is negative or invalid");
			}

			if (teamSize.weight <= 0 || std::isnan(teamSize.weight) || std::isinf(teamSize.weight)) {
				RG_ERR_CLOSE("TrainingStage: Weighted Team Size \"" << teamSize.teamSizeA << "v" << teamSize.teamSizeB
					<< "\" has a negative or invalid weight of " << teamSize.weight);
			}

			if (std::max(teamSize.teamSizeA, teamSize.teamSizeB) > agent->maxTeamSize) {
				RG_ERR_CLOSE("TrainingStage: Weighted Team Size \"" << teamSize.teamSizeA << "v" << teamSize.teamSizeB
					<< "\" exceeds Agent maxTeamSize of " << agent->maxTeamSize);
			}

			// Normalize by max team size so equal weights run equally often regardless of team imbalance.
			_totalTeamWeight += teamSize.weight / float(std::max(teamSize.teamSizeA, teamSize.teamSizeB));
			_cumulativeTeamWeights.push_back(_totalTeamWeight);
		}
	}

	filesystem::path TrainingStage::GetMostRecentCheckpoint() const
	{
		const RocketForge::LearnerRuntimeConfig& runtime = learnerConfig.runtime;
		const filesystem::path checkpointRoot =
			RocketForge::CheckpointFolders::CheckpointLoadRoot(runtime.checkpointLoadFolder, runtime.checkpointFolder);

		return RocketForge::CheckpointFolders::GetMostRecentCheckpointIn(checkpointRoot);
	}
}
