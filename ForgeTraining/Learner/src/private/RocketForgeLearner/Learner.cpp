#include <RocketForgeLearner/Learner.h>

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnSet.h>
#include <RocketForgeLearner/AddOns/EntropyControl/EntropyController.h>
#include <RocketForgeLearner/AddOns/Fisher/FisherController.h>
#include <RocketForgeLearner/AddOns/PolicyCheckpointIdentity.h>

#ifndef _MSC_VER
#include <csignal>
#endif

#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Algorithms/PPG/PPGLearner.h>
#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/Training/InputAffine.h>
#include <RocketForgeLearner/Training/PerModeEntropy.h>
#include <RocketForgeLearner/Metrics/PhaseTimer.h>
#include <RocketForgeLearner/Util/LoggedIteration.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Core/JsonArchive.h>

#include <torch/cuda.h>
#include <ATen/Parallel.h>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/ThreadPool.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <nlohmann/json.hpp>
#include <climits>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>

#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#endif
#include <RocketForgeLearner/Advantages/AdvantageStage.h>
#include <RocketForgeLearner/AddOns/GoalCritic/GoalCritic.h>
#include <RocketForgeLearner/AddOns/Reachability/Reachability.h>
#include <RocketForgeLearner/AddOns/Reachability/ReachGoals.h>
#include <RocketForgeInference/Networks/HlGaussCheckpoint.h>
#include <RocketForgeInference/Networks/ModelNames.h>
#include <RocketForgeLearner/Critic/DecomposedCritic.h>
#include <RocketForgeLearner/Versions/PolicyVersionManager.h>
#include <RocketForgeLearner/Ratings/SkillReferenceRatings.h>
#include <RocketForgeLearner/Checkpoints/AdaptiveWeightPersistence.h>
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>

#include <RocketForgeLearner/LearnerIteration.h>
#include <RocketForgeLearner/Rollout/StepJob.h>
#include <RocketForgeLearner/AlgorithmValidation.h>
#include <RocketForgeLearner/Metrics/DisplayedMetrics.h>
#include <RocketForgeLearner/Opponents/RecentOpponentPfsp.h>
#include <RocketForgeLearner/Util/WelfordStat.h>

using namespace RLGC;

using RocketForge::RolloutTrajectory;
using RocketForge::RolloutGrid;
using RocketForge::CollectedRollout;

namespace {
	// Reports each team size's share of episode endings that were truncations, such as timeouts, rather than goals.
	void ReportTimeoutEndings(const RocketForge::RolloutTensors& tensors, const torch::Tensor& endings, RocketForge::Report& report) {
		const torch::Tensor endedPlayers = tensors.playerCounts.masked_select(endings).contiguous();
		const torch::Tensor timedOut = (tensors.terminals.masked_select(endings) == RLGC::TerminalType::TRUNCATED).contiguous();
		const int8_t* players = endedPlayers.data_ptr<int8_t>();
		const bool* truncated = timedOut.data_ptr<bool>();

		// Every player's row ends with its episode, so each team size's rows weigh its episodes equally.
		std::map<int, std::pair<int64_t, int64_t>> timeoutsAndEndings;

		for (int64_t row = 0; row < endedPlayers.numel(); ++row) {
			auto& [timeouts, total] = timeoutsAndEndings[players[row]];
			timeouts += truncated[row];
			++total;
		}

		for (const auto& [playerCount, counts] : timeoutsAndEndings)
			report["Gameplay/Timeout Ending Share " + RocketForge::TeamSizeLabel(playerCount)] =
				counts.first / static_cast<double>(counts.second);
	}

	// An absent registry or an empty list means no references; a registry that exists but is unusable is fatal.
	bool RegistryListsSkillReferences(const std::filesystem::path& registryPath) {
		if (registryPath.empty() || !std::filesystem::exists(registryPath))
			return false;

		std::ifstream fIn(registryPath);
		if (!fIn.good())
			RG_ERR_CLOSE("Failed to open skill reference registry: " << registryPath);

		const nlohmann::json registry = nlohmann::json::parse(fIn, nullptr, false);
		if (registry.is_discarded() || !registry.is_object())
			RG_ERR_CLOSE("Failed to parse skill reference registry: " << registryPath);

		const nlohmann::json references = registry.value(RocketForge::SKILL_REFERENCES_LIST_KEY, nlohmann::json::array());
		if (!references.is_array())
			RG_ERR_CLOSE("Skill reference registry " << registryPath << " has a non-array " << RocketForge::SKILL_REFERENCES_LIST_KEY);

		return !references.empty();
	}

	// Advances a configured schedule; the coefficient and learning rate metrics report the values it produces.
	// AlgorithmValidationError already rejects an invalid schedule before training; this check also names which schedule failed.
	float UpdateScheduledFloat(RocketForge::ScheduledFloat& configured, uint64_t totalTimesteps, const std::string& name) {
		if (const char* error = configured.ValidationError())
			RG_ERR_CLOSE("ScheduledFloat \"" << name << "\": " << error);

		const float value = configured.Update(totalTimesteps);
		if (!std::isfinite(value))
			RG_ERR_CLOSE("ScheduledFloat \"" << name << "\" produced a non-finite value");

		return value;
	}

	// The critic layout RUNNING_STATS.json records for the checkpoint readers (CheckpointFolders, PPOLearner::SaveTo, the save converter);
	// the learner never reads it back.
	struct CriticLayoutRecord {
		bool goalCritic = false;
		bool valueTrunk = false;
		int criticNetworks = 0;
		bool hlGauss = false;

		static CriticLayoutRecord Of(const RocketForge::PPOLearner& algorithm) {
			CriticLayoutRecord record;
			record.goalCritic = algorithm.GoalHead() != nullptr;
			record.valueTrunk = algorithm.Networks().ValueTrunk() != nullptr;
			record.criticNetworks = algorithm.Networks().CriticNetworkCount();
			record.hlGauss = algorithm.Networks().Histogram() != nullptr;

			return record;
		}

		// critic_trunk is recorded only with a goal critic or a trunk, and hl_gauss only when it is on.
		void Serialize(RocketForge::JsonArchive& ar) {
			ar.Field("goal_critic", goalCritic);
			if (goalCritic || valueTrunk)
				ar.Field("critic_trunk", valueTrunk);

			ar.Field("critic_networks", criticNetworks);
			if (hlGauss)
				ar.Field("hl_gauss", hlGauss);
		}
	};

	// A scheduled value's settings and the value it last applied; a diagnostic record that LoadStats never reads.
	struct ScheduledValueRecord {
		std::string name;
		RocketForge::ScheduledFloat schedule;
		uint64_t lastTimestep = 0;

		// The records of the config's scheduled values, in a fixed order; unscheduled values have none.
		static std::vector<ScheduledValueRecord> OfScheduled(const RocketForge::LearnerConfig& config, uint64_t totalTimesteps) {
			const std::pair<const char*, const RocketForge::ScheduledFloat*> values[] = {
				{"PPO/Entropy Scale", &config.policyUpdate.entropyScale},
				{"PPO/Policy LR", &config.training.policy.learningRate},
				{"PPO/Critic LR", &config.training.critic.learningRate},
			};

			std::vector<ScheduledValueRecord> records;

			for (const auto& [name, scheduled] : values) {
				if (scheduled->IsScheduled())
					records.push_back({name, *scheduled, totalTimesteps});
			}

			return records;
		}

		void Serialize(RocketForge::JsonArchive& ar) {
			float lastValue = schedule.Get();

			ar.Field("name", name);
			ar.EnumField("shape", schedule.shape, RocketForge::SCHEDULE_SHAPE_NAMES);
			ar.Field("target", schedule.target);
			ar.Field("amplitude", schedule.amplitude);
			ar.Field("period_timesteps", schedule.period);
			ar.Field("start_timestep", schedule.startTimestep);
			ar.Field("phase_offset_radians", schedule.phaseOffsetRadians);
			ar.Field("last_value", lastValue);
			ar.Field("last_timestep", lastTimestep);
		}
	};

	// Picks the training device and checks that it can train in the configured precision.
	at::Device ResolveLearnerDevice(const RocketForge::ComputeConfig& compute) {
		const bool useCuda = compute.deviceType == RocketForge::LearnerDeviceType::GPU_CUDA ||
			(compute.deviceType == RocketForge::LearnerDeviceType::AUTO && torch::cuda::is_available());

		if (!useCuda) {
			RG_LOG("	Using CPU device...");
#ifdef RG_CUDA_SUPPORT
			// A CUDA build landing here usually means a driver or install problem rather than a deliberate CPU run.
			if (compute.deviceType == RocketForge::LearnerDeviceType::AUTO)
				RG_LOG("	WARNING: libtorch was built with CUDA, but no CUDA GPU is available; training on the CPU is much slower.");
#endif
			return at::Device(at::kCPU);
		}

		RG_LOG("	Using CUDA GPU device...");

		// Move a tensor to the GPU and back, to make sure the device works.
		bool deviceTestFailed = false;

		try {
			torch::Tensor probe = torch::tensor(0);
			probe = probe.to(at::Device(at::kCUDA));
			probe = probe.cpu();
		} catch (...) {
			deviceTestFailed = true;
		}

		if (!torch::cuda::is_available() || deviceTestFailed)
			RG_ERR_CLOSE(
				"Learner::Learner(): Can't use CUDA GPU because "
				<< (torch::cuda::is_available() ? "libtorch cannot access the GPU" : "CUDA is not available to libtorch") << ".\n"
				<< "Make sure your libtorch comes with CUDA support, and that CUDA is installed properly."
			)

		const at::Device device = at::Device(at::kCUDA);
#ifdef RG_CUDA_SUPPORT
		if (compute.trainingPrecision == RocketForge::TrainingPrecision::BF16) {
			const int major = at::cuda::getDeviceProperties(device.index())->major;
			TORCH_CHECK(major >= 8, "BF16 training requires CUDA compute capability 8 or newer");
		}
#endif

		return device;
	}

	/**
	 * The seed for a run that resumes from a checkpoint, mixed with the checkpoint's timesteps,
	 * so the run doesn't repeat the kickoffs, starts and opponent draws of the session before it.
	 * A run without a checkpoint keeps seed.
	 */
	int64_t ResumedSeed(int64_t seed, const RocketForge::LearnerRuntimeConfig& runtime) {
		namespace Folders = RocketForge::CheckpointFolders;

		const std::filesystem::path root = Folders::CheckpointLoadRoot(runtime.checkpointLoadFolder, runtime.checkpointFolder);
		const std::filesystem::path checkpoint = Folders::GetMostRecentCheckpointIn(root);
		const uint64_t timesteps = Folders::TryParseFolderNumber(checkpoint.filename().string()).value_or(0);

		if (timesteps == 0)
			return seed;

		// Some of the seed's readers take an int, and a negative one means unset.
		const uint64_t mixed = RocketSim::Math::MixSeed(static_cast<uint64_t>(seed), timesteps);
		return static_cast<int64_t>(mixed & static_cast<uint64_t>(std::numeric_limits<int32_t>::max()));
	}
}

RocketForge::Learner::Learner(EnvCreateFn envCreateFn, RocketForge::LearnerConfig settings, StepCallbackFn stepCallback) :
		Learner(std::move(envCreateFn), std::move(settings), std::move(stepCallback), RestoreNativeState{}) {
	if (_config.sendMetrics) {
		if (!_runID.empty())
			RG_LOG("\tRun ID: " << _runID);

		MetricRun run = {_config.metricsProjectName, _config.metricsGroupName, _config.metricsRunName, _runID, _config.sendDebugMetrics};

		// A crash loses at most one save interval, or two when it also damaged the newest save.
		const uint64_t repeatedSaves = 2;
		run.maxRepeatedTimesteps =
			repeatedSaves * static_cast<uint64_t>(std::max(_config.tsPerSave, _config.rollout.timestepsPerIteration));

		_metricSink = _config.runtime.openMetricSink(run);
		if (!_metricSink)
			RG_ERR_CLOSE("The configured metrics sink returned no run");
	}

	RG_LOG(RG_DIVIDER);
}

RocketForge::Learner::Learner(EnvCreateFn envCreateFn, RocketForge::LearnerConfig settings, StepCallbackFn onStep, RestoreNativeState) :
		_config(std::move(settings)),
		_stepCallback(std::move(onStep)) {
#ifndef NDEBUG
	RG_LOG("===========================");
	RG_LOG("WARNING: RocketForge trains extremely slowly in debug, and there are often bizarre issues with debug-mode torch.");
	RG_LOG("It is recommended that you compile in release mode without optimization for debugging.");
	RG_SLEEP(1000);
#endif

	const LearnerRuntimeConfig& runtimeConfig = _config.runtime;
	if (_config.sendMetrics && !runtimeConfig.openMetricSink)
		RG_ERR_CLOSE("Metrics are enabled but no metrics sink was configured");

	if (const char* error = RocketForge::StageAlgorithmValidationError(_config))
		RG_ERR_CLOSE(error);

	if (_config.opponents.trainAgainstStaticOpponents && runtimeConfig.staticOpponentsRegistryPath.empty())
		RG_ERR_CLOSE("Cannot train against static opponents with no static opponent registry");

	RG_LOG("Learner::Learner():");

	// Mirror the collection pool's CPU policy for libtorch's own worker threads:
	// pin this (main) thread to one NUMA node so libtorch's threads inherit the affinity,
	// and cap intra-op parallelism to the CPU budget instead of the host's full core count,
	// which oversubscribes the cgroup quota on shared many-core hosts.
	RLGC::PinCurrentThreadToPreferredNode();
	at::set_num_threads((int)RLGC::g_ThreadPool.ResolvedThreadCount());

	if (_config.randomSeed == -1)
		_config.randomSeed = RS_CUR_MS();

	_config.randomSeed = ResumedSeed(_config.randomSeed, runtimeConfig);

	RG_LOG("\tCheckpoint Save/Load Dir: " << runtimeConfig.checkpointFolder);
	if (!runtimeConfig.checkpointLoadFolder.empty() && runtimeConfig.checkpointLoadFolder != runtimeConfig.checkpointFolder)
		RG_LOG("\tCheckpoint Resume Dir: " << runtimeConfig.checkpointLoadFolder);

	torch::manual_seed(_config.randomSeed);

	// The learner thread's own draws (opponent rolls, metric sampling); each arena gets a separate stream in EnvSet.
	constexpr uint64_t LEARNER_THREAD_STREAM = UINT64_MAX;
	const auto learnerThreadSeed = RocketSim::Math::MixSeed((uint64_t)_config.randomSeed, LEARNER_THREAD_STREAM);
	RocketSim::Math::GetRandEngine().seed((std::default_random_engine::result_type)learnerThreadSeed);

	const at::Device device = ResolveLearnerDevice(_config.compute);

	if (RocketSim::GetStage() != RocketSimStage::INITIALIZED) {
		RG_LOG("\tInitializing RocketSim...");
		RocketSim::Init(RocketSim::CollisionMeshesFolder(), true);
	}

	{
		RG_LOG("\tCreating envs...");
		EnvSetConfig envSetConfig = {};
		envSetConfig.envCreateFn = std::move(envCreateFn);
		envSetConfig.numArenas = _config.numGames;
		envSetConfig.envCreateCfg = EnvCreateConfig(envSetConfig.numArenas, _config.gameMode);
		envSetConfig.envCreateCfg.engine = _config.engine;
		envSetConfig.envCreateCfg.splitFocusArenas = true;
		envSetConfig.tickSkip = _config.tickSkip;
		envSetConfig.actionDelay = _config.actionDelay;
		envSetConfig.saveRewards = _config.addRewardsToMetrics;
		envSetConfig.randomSeed = _config.randomSeed;
		_envSet = std::make_unique<RLGC::EnvSet>(envSetConfig);
		_obsSize = _envSet->state.obs.size[1];
		_numActions = _envSet->actionParsers[0]->GetActionAmount();

		int maxCreatedTeamSize = 0;

		for (auto& state : _envSet->state.gameStates) {
			int playersOnTeams[2] = { 0, 0 };
			for (auto& player : state.players)
				playersOnTeams[(int)player.team]++;
			maxCreatedTeamSize = RS_MAX(maxCreatedTeamSize, RS_MAX(playersOnTeams[0], playersOnTeams[1]));
		}

		_envSet->config.envCreateCfg.maxTeamSize = maxCreatedTeamSize;

		if (_config.critic.decomposed.enabled) {
			const float clipRange = _config.advantages.rewardClipRange;
			if (clipRange != RocketForge::AdvantageConfig{}.rewardClipRange && clipRange != RocketForge::VERSION_1_REWARD_CLIP_RANGE)
				RG_LOG("Warning: advantages.rewardClipRange is ignored with the decomposed critic");

			_envSet->SetRewardHeadLayout(RLGC::RewardHeadLayout::Build(_envSet->rewards));

			std::stringstream headList;
			for (const std::string& name : _envSet->rewardHeadLayout->GetHeadNames())
				headList << "\n\t\t" << name;

			RG_LOG("\tCritic value heads (" << _envSet->rewardHeadLayout->GetNumHeads() << "):" << headList.str());
		} else {
			for (const std::string& name : RLGC::RewardHeadLayout::FindDuplicateNames(_envSet->rewards))
				RG_LOG("Warning: reward \"" << name << "\" is listed more than once in one arena; "
					"its metrics and Param Testing weight overrides are shared");
		}
	}

	if (_config.obsStandardization.enabled)
		_obsStat = std::make_unique<BatchedWelfordStat>(_obsSize);

	_config.networks.gameMode = static_cast<RocketSim::GameMode>(_config.gameMode);

	try {
		if (_config.Algorithm() == RocketForge::LearnerAlgorithm::PPG) {
			RG_LOG("\tMaking PPG learner...");
			const int64_t maxPhaseRows = PPGLearner::MaxPhaseRows(*_envSet, _config);
			_algorithm = std::make_unique<PPGLearner>(_obsSize, _numActions, _config, device, maxPhaseRows);
		} else {
			RG_LOG("\tMaking PPO learner...");
			const bool initializeModels = true;
			const int numCriticOutputs = _config.critic.decomposed.enabled ? _envSet->rewardHeadLayout->GetNumHeads() : 1;
			_algorithm = std::make_unique<PPOLearner>(_obsSize, _numActions, _config, device, initializeModels, numCriticOutputs);
		}

		if (_config.critic.decomposed.enabled)
			_algorithm->ValueCritic().SetHeadNames(_envSet->rewardHeadLayout->GetHeadNames());
		_advantageStage = std::make_unique<RocketForge::AdvantageStage>(_config, _algorithm->ValueCritic().Needs());
	} catch (std::exception& e) {
		RG_ERR_CLOSE("Failed to create policy-gradient learner: " << e.what());
	}

	const bool hasRewards = std::ranges::any_of(_envSet->rewards, [](const auto& arenaRewards) { return !arenaRewards.empty(); });

	// An add-on can still train the policy with its own losses or advantages, so this isn't an error.
	if (const TrainingAddOnSet* addOns = _algorithm->CustomAddOns(); addOns && !hasRewards && !addOns->AddsRewards())
		RG_LOG("Warning: every reward has a weight of 0 and no add-on adds rewards, so the bot learns only from the add-ons' own training");

	// An explicit opponent pool without a checkpoint destination is read-only.
	if (_config.opponents.trainAgainstRecentVersions && !runtimeConfig.checkpointFolder.empty())
		_config.savePolicyVersions = true;

	if (_config.opponents.trainAgainstRecentVersions || _config.savePolicyVersions || _config.skillTracker.enabled) {
		if (runtimeConfig.checkpointFolder.empty() && runtimeConfig.recentPolicyVersionsFolder.empty())
			RG_ERR_CLOSE("Cannot load Recent Policy Versions with no checkpoint or recent-policy folder");
		if (_config.skillTracker.enabled && runtimeConfig.checkpointFolder.empty() && runtimeConfig.skillBenchmarkFolder.empty())
			RG_ERR_CLOSE("Cannot load Skill Benchmarks with no checkpoint save folder or skill benchmark folder");

		std::filesystem::path recentPolicyVersionRoot = !runtimeConfig.recentPolicyVersionsFolder.empty()
			? runtimeConfig.recentPolicyVersionsFolder
			: (runtimeConfig.checkpointFolder / DEFAULT_RECENT_POLICY_VERSIONS_FOLDER_NAME);
		_versions = std::make_unique<PolicyVersionManager>(
			recentPolicyVersionRoot,
			_config.maxRecentVersions,
			_config.tsPerVersion,
			_config.skillTracker,
			_envSet->config,
			_config.savePolicyVersions
		);
		_versions->skillBenchmarkFolder = runtimeConfig.skillBenchmarkFolder;
		_versions->versionId = runtimeConfig.segmentId.empty() ? runtimeConfig.versionId : runtimeConfig.segmentId;
		_versions->recentPolicyVersionSourceIds = runtimeConfig.recentPolicyVersionSourceIds;
		_versions->sourceStageName = runtimeConfig.trainingStageName;
	}

	if (_config.opponents.trainAgainstStaticOpponents) {
		_staticOpponents = std::make_unique<PolicyVersionManager>(
			runtimeConfig.staticOpponentsRegistryPath.parent_path(),
			-1,
			0,
			SkillTrackerConfig{},
			_envSet->config,
			false
		);
		_staticOpponents->registryPath = runtimeConfig.staticOpponentsRegistryPath;
		if (!_config.opponents.staticOpponentsUseOwnBallPrediction)
			_staticOpponents->staticOpponentBallPredictionEngine = _config.ballPredictionEngine;
	}

	if (_versions && _config.skillTracker.enabled && RegistryListsSkillReferences(runtimeConfig.skillReferencesRegistryPath)) {
		_skillReferences = std::make_unique<PolicyVersionManager>(
			runtimeConfig.skillReferencesRegistryPath.parent_path(),
			-1,
			0,
			SkillTrackerConfig{},
			_envSet->config,
			false
		);
		_skillReferences->registryPath = runtimeConfig.skillReferencesRegistryPath;
		_skillReferences->registryListKey = SKILL_REFERENCES_LIST_KEY;
		if (!_config.opponents.staticOpponentsUseOwnBallPrediction)
			_skillReferences->staticOpponentBallPredictionEngine = _config.ballPredictionEngine;
	}

	if (_config.opponents.trainAgainstRecentVersions && _config.opponents.recentSampling != RecentOpponentSampling::Uniform)
		_recentPfsp = std::make_unique<RecentOpponentPfsp>();

	if (!runtimeConfig.checkpointFolder.empty() || !runtimeConfig.checkpointLoadFolder.empty()) {
		Load();

		if (runtimeConfig.onCheckpointLoaded)
			runtimeConfig.onCheckpointLoaded();
	}

	if (runtimeConfig.resetRunIdOnLoad)
		_runID.clear();

	if (_config.opponents.trainAgainstRecentVersions || _config.savePolicyVersions)
		_versions->LoadVersions(_algorithm->Networks(), _totalTimesteps);

	if (_config.skillTracker.enabled && _versions) {
		const auto& models = _algorithm->Networks();
		_versions->LoadBenchmarks(models, _totalTimesteps);
		_versions->EnsureInitialSkillBenchmark(models, _totalTimesteps);
	}

	if (_staticOpponents)
		_staticOpponents->LoadStaticOpponents(_algorithm->Networks(), runtimeConfig.staticOpponentAgentFactory);

	if (_skillReferences) {
		_skillReferences->LoadStaticOpponents(_algorithm->Networks(), runtimeConfig.staticOpponentAgentFactory);
		_versions->skillReferences = &_skillReferences->versions;
		_versions->skillReferencesRegistryPath = runtimeConfig.skillReferencesRegistryPath;
	}
}

void RocketForge::Learner::SaveStats(std::filesystem::path path) {
	using namespace nlohmann;

	constexpr const char* ERROR_PREFIX = "Learner::SaveStats(): ";

	std::ofstream fOut(path);
	if (!fOut.good())
		RG_ERR_CLOSE(ERROR_PREFIX << "Can't open file at " << path);

	json j = {};

	if (_algorithm->entropyController) {
		auto ar = RocketForge::JsonArchive::MakeSaver(j["entropy_controller"]);
		_algorithm->entropyController->SerializeCheckpoint(ar, PolicyCheckpointIdentity(*_algorithm));
	}

	if (_algorithm->fisherController) {
		auto ar = RocketForge::JsonArchive::MakeSaver(j["fisher_controller"]);
		_algorithm->fisherController->SerializeCheckpoint(ar, PolicyCheckpointIdentity(*_algorithm));
	}

	RocketForge::JsonArchive ar = RocketForge::JsonArchive::MakeSaver(j);
	SerializeProgress(ar);
	CriticLayoutRecord::Of(*_algorithm).Serialize(ar);

	_advantageStage->SaveStats(j);
	if (_obsStat)
		RocketForge::JsonSave(*_obsStat, j["obs_stat"]);
	_algorithm->ValueCritic().SaveStats(j);

	if (_recentPfsp) {
		auto ar = RocketForge::JsonArchive::MakeSaver(j["pfsp"]);
		const LearnerRuntimeConfig& runtime = _config.runtime;
		_recentPfsp->SerializeCheckpoint(ar, runtime.buildName, _config.opponents.pfspKickoffOnly);
	}

	if (_versions)
		_versions->AddRunningStatsToJSON(j);

	std::vector<RLGC::AdaptivePersistEntry> adaptiveEntries = _envSet->adaptiveWeightController.ExportState();
	if (!adaptiveEntries.empty())
		ar.Field("adaptive_reward_weights", adaptiveEntries);

	std::vector<ScheduledValueRecord> scheduledValues = ScheduledValueRecord::OfScheduled(_config, _totalTimesteps);
	if (!scheduledValues.empty())
		ar.Field("scheduled_values", scheduledValues);

	const int indent = 4;
	fOut << j.dump(indent);

	fOut.close();
	if (!fOut)
		RG_ERR_CLOSE(ERROR_PREFIX << "Failed to write " << path);
}

std::vector<std::string> RocketForge::Learner::LoadStats(std::filesystem::path path) {
	using namespace nlohmann;
	constexpr const char* ERROR_PREFIX = "Learner::LoadStats(): ";

	std::ifstream fIn(path);
	if (!fIn.good())
		RG_ERR_CLOSE(ERROR_PREFIX << "Can't open file at " << path);

	json j = json::parse(fIn);

	if (_algorithm->entropyController) {
		const auto state = j.value("entropy_controller", json::object());
		auto ar = RocketForge::JsonArchive::MakeLoader(state);
		_algorithm->entropyController->SerializeCheckpoint(ar, PolicyCheckpointIdentity(*_algorithm));
	}

	if (j.contains("transfer_teacher") && j.contains("fisher_controller"))
		_algorithm->InitFisherController();

	if (_algorithm->fisherController) {
		const auto state = j.value("fisher_controller", json::object());
		auto ar = RocketForge::JsonArchive::MakeLoader(state);
		_algorithm->fisherController->SerializeCheckpoint(ar, PolicyCheckpointIdentity(*_algorithm));
	}

	RocketForge::JsonArchive progress = RocketForge::JsonArchive::MakeLoader(j);
	SerializeProgress(progress);
	if (!progress.GetErrors().empty())
		RG_ERR_CLOSE(ERROR_PREFIX << "Can't read the run's progress from " << path << ": " << progress.GetErrors().front());

	_advantageStage->LoadStats(j);

	if (_obsStat) {
		const std::vector<RocketForge::JsonError> errors = j.contains("obs_stat")
			? RocketForge::JsonLoad(j.at("obs_stat"), *_obsStat)
			: std::vector<RocketForge::JsonError>{{.message = "obs_stat is missing"}};

		for (const RocketForge::JsonError& error : errors)
			RG_LOG(ERROR_PREFIX << "Observation statistics reset: " << error);

		if (!errors.empty())
			_obsStat->Reset();
	}

	if (_recentPfsp) {
		auto ar = RocketForge::JsonArchive::MakeLoader(j).Child("pfsp");
		const LearnerRuntimeConfig& runtime = _config.runtime;
		_recentPfsp->SerializeCheckpoint(ar, runtime.buildName, _config.opponents.pfspKickoffOnly);
		for (const RocketForge::JsonError& error : ar.GetErrors())
			RG_LOG(ERROR_PREFIX << "PFSP state discarded: " << error);
	}

	if (_versions)
		_versions->LoadRunningStatsFromJSON(j);

	if (j.contains("adaptive_reward_weights")) {
		RocketForge::JsonArchive ar = RocketForge::JsonArchive::MakeLoader(j);
		std::vector<RLGC::AdaptivePersistEntry> entries;
		ar.Field("adaptive_reward_weights", entries);

		// JsonArchive substitutes a default for a malformed entry and records an error,
		// which discards one reward's calibrated weight, so log it.
		for (const RocketForge::JsonError& error : ar.GetErrors())
			RG_LOG(ERROR_PREFIX << "adaptive_reward_weights load error: " << error);

		_envSet->adaptiveWeightController.ImportState(entries, _envSet->rewards);
	}

	const ValueHeadsLoadResult valueHeads = _algorithm->ValueCritic().LoadStats(j);
	return valueHeads.layoutChanged ? valueHeads.savedHeadNames : std::vector<std::string>();
}

void RocketForge::Learner::SerializeProgress(RocketForge::JsonArchive& ar) {
	for (const char* counter : {"total_timesteps", "total_iterations"}) {
		if (ar.IsLoading() && !ar.Contains(counter))
			ar.FieldError(counter, "missing");
	}

	ar.Field("total_timesteps", _totalTimesteps);
	ar.Field("total_iterations", _totalIterations);

	// Older checkpoints lack the count, and only the segments' recorded setups can give it.
	if (ar.IsLoading() && !ar.Contains("total_game_ticks"))
		_totalGameTicks = GameTicksFromHistory(_totalTimesteps);
	else
		ar.Field("total_game_ticks", _totalGameTicks);

	// Only a transfer in progress saves its teacher and progress, so a file without them loads as no transfer.
	if (ar.IsLoading() || !_transferTeacher.empty()) {
		ar.Field("transfer_teacher", _transferTeacher, std::string{});
		ar.Field("transfer_timesteps", _transferTimesteps, uint64_t{0});
		ar.Field("transfer_iterations", _transferIterations, uint64_t{0});
	}

	_warmStart.Serialize(ar);

	// A loaded id resumes that run when the metrics sink opens.
	// Training without metrics passes the id on, so turning them on again continues the same run.
	if (ar.IsLoading()) {
		ar.Field("run_id", _runID);
	} else {
		std::string runId = _metricSink ? _metricSink->RunId() : _runID;
		if (!runId.empty())
			ar.Field("run_id", runId);
	}
}

void RocketForge::Learner::WriteCheckpoint(const std::filesystem::path& folder) {
	const bool histogram = _algorithm->Networks().Histogram() != nullptr;
	HlGaussCheckpoint::BeginWrite(folder, histogram);
	SaveStats(folder / RUNNING_STATS_FILE_NAME);
	_algorithm->SaveTo(folder);
}

void RocketForge::Learner::Save(bool saveVersionSnapshot) {
	const LearnerRuntimeConfig& runtimeConfig = _config.runtime;

	if (runtimeConfig.checkpointFolder.empty())
		RG_ERR_CLOSE("Learner::Save(): Cannot save because config.runtime.checkpointFolder is not set");

	const std::filesystem::path saveFolder = runtimeConfig.checkpointFolder / std::to_string(_totalTimesteps);
	RG_LOG("Saving to folder " << saveFolder << "...");

	// Each checkpoint is written in full under a staging name and then renamed,
	// so a crash mid-save never leaves a numbered folder to resume from.
	const std::filesystem::path stagingFolder = CheckpointFolders::StagingFolderFor(saveFolder);
	std::filesystem::remove_all(stagingFolder);
	std::filesystem::create_directories(stagingFolder);

	WriteCheckpoint(stagingFolder);
	CheckpointFolders::PublishCheckpoint(stagingFolder, saveFolder);

	std::filesystem::path registeredSaveFolder = saveFolder;
	const bool saveDurableSnapshot = saveVersionSnapshot || runtimeConfig.persistCheckpointSnapshotsDuringTraining;
	if (saveDurableSnapshot && !runtimeConfig.checkpointSnapshotFolder.empty()) {
		const std::filesystem::path snapshotSaveFolder = runtimeConfig.checkpointSnapshotFolder / std::to_string(_totalTimesteps);
		if (runtimeConfig.checkpointSnapshotFolder != runtimeConfig.checkpointFolder) {
			const std::filesystem::path snapshotStagingFolder = CheckpointFolders::StagingFolderFor(snapshotSaveFolder);
			std::filesystem::remove_all(snapshotStagingFolder);
			std::filesystem::create_directories(runtimeConfig.checkpointSnapshotFolder);
			std::filesystem::copy(saveFolder, snapshotStagingFolder, std::filesystem::copy_options::recursive);
			CheckpointFolders::PublishCheckpoint(snapshotStagingFolder, snapshotSaveFolder);
		}
		registeredSaveFolder = snapshotSaveFolder;
	}

	CheckpointFolders::CleanUpInterruptedSaves(runtimeConfig.checkpointFolder);

	// A negative count keeps every checkpoint; the prune always keeps the newest.
	if (_config.checkpointsToKeep >= 0) {
		const std::vector<std::filesystem::path> oldFolders =
			CheckpointFolders::GetCheckpointFoldersToPrune(runtimeConfig.checkpointFolder, _config.checkpointsToKeep);

		for (const std::filesystem::path& oldFolder : oldFolders) {
			std::error_code error;
			std::filesystem::remove_all(oldFolder, error);
			if (error)
				RG_LOG("Warning: failed to remove old checkpoint " << oldFolder << ": " << error.message());
		}
	}

	if (_versions) {
		_versions->SaveVersions(_totalTimesteps);
		_versions->SaveBenchmarks();
	}

	if (runtimeConfig.onCheckpointSaved)
		runtimeConfig.onCheckpointSaved(_totalTimesteps, registeredSaveFolder);

	RG_LOG(" > Done.");
}

void RocketForge::Learner::Load() {
	const std::filesystem::path checkpointLoadRoot =
		CheckpointFolders::CheckpointLoadRoot(_config.runtime.checkpointLoadFolder, _config.runtime.checkpointFolder);
	if (checkpointLoadRoot.empty())
		RG_ERR_CLOSE("Learner::Load(): Cannot load because config.checkpointLoadFolder is not set");

	RG_LOG("Loading most recent checkpoint in " << checkpointLoadRoot << "...");

	const std::filesystem::path loadFolder = CheckpointFolders::GetMostRecentCheckpointIn(checkpointLoadRoot);

	if (loadFolder.empty()) {
		RG_LOG(" > No checkpoints found, starting new model.");
		return;
	}

	_loadedCheckpoint = loadFolder;
	RG_LOG(" > Loading checkpoint " << loadFolder << "...");
	const std::vector<std::string> remappedSavedHeadNames = LoadStats(loadFolder / RUNNING_STATS_FILE_NAME);

	if (!remappedSavedHeadNames.empty()) {
		const std::vector<std::string>& headNames = _envSet->rewardHeadLayout->GetHeadNames();
		RG_LOG(" > Critic heads remapped: " << DescribeCriticHeadRemap(remappedSavedHeadNames, headNames));
		_algorithm->LoadFromRemappingCriticHeads(loadFolder, remappedSavedHeadNames, headNames, _config.runtime.bootstrapCheckpoint);
	} else {
		_algorithm->LoadFrom(loadFolder, _config.runtime.bootstrapCheckpoint);
	}

	// A segment that resumes with its optimizer state carries on as steadily as before the save.
	if (_config.runtime.bootstrapCheckpoint || !_algorithm->RestoredPolicyOptimizer())
		_warmStart.Arm();

	RG_LOG(" > Done.");
}

void RocketForge::Learner::RequestStop() {
	_stopRequested.store(true, std::memory_order_relaxed);
}

void RocketForge::Learner::SetProgress(uint64_t totalTimesteps, uint64_t transferTimesteps) {
	_totalTimesteps = totalTimesteps;
	_totalGameTicks = GameTicksFromHistory(totalTimesteps);
	_transferTimesteps = transferTimesteps;
}

void RocketForge::Learner::ResetTransferProgress() {
	_transferTeacher.clear();
	_transferTimesteps = _transferIterations = 0;
}

void RocketForge::Learner::SendMetrics(const Report& report) {
	if (!_metricSink || !_metricSink->Send(report))
		return;

	RG_LOG("Run stopped from the metrics website, will save and exit.");

	if (onRemoteStopRequested)
		onRemoteStopRequested();
	else
		RequestStop();
}

void RocketForge::Learner::FreezeObservationStats() {
	torch::Tensor affine;

	if (_obsStat) {
		const int width = _config.networks.StandardizedWidth(_obsSize);
		affine = MakeInputAffine(_obsStat->GetMean(), _obsStat->GetSTD(), width, _config.obsStandardization);
	}

	_algorithm->Networks().SetInputAffine(affine);
	if (Model* goal = _algorithm->GoalHead(); goal && goal->config.readsObservation)
		goal->SetInputAffine(affine);
	if (RocketForge::TrainingAddOnSet* addOns = _algorithm->CustomAddOns())
		addOns->SetInputAffine(affine);
}

size_t RocketForge::Learner::GetRecentPolicyVersionCount() const {
	return _versions ? _versions->versions.size() : 0;
}

void RocketForge::Learner::Start() {
	_algorithm->EndTransfer();
	_envSet->episodeTimings.clear();
	ResetTransferProgress();

	RG_LOG("Learner::Start():");
	RG_LOG("\tObs size: " << _obsSize);
	RG_LOG("\tAction amount: " << _numActions);

	try {
		// Lives for the whole run: its shuffle generator carries over from one update to the next.
		ExperienceBuffer experience = ExperienceBuffer(_config.randomSeed, torch::kCPU);

		RocketForge::OpponentSlots opponents(*this, _recentPfsp.get());
		RocketForge::StepJob stepJob(*this, opponents);

		const auto runIteration = [&](const char*& phase) {
			// The rollout, its update and any opponent saved from it must use the same input transform.
			FreezeObservationStats();

			// Prepare the iteration: scheduled values and this rollout's opponents.
			Report report = {};
			const CudaGraphStats modelGraphStatsBefore = ModelManager::GetCudaGraphStats();
			const bool isFirstIteration = _totalTimesteps == 0;
			ApplyScheduledConfigValues();
			opponents.BeginIteration();

			// Collect: step every arena and record one row per player per step.
			phase = "collecting";
			Timer collectionTimer = {};
			CollectedRollout rollout = stepJob.Collect(report);
			RolloutTrajectory observed = PublishCollectedRollout(rollout);

			// Adapt reward weights from this rollout; the change applies to the next collection.
			UpdateAdaptiveRewardWeights(rollout.stepsCollected, report);
			const float collectionTime = collectionTimer.Elapsed();

			// Consume: value the rows, estimate advantages and critic targets, and stage the experience for the update.
			phase = "preparing the update";
			Timer consumptionTimer = {};
			ConsumeRollout(rollout, stepJob.AddOns(), observed, experience, report);

			// Update: train the networks on this rollout.
			phase = "updating the networks";
			ApplyLearningRates(report);
			_algorithm->Learn(experience, report, isFirstIteration);
			const float consumptionTime = consumptionTimer.Elapsed();

			// Report the iteration, then save and check for a stop.
			phase = "reporting and saving";
			ReportIteration(collectionTime, consumptionTime, rollout.stepsCollected, modelGraphStatsBefore, opponents, report);

			return FinishIteration(rollout.stepsCollected, opponents, report);
		};

		while (!RunLoggedIteration(_totalTimesteps, runIteration)) {
		}
	} catch (std::exception& e) {
		RG_ERR_CLOSE("Exception thrown during main learner loop: " << e.what());
	}
}

void RocketForge::Learner::ApplyScheduledConfigValues() {
	// The algorithm reads the entropy scale from this config,
	// but the learning rates reach it through ApplyLearningRates, which also applies warm start.
	UpdateScheduledFloat(_config.policyUpdate.entropyScale, _totalTimesteps, "PPO/Entropy Scale");
	UpdateScheduledFloat(_config.training.policy.learningRate, _totalTimesteps, "PPO/Policy LR");
	UpdateScheduledFloat(_config.training.critic.learningRate, _totalTimesteps, "PPO/Critic LR");
}

RocketForge::RolloutTrajectory RocketForge::Learner::PublishCollectedRollout(const CollectedRollout& rollout) const {
	const LearnerRuntimeConfig& runtimeConfig = _config.runtime;
	RolloutTrajectory snapshot;

	if (!runtimeConfig.onRolloutCollected && !runtimeConfig.onRolloutConsumed)
		return snapshot;

	snapshot = rollout.grid.Snapshot();

	if (runtimeConfig.onRolloutCollected)
		runtimeConfig.onRolloutCollected(snapshot);

	if (runtimeConfig.onRolloutConsumed)
		snapshot.CompactToValidRows();

	return snapshot;
}

void RocketForge::Learner::UpdateAdaptiveRewardWeights(int stepsCollected, Report& report) {
	for (const auto& entry : _envSet->adaptiveWeightController.UpdateAndApply(_envSet->rewards, (double)stepsCollected)) {
		const std::string mode = " " + TeamSizeLabel(entry.playerCount);
		report["Adaptive Weights/" + entry.name + " Weight" + mode] = entry.weight;
		report["Adaptive Weights/" + entry.name + " Ratio" + mode] = entry.ratio;
	}
}

void RocketForge::Learner::ConsumeRollout(
	const CollectedRollout& rollout,
	const RolloutAddOns& addOns,
	RolloutTrajectory& observed,
	ExperienceBuffer& experience,
	Report& report
) {
	RG_NO_GRAD;

	RolloutTrajectory& steps = rollout.grid.rows;
	auto runPhase = [&](const char* metricName, auto&& job) {
		PhaseTimer phase(report, metricName, _config.compute.syncPhaseTimers, _algorithm->device);
		return job();
	};

	// Tensors: the rollout's rows as tensors, with the add-ons' own fields.
	RolloutTensors tensors = runPhase("Timing/Phase Consumption Tensor Build", [&] {
		auto fields = BuildRolloutTensors(steps, rollout.stepsCollected, report, rollout.grid);
		addOns.ReadFields(steps, fields, report);
		return fields;
	});

	// Value inference.
	const RolloutValues values = runPhase("Timing/Phase Consumption Value Inference", [&] {
		return _advantageStage->Predict(
			tensors,
			_algorithm->ValueCritic(),
			_algorithm->Goal(),
			_algorithm->CustomAddOns(),
			_algorithm->MicroBatchRows(),
			report
		);
	});

	// Advantages (GAE) from the rewards and what the add-ons add to them, and the add-ons' experience rows.
	RolloutAdvantages advantages = runPhase("Timing/Phase Consumption GAE", [&] {
		addOns.AddRewards(rollout, tensors, values, report);
		RolloutAdvantages result = ComputeAdvantages(tensors, values, addOns.NeedsScaledRewards(), report);
		StageAddOnRows(tensors, result, addOns, experience);
		return result;
	});

	runPhase("Timing/Phase Consumption SIL Prepare", [&] { addOns.Prepare(tensors, advantages, experience, report); });

	// Critic targets.
	const CriticTargets targets = runPhase("Timing/Phase Consumption Critic Stats", [&] {
		_advantageStage->ObserveReturns(advantages, report);
		return _algorithm->ValueCritic().PrepareTargets(tensors, values, advantages, report);
	});

	runPhase("Timing/Phase Consumption Mode Entropy", [&] {
		ReportPerModeEntropy(tensors, _algorithm->Config().policyUpdate.maskEntropy, report);

		if (!_algorithm->entropyController)
			ReportEntropyCoefficients(tensors.playerCounts, _algorithm->Config().policyUpdate, report);
	});

	// The add-ons' advantage adjustments, then the upload to the training device.
	runPhase("Timing/Phase Consumption Upload", [&] {
		addOns.AdjustAdvantages(rollout, tensors, values, advantages, report);
		UploadExperience(tensors, advantages, targets, experience);
	});

	PublishConsumedRollout(observed, rollout, tensors, values, advantages, targets);
}

RocketForge::RolloutTensors RocketForge::Learner::BuildRolloutTensors(
	RolloutTrajectory& steps,
	int stepsCollected,
	Report& report,
	const RolloutGrid& grid
) {
	const int64_t length = static_cast<int64_t>(steps.Length());
	auto host = [&](auto& data, torch::ScalarType dtype, int64_t width = 0) {
		if (data.empty())
			return torch::Tensor();
		RG_ASSERT(static_cast<int64_t>(data.size()) == length * std::max<int64_t>(width, 1));
		const auto shape = width ? std::vector<int64_t>{length, width} : std::vector<int64_t>{length};
		return grid.Select(torch::from_blob(data.data(), shape, dtype));
	};

	RolloutTensors tensors;

	tensors.length = stepsCollected;
	tensors.states = grid.states.view({length, _obsSize});
	tensors.actionMasks = grid.masks.view({length, _numActions});
	tensors.logProbs = grid.logProbs.view({length});
	tensors.entropies = grid.entropies.view({length});
	tensors.actions = grid.actions.view({length});

	tensors.rewards = host(steps.rewards, torch::kFloat);
	tensors.terminals = host(steps.terminals, torch::kInt8);
	tensors.cuts = host(steps.cuts, torch::kUInt8);
	tensors.playerCounts = host(steps.playerCounts, torch::kInt8);
	tensors.arenaIndices = host(steps.arenaIndices, torch::kInt32);

	if (_envSet->rewardHeadLayout)
		tensors.headRewards = host(steps.headRewards, torch::kFloat, _envSet->rewardHeadLayout->GetNumHeads());

	tensors.validIndices = grid.validIndices;
	tensors.trainingIndices = grid.deviceValidIndices;
	if (grid.validIndices.defined())
		tensors.validMask = torch::from_blob(steps.valid.data(), {length}, torch::kUInt8);
	if (grid.cutStates.defined() && !steps.nextStates.empty())
		tensors.deviceNextTruncStates = grid.cutStates.narrow(0, 0, steps.nextStates.size() / _obsSize);

	if (!steps.nextStates.empty()) {
		const int64_t truncations = (int64_t)(steps.nextStates.size() / _obsSize);
		tensors.nextTruncStates = torch::from_blob(steps.nextStates.data(), {truncations, (int64_t)_obsSize}, torch::kFloat32);
	}

	report["Rewards/Average Step Reward"] = tensors.rewards.mean().item<float>();
	report["Progress/Collected Timesteps"] = stepsCollected;

	// Truncations count, so timeout-heavy drill stages report their real reset cadence; cuts end only the iteration, not the episode.
	const torch::Tensor endings = (tensors.terminals != 0) & (tensors.cuts == 0);
	const float terminalRate = endings.to(torch::kFloat32).mean().item<float>();
	if (terminalRate > 0.f)
		report["Gameplay/Episode Length"] = 1.f / terminalRate;

	ReportTimeoutEndings(tensors, endings, report);
	return tensors;
}

RocketForge::RolloutAdvantages RocketForge::Learner::ComputeAdvantages(
	const RolloutTensors& tensors,
	const RolloutValues& values,
	bool scaledRewards,
	Report& report
) {
	const auto heads = RocketForge::ReadRolloutRewardHeads(*_envSet, tensors.arenaIndices);
	const auto streams = _algorithm->ValueCritic().Streams(tensors, heads);
	return _advantageStage->Estimate(tensors, values, streams, scaledRewards, report);
}

void RocketForge::Learner::StageAddOnRows(
	const RolloutTensors& tensors,
	const RolloutAdvantages& advantages,
	const RolloutAddOns& addOns,
	ExperienceBuffer& experience
) {
	// SIL reads the policy observations before upload, and PPG snapshots them when saving a phase.
	experience.data.states = tensors.deviceStates.defined() ? tensors.deviceStates : tensors.states;
	addOns.StoreExperienceRows(tensors, advantages, experience);
}

void RocketForge::Learner::UploadExperience(
	const RolloutTensors& tensors,
	const RolloutAdvantages& advantages,
	const CriticTargets& targets,
	ExperienceBuffer& experience
) {
	const auto device = _algorithm->device;
	const bool nonBlocking = true;

	auto& data = experience.data;
	data.actions = tensors.actions.to(device, nonBlocking);
	data.logProbs = tensors.logProbs.to(device, nonBlocking);

	data.actionMasks = tensors.deviceActionMasks.defined() ? tensors.deviceActionMasks : tensors.actionMasks;
	data.goalTargets = advantages.goalTargets;
	data.addOnColumns = advantages.addOnColumns;
	data.advantages = advantages.advantages;
	data.targetValues = targets.targets;
	data.criticLossWeights = targets.lossWeights;
	data.entropyCoefficients = _algorithm->entropyController
		? _algorithm->entropyController->RowCoefficients(tensors.playerCounts)
		: TeamEntropyCoefficients(tensors.playerCounts, _algorithm->Config().policyUpdate);

	// GAE and fitted statistics use learner rows.
	// Place their smaller outputs back at the grid indices,
	// so the minibatch shuffle reads observations and masks directly from persistent storage.
	auto align = [&](torch::Tensor& field) {
		if (!field.defined())
			return;
		field = field.to(device, nonBlocking);

		if (tensors.trainingIndices.defined()) {
			auto shape = field.sizes().vec();
			shape[0] = data.states.size(0);
			auto full = torch::zeros(shape, field.options());
			full.index_copy_(0, tensors.trainingIndices, field);
			field = std::move(full);
		}
	};

	for (auto* field :
		 {&data.goalTargets,
		  &data.advantages,
		  &data.targetValues,
		  &data.criticLossWeights,
		  &data.arenaIndices,
		  &data.playerCounts,
		  &data.reachGoals,
		  &data.reachBallMoved,
		  &data.reachValid,
		  &data.scoringReturns,
		  &data.silWeights,
		  &data.entropyCoefficients})
		align(*field);

	for (torch::Tensor& column : data.addOnColumns)
		align(column);

	data.valid = tensors.validMask.defined() ? tensors.validMask.to(device, torch::kFloat32, nonBlocking) : torch::Tensor();
	experience.validRowIndices = tensors.validIndices;

	if (advantages.trains.defined())
		experience.TrainOnly(advantages.trains);
}

void RocketForge::Learner::PublishConsumedRollout(
	RolloutTrajectory& observed,
	const CollectedRollout& rollout,
	const RolloutTensors& tensors,
	const RolloutValues& values,
	const RolloutAdvantages& advantages,
	const CriticTargets& targets
) const {
	if (!_config.runtime.onRolloutConsumed)
		return;

	const RolloutTensors diagnostic = rollout.grid.DiagnosticTensors(tensors);

	if (rollout.grid.rows.reachFactors.defined() && tensors.headRewards.defined()) {
		const auto rewards = tensors.headRewards.contiguous();
		const float* first = rewards.data_ptr<float>();
		observed.headRewards.assign(first, first + rewards.numel());
	}

	_config.runtime.onRolloutConsumed({observed, diagnostic, values, advantages, targets});
}

void RocketForge::Learner::ApplyLearningRates(Report& report) {
	const float policyWarmStartMultiplier = _warmStart.PolicyLRMultiplier();
	const RocketForge::EffectiveLearningRates learningRates =
		UpdateLearningRates(_config.training, _totalTimesteps, policyWarmStartMultiplier);

	// Compared against the algorithm's live rates, since PPOLearner::LoadFrom re-applies its own values.
	if (learningRates.policy != _algorithm->PolicyLearningRate() || learningRates.critic != _algorithm->CriticLearningRate())
		_algorithm->SetLearningRates(learningRates.policy, learningRates.critic);

	report["Policy/Learning Rate"] = learningRates.policy;
	report["Critic/Learning Rate"] = learningRates.critic;
}

void RocketForge::Learner::ReportIteration(
	float collectionTime,
	float consumptionTime,
	int stepsCollected,
	const CudaGraphStats& graphStatsBefore,
	OpponentSlots& opponents,
	Report& report
) {
	ReportIterationSpeed(collectionTime, consumptionTime, stepsCollected, report);
	ReportDeviceMemory(report);

	opponents.FinishPfspIteration(report);
	ReportInferenceGraphStats(graphStatsBefore, report);
	opponents.ReportMetrics(report, stepsCollected);
}

void RocketForge::Learner::ReportIterationSpeed(float collectionTime, float consumptionTime, int stepsCollected, Report& report) {
	const double iterationTime = collectionTime + consumptionTime;

	report.SetPerSecond("Progress/Collection Steps Per Second", stepsCollected, collectionTime);
	report.SetPerSecond("Progress/Consumption Steps Per Second", stepsCollected, consumptionTime);
	report["Progress/Steps Per Second"] = iterationTime > 0 ? stepsCollected / iterationTime : 0;
	_algorithm->ReportSpeed(stepsCollected, iterationTime, report);

	report["Timing/Collection Time"] = collectionTime;
	report["Timing/Consumption Time"] = consumptionTime;
	report["Timing/Iteration Time"] = iterationTime;
}

void RocketForge::Learner::ReportDeviceMemory(Report& report) const {
#ifdef RG_CUDA_SUPPORT
	const torch::Device device = _algorithm->device;
	if (!device.is_cuda())
		return;

	namespace Allocator = c10::cuda::CUDACachingAllocator;
	constexpr auto AGGREGATE = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
	constexpr double BYTES_PER_GIB = 1 << 30;
	const c10::DeviceIndex index = device.has_index() ? device.index() : c10::cuda::current_device();
	const auto stats = Allocator::getDeviceStats(index);

	// The peak restarts each iteration, so it shows this iteration's high point rather than the run's.
	report["Timing/GPU Memory Peak GiB"] = stats.allocated_bytes[AGGREGATE].peak / BYTES_PER_GIB;
	report["Timing/GPU Memory Reserved GiB"] = stats.reserved_bytes[AGGREGATE].current / BYTES_PER_GIB;
	Allocator::resetPeakStats(index);
#else
	(void)report;
#endif
}

void RocketForge::Learner::ReportInferenceGraphStats(const CudaGraphStats& before, Report& report) {
	const CudaGraphStats after = ModelManager::GetCudaGraphStats();

	// A counter below its earlier value was reset in between, so its current value is the whole change.
	auto counterDelta = [](uint64_t afterCount, uint64_t beforeCount) {
		return afterCount >= beforeCount ? afterCount - beforeCount : afterCount;
	};

	report["Debug/Policy Inference CUDA Graph Captures"] = counterDelta(after.captures, before.captures);
	report["Debug/Policy Inference CUDA Graph Replays"] = counterDelta(after.replays, before.replays);
	report["Debug/Policy Inference CUDA Graph Persistent Input Replays"] =
		counterDelta(after.persistentInputReplays, before.persistentInputReplays);
	report["Debug/Policy Inference CUDA Graph Fallbacks"] = counterDelta(after.fallbacks, before.fallbacks);
	report["Debug/Policy Inference CUDA Graph Capture Failures"] = counterDelta(after.captureFailures, before.captureFailures);
	report["Debug/Policy Inference CUDA Graph Variant Limit Fallbacks"] =
		counterDelta(after.variantLimitFallbacks, before.variantLimitFallbacks);
	report["Debug/Policy Inference CUDA Graph Cache Entries"] = after.cacheEntries;
}

bool RocketForge::Learner::FinishIteration(int stepsCollected, const RocketForge::OpponentSlots& opponents, Report& report) {
	const uint64_t prevTimesteps = AdvanceProgress(stepsCollected, report);
	_warmStart.FinishIteration();

	if (_versions) {
		_versions->SetProtectedVersions(opponents.ProtectedRecentVersions());
		_versions->OnIteration(_algorithm.get(), report, _totalTimesteps, prevTimesteps);
	}

	// Every iteration's report goes out, the last one before a stop included.
	report.Finish();
	PublishReport(report, ConsoleMetricKeys(IsPeriodicMetricsIteration(_totalIterations)));

	return SaveAndCheckRunEnd(prevTimesteps);
}

uint64_t RocketForge::Learner::AdvanceProgress(int64_t stepsCollected, Report& report) {
	const uint64_t prevTimesteps = _totalTimesteps;
	_totalTimesteps += stepsCollected;
	report["Progress/Total Timesteps"] = _totalTimesteps;
	_totalIterations++;
	report["Progress/Total Iterations"] = _totalIterations;

	// A timestep is one player's decision, held for tickSkip ticks.
	constexpr double TICKS_PER_HOUR = RLGC::CommonValues::TICKS_PER_SECOND * 60.0 * 60.0;
	_totalGameTicks += static_cast<uint64_t>(stepsCollected) * _config.tickSkip;
	report["Progress/Game Hours"] = _totalGameTicks / TICKS_PER_HOUR;

	return prevTimesteps;
}

uint64_t RocketForge::Learner::GameTicksFromHistory(uint64_t totalTimesteps) const {
	const std::vector<TickSkipSpan>& history = _config.runtime.tickSkipHistory;
	if (history.empty())
		return totalTimesteps * _config.tickSkip;

	uint64_t gameTicks = 0;

	for (size_t i = 0; i < history.size(); i++) {
		// The oldest span also covers any steps before it, whose tick skip is unknown.
		const uint64_t start = i == 0 ? 0 : std::min(history[i].startTimestep, totalTimesteps);
		const uint64_t end = i + 1 < history.size() ? std::min(history[i + 1].startTimestep, totalTimesteps) : totalTimesteps;

		if (end > start)
			gameTicks += (end - start) * history[i].tickSkip;
	}

	return gameTicks;
}

void RocketForge::Learner::PublishReport(const Report& report, const std::vector<std::string>& displayedKeys) {
	if (_config.runtime.onIterationReport)
		_config.runtime.onIterationReport(report);

	SendMetrics(report);
	report.Display(displayedKeys);
}

bool RocketForge::Learner::TimestepTargetReached() const {
	const uint64_t target = _config.runtime.stopAtTotalTimesteps;
	return target > 0 && _totalTimesteps >= target;
}

bool RocketForge::Learner::StopIfTargetReached() {
	// A timestep target stops through the same path as RequestStop.
	if (TimestepTargetReached())
		RequestStop();

	return StopRequested();
}

bool RocketForge::Learner::SaveAndCheckRunEnd(uint64_t prevTimesteps) {
	if (StopIfTargetReached()) {
		SaveFinalCheckpoint();
		return true;
	}

	SaveCheckpointIfDue(prevTimesteps);

	const uint64_t iterationLimit = _config.runtime.stopAfterIterations;
	return iterationLimit > 0 && _totalIterations >= iterationLimit;
}

void RocketForge::Learner::SaveFinalCheckpoint() {
	if (!_config.runtime.checkpointFolder.empty())
		Save(true);
}

void RocketForge::Learner::SaveCheckpointIfDue(uint64_t prevTimesteps) {
	if (_config.runtime.checkpointFolder.empty())
		return;

	if (_config.tsPerSave == 0 || _totalTimesteps / _config.tsPerSave > prevTimesteps / _config.tsPerSave)
		Save();
}

void RocketForge::Learner::WarmStart::Arm() {
	_iterationsLeft = _config.enabled ? std::max(_config.iterations, 0) : 0;
	if (_iterationsLeft > 0)
		RG_LOG("[WarmStartPolicy] Activated on checkpoint load (" << _iterationsLeft << " iterations)");
}

void RocketForge::Learner::WarmStart::Serialize(RocketForge::JsonArchive& ar) {
	// Only an unfinished warm start is saved, so a file without the count loads as none.
	if (ar.IsLoading() || _iterationsLeft > 0)
		ar.Field("warm_start_iterations_left", _iterationsLeft, 0);
}

float RocketForge::Learner::WarmStart::PolicyLRMultiplier() {
	// A resumed run may have turned it off since the count was saved.
	if (!_config.enabled)
		_iterationsLeft = 0;

	if (_iterationsLeft > 0 && !_active) {
		RG_LOG("[WarmStartPolicy] Applying reduced policy LR (" << _iterationsLeft << " iterations left)");
		_active = true;
	}

	if (_iterationsLeft == 0 && _active) {
		RG_LOG("[WarmStartPolicy] Restoring base learning rates");
		_active = false;
	}

	return _active ? _config.policyLRMultiplier : 1.f;
}

void RocketForge::Learner::WarmStart::FinishIteration() {
	if (_iterationsLeft > 0)
		_iterationsLeft--;
}

RocketForge::Learner::~Learner() {
	// Wait for any in-flight async arena steps before the members tear down the envs.
	// EnvSet::Sync would rethrow a failed step's exception, which a destructor can't let out.
	RLGC::g_ThreadPool.WaitUntilDone();
}

RocketForge::Learner::CudaCacheRelease::~CudaCacheRelease() {
	// Release what LibTorch's allocators have cached,
	// so memory returns to baseline after training ends or between queue stages.
	// After a GPU fault this throws too, which a destructor can't let out.
	try {
		ModelManager::FreeDestroyedCudaGraphPools();
	} catch (const std::exception& error) {
		RG_LOG("Learner: couldn't release cached GPU memory: " << error.what());
	} catch (...) {
		RG_LOG("Learner: couldn't release cached GPU memory");
	}
}
