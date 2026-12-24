#include "ForgeTraining.h"
#include "ForgeTrainingInternal.h"
#include "AgentModelPaths.h"
#include "StageQueue/StageQueueRunner.h"
#include "StageQueue/StageQueueSignals.h"
#include "StageRegistry.h"
#include "StaticOpponents/SkillReferenceSelection.h"
#include "TrainingStage.h"
#include "Inference/InferenceModelSource.h"
#include "ModelBenchmark/CheckpointFingerprint.h"
#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"
#include "Utils/Sha256.h"

#include <ForgePython/WandbMetricSink.h>
#include <RocketSim/Engine.h>
#include <RLGymCPP/ThreadPool.h>
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Networks/ModelNames.h>
#include <RocketForgeLearner/Opponents/StaticSelectionKey.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>

using namespace RLGC; // RLGymCPP
using namespace RocketForge;

// Protect the learner lifetime while external controls request a cooperative stop.
static std::mutex s_activeLearnerMutex;
static RocketForge::Learner* s_activeLearner = nullptr;
static std::once_flag s_trainingInitOnce;

/** The stage as its own code sets it up, or null when either name isn't registered, as in a queue entry for a removed stage. */
static std::unique_ptr<TrainingStage> CreateRegisteredStage(const std::string& agentName, const std::string& stageName) {
	const std::vector<std::string> agents = AgentRegistry::GetAvailableAgents();
	const std::vector<std::string> stages = StageRegistry::GetAvailableStages();
	if (std::find(agents.begin(), agents.end(), agentName) == agents.end() ||
		std::find(stages.begin(), stages.end(), stageName) == stages.end())
		return nullptr;

	return StageRegistry::Create(stageName, AgentRegistry::Create(agentName));
}

std::unique_ptr<TrainingStage> RocketForgeTraining::CreateQueueStage(
	const std::string& agentName,
	const std::string& stageName,
	const GlobalSettings& globals,
	const StageSettings* entry
) {
	static const StageSettings defaults;
	const StageSettings& stage = entry ? *entry : defaults;
	std::unique_ptr<Agent> agent = AgentRegistry::Create(agentName);
	if (!agent)
		return nullptr;

	if (stage.agentSetupOverride.has_value())
		ApplyAgentSetupSnapshot(*agent, stage.agentSetupOverride.value());

	std::unique_ptr<TrainingStage> newStage = StageRegistry::Create(stageName, std::move(agent));
	if (!newStage)
		return nullptr;

	if (stage.preserveRestoredAgentSetup)
		newStage->SetPreserveRestoredAgentSetup(true);

	newStage->learnerConfig.sendMetrics = globals.metricsEnabled;
	newStage->learnerConfig.sendDebugMetrics = globals.debugMetrics;
	if (stage.warmStartPolicy)
		newStage->learnerConfig.training.warmStart.enabled = *stage.warmStartPolicy;
	if (stage.warmStartIterations)
		newStage->learnerConfig.training.warmStart.iterations = *stage.warmStartIterations;
	if (stage.staticOpponentsEnabled)
		newStage->learnerConfig.opponents.trainAgainstStaticOpponents = *stage.staticOpponentsEnabled;
	newStage->learnerConfig.runtime.staticOpponentAgentFactory = [](const std::string& sourceAgentName) {
		return AgentRegistry::Create(sourceAgentName);
	};
	newStage->transfer = stage.transfer;
	newStage->learnerConfig.runtime.stopAtTotalTimesteps = stage.EffectiveTarget();

	// Explicit overrides take precedence over the queue entry's settings.
	if (entry)
		newStage->SetParameterOverrides(stage.parameterOverrides);

	newStage->SetExecutionOverrides(globals.executionOverrides, globals.fitGamesToStages);

	if (!globals.skillTestingEnabled)
		newStage->learnerConfig.skillTracker.enabled = false;

	return newStage;
}

bool RocketForgeTraining::StageTrainsAgainstStaticOpponents(
	const std::string& agentName,
	const std::string& stageName,
	const std::optional<bool>& setting
) {
	if (setting)
		return *setting;

	const std::unique_ptr<TrainingStage> stage = CreateRegisteredStage(agentName, stageName);

	return stage && stage->learnerConfig.opponents.trainAgainstStaticOpponents;
}

RocketForge::WarmStartConfig RocketForgeTraining::StageWarmStart(const std::string& agentName, const std::string& stageName) {
	const std::unique_ptr<TrainingStage> stage = CreateRegisteredStage(agentName, stageName);

	return stage ? stage->learnerConfig.training.warmStart : RocketForge::WarmStartConfig{};
}

std::unique_ptr<TrainingStage> RocketForgeTraining::CreateTrainingStage(
	const std::string& agentName,
	const std::string& stageName,
	const GlobalSettings& globals,
	const StageSettings& stage
) {
	return CreateQueueStage(agentName, stageName, globals, &stage);
}

void RocketForgeTraining::InitializeTraining()
{
	std::call_once(s_trainingInitOnce, []()
	{
		RocketSim::Init(RocketSim::CollisionMeshesFolder());
	});
}

// Reads one float from the teacher's training setup; a malformed value stops with the parameter and file named.
static float ParseTeacherSetupFloat(const TrainingSetupParameter& parameter, const std::filesystem::path& setupPath) {
	float value = 0.f;
	if (!TryParseOverrideFloat(parameter.value, value))
		RG_ERR_CLOSE("Teacher setup " << setupPath << " has an invalid \"" << parameter.name << "\": \"" << parameter.value << "\"");

	return value;
}

static TransferLearnConfig MakeTransferConfig(const TrainingStage& stage)
{
	const auto& settings = *stage.transfer;
	const std::filesystem::path path = std::filesystem::absolute(RocketForgeTraining::ResolveSavedRepoPath(settings.teacherCheckpoint));
	const auto source = std::filesystem::exists(path.parent_path().parent_path() / TrainingSetupSnapshot::FILE_NAME)
		|| path.parent_path().filename() == "checkpoints"
		? FromSegmentCheckpoint(settings.teacherAgent, path) : FromImportedModel(settings.teacherAgent, path);
	auto resolved = ResolveInferenceAgent(source);

	TransferLearnConfig transfer;
	transfer.oldModelsPath = resolved.checkpointFolder;
	transfer.teacherIdentity = RocketForgeTraining::FingerprintCheckpoint(resolved.checkpointFolder, source.setupSnapshotPath);
	if (transfer.teacherIdentity.empty())
		RG_ERR_CLOSE("Cannot fingerprint teacher checkpoint " << resolved.checkpointFolder);

	bool hasTeacherStats = false;
	const auto statsPath = resolved.checkpointFolder / RUNNING_STATS_FILE_NAME;
	if (std::filesystem::exists(statsPath)) {
		std::ifstream input(statsPath);
		const nlohmann::json stats = nlohmann::json::parse(input);
		if (stats.contains("obs_stat") && !stats.at("obs_stat").is_null()) {
			hasTeacherStats = true;
			Sha256 hash;
			hash.Update(stats.at("obs_stat").dump());
			transfer.teacherIdentity += "/" + Sha256::ToHex(hash.Finish());
		}
	}

	transfer.teacherIdentity = settings.teacherAgent + "/" + transfer.teacherIdentity;

	if (!source.setupSnapshotPath.empty()) {
		if (auto snapshot = LoadExistingTrainingSetupSnapshot(source.setupSnapshotPath)) {
			for (const auto& parameter : snapshot->hyperparameters) {
				if (parameter.name == "Policy Temperature")
					transfer.teacherTemperature = ParseTeacherSetupFloat(parameter, source.setupSnapshotPath);
				else if (parameter.name == "Min Action Probability")
					transfer.teacherProbabilityFloor = ParseTeacherSetupFloat(parameter, source.setupSnapshotPath);
				else if (parameter.name == "Min Obs STD")
					transfer.teacherMinObsStd = ParseTeacherSetupFloat(parameter, source.setupSnapshotPath);
				else if (parameter.name == "Max Obs Mean Range")
					transfer.teacherMaxObsMean = ParseTeacherSetupFloat(parameter, source.setupSnapshotPath);
				else if (parameter.name == "Standardize Obs" && parameter.value == "true" && !hasTeacherStats)
					RG_ERR_CLOSE("Teacher checkpoint is missing its saved observation statistics: " << statsPath);
			}
		}
	}

	transfer.teacherAgent = std::move(resolved.agent);
	transfer.studentAgent = stage.agent.get();
	transfer.makeOldObsFn = [teacher = transfer.teacherAgent] { return teacher->MakeConfiguredObsBuilder(); };
	transfer.makeOldActFn = [teacher = transfer.teacherAgent] { return teacher->MakeActionParser(); };
	if (!settings.actionMap.empty())
		transfer.mapActsFn = [map = settings.actionMap](const Player&, const GameState&) { return map; };
	static_cast<RocketForge::TransferEvaluationConfig&>(transfer) = settings;
	transfer.batchSize = settings.batchSize;
	transfer.microBatchSize = settings.microBatchSize;
	transfer.reverseKlFraction = settings.reverseKlFraction;
	const int maxSize = std::min(stage.agent->GetMaxBenchmarkTeamSize(), transfer.teacherAgent->GetMaxBenchmarkTeamSize());
	for (int size = 1; size <= maxSize; size++)
		transfer.evaluationTeamSizes.push_back(size);

	return transfer;
}

static void RunLearner(const RocketForge::TrainingStage* stage, bool newSegment)
{
	for (RocketSim::EngineId engine : RocketForge::RequiredEngines(RocketForge::CaptureAgentSetupSnapshot(*stage->agent)))
		RocketSim::RequireEngine(engine);

	RG_LOG("Training simulator: " << RocketSim::GetEngineInfo(stage->learnerConfig.engine).displayName);
	RG_LOG("Ball predictor: " << RocketSim::EngineDisplayName(stage->agent->GetBallPredictionEngineVersion()));

	RocketForgeTraining::InitializeTraining();

	auto learnerConfig = stage->learnerConfig;
	if (learnerConfig.sendMetrics && !learnerConfig.runtime.openMetricSink)
		learnerConfig.runtime.openMetricSink = RocketForge::OpenWandbMetricSink;
	if (stage->transfer) {
		learnerConfig.opponents.trainAgainstRecentVersions = false;
		learnerConfig.opponents.trainAgainstStaticOpponents = false;
		learnerConfig.savePolicyVersions = false;
		learnerConfig.skillTracker.enabled = false;
	}

	std::unique_ptr<RocketForge::Learner> learner =
		std::make_unique<RocketForge::Learner>(stage->environmentCreateFunc, learnerConfig, stage->MakeStepCallback());

	learner->onRemoteStopRequested = &RocketForgeTraining::RequestStop;

	{
		std::lock_guard lock(s_activeLearnerMutex);
		s_activeLearner = learner.get();

		// A stop or skip raised while the stage was being set up had no learner to reach.
		if (RocketForgeTraining::StageQueueSignalState::IsAnyRaised())
			learner->RequestStop();
	}

	try {
		if (stage->transfer) {
			// A bootstrap may inherit weights from a different transfer run.
			if (newSegment)
				learner->ResetTransferProgress();

			learner->StartTransferLearn(MakeTransferConfig(*stage));
		} else {
			learner->Start();
		}
	} catch (...) {
		std::lock_guard lock(s_activeLearnerMutex);
		s_activeLearner = nullptr;
		throw;
	}

	{
		std::lock_guard lock(s_activeLearnerMutex);
		s_activeLearner = nullptr;
	}
}

static std::string StageBuildName(const RocketForge::TrainingStage& stage) {
	const std::string& buildName = stage.learnerConfig.runtime.buildName;
	return buildName.empty() ? RocketForge::DEFAULT_BUILD_NAME : buildName;
}

static void SyncStaticOpponentsIfEnabled(const RocketForge::TrainingStage* stage)
{
	if (!stage || !stage->agent || stage->transfer)
		return;

	if (!stage->learnerConfig.opponents.trainAgainstStaticOpponents)
		return;

	RocketForgeTraining::SyncStaticOpponentSelection(stage->agent->agentName, StageBuildName(*stage));
}

static void SyncSkillReferencesIfEnabled(const RocketForge::TrainingStage* stage)
{
	if (!stage || !stage->agent || stage->transfer)
		return;

	if (!stage->learnerConfig.skillTracker.enabled)
		return;

	RocketForgeTraining::SyncSkillReferenceSelection(stage->agent->agentName, StageBuildName(*stage));
}

void RocketForgeTraining::RequestStop()
{
	StageQueueSignalState::RaiseStop();

	std::lock_guard lock(s_activeLearnerMutex);
	RocketForge::Learner* learner = s_activeLearner;
	if (learner)
		learner->RequestStop();
}

void RocketForgeTraining::LaunchContinueTraining(RocketForge::TrainingStage* stage) {
	if (!stage)
		return;

	if (stage->learnerConfig.runtime.segmentId.empty())
		RG_ERR_CLOSE("ContinueTraining requires a configured training segment.");

	stage->learnerConfig.runtime.resetRunIdOnLoad = false;
	SyncStaticOpponentsIfEnabled(stage);
	SyncSkillReferencesIfEnabled(stage);
	RunLearner(stage, false);
}

void RocketForgeTraining::LaunchNewStageTraining(RocketForge::TrainingStage* stage, bool clearRunId) {
	if (!stage)
		return;

	if (stage->learnerConfig.runtime.segmentId.empty())
		RG_ERR_CLOSE("StartNewStage requires a configured training segment.");

	stage->learnerConfig.runtime.resetRunIdOnLoad = clearRunId;
	SyncStaticOpponentsIfEnabled(stage);
	SyncSkillReferencesIfEnabled(stage);
	RG_LOG("StartNewStage: Using preconfigured segment checkpoint root " << stage->learnerConfig.runtime.checkpointFolder);
	RunLearner(stage, true);
}

void RocketForgeTraining::ApplyProcessSettings(const RocketForge::ProcessSettings& settings) {
	// The restriction comes first because the pool sizes itself from the process affinity.
	static std::once_flag performanceCoresOnce;
	if (settings.performanceCoresOnly)
		std::call_once(performanceCoresOnce, [] { RLGC::RestrictProcessToPerformanceCores(); });

	const RLGC::ThreadPoolConfig pool = {.threads = settings.collectionThreads, .idleSpinMicros = settings.idleSpinMicroseconds};
	if (!RLGC::g_ThreadPool.Configure(pool))
		RG_LOG(
			"The collection threads already started, so the new Collection Threads and Idle Spin Microseconds take effect after a restart"
		);
}

RocketForgeTraining::RunResult RocketForgeTraining::RunTraining(
	ForgeSettings& settings,
	const std::filesystem::path& settingsPath,
	const StageEvents& events)
{
	return RunTraining(settings, RunPersistence{ settingsPath }, events);
}

RocketForgeTraining::RunResult RocketForgeTraining::RunTraining(
	ForgeSettings& settings,
	const RunPersistence& persistence,
	const StageEvents& events)
{
	ApplyProcessSettings(RocketForge::ReadProcessSettings(settings.globals.executionOverrides));

	return RunStageQueue(settings, persistence, events);
}

void RocketForgeTraining::RequestSkipStage()
{
	StageQueueSignalState::RaiseSkip();

	std::lock_guard lock(s_activeLearnerMutex);
	RocketForge::Learner* learner = s_activeLearner;
	if (learner)
		learner->RequestStop();
}
