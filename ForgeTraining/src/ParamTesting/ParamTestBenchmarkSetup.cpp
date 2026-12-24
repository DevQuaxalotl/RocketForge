#include "ParamTestBenchmarkSetup.h"

#include "AgentModelPaths.h"
#include "ParamTestExpansion.h"
#include "Storage/BuildStorage.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>

#include <stdexcept>

using namespace std;

namespace fs = std::filesystem;

namespace RocketForgeTraining {
namespace {

	const char* START_LABEL = "start";

	fs::path LatestCheckpointPath(const BuildStorage& storage, const TrainingSegmentMetadata& segment)
	{
		return RocketForge::CheckpointFolders::GetMostRecentCheckpointIn(storage.SegmentCheckpointsRoot(segment.folderName));
	}

	uint64_t CheckpointTimesteps(const fs::path& checkpointPath)
	{
		if (checkpointPath.empty())
			return 0;

		const string filename = checkpointPath.filename().string();
		if (!RocketForge::CheckpointFolders::IsAllDigits(filename))
			return 0;

		return static_cast<uint64_t>(stoull(filename));
	}

	/** A model that could be benchmarked, with the segment it came from. */
	struct Candidate {
		ModelBenchmarkSelectedModelSettings model;
		TrainingSegmentMetadata segment;
		bool isArm = false;
	};

	Candidate MakeCandidate(
		const ForgeSettings& settings,
		const BuildStorage& storage,
		const string& label,
		const TrainingSegmentMetadata& segment,
		bool isArm
	) {
		return {MakeBenchmarkModel(settings.agentName, BuildNameOrDefault(settings), label, storage, segment), segment, isArm};
	}

	/** Fills the setup with the candidates that play the first finished arm's game mode, and marks their segments eligible. */
	void SelectOneGameMode(ParamTestBenchmarkSetup& setup, BuildStorage& storage, vector<Candidate>& candidates) {
		vector<optional<RocketSim::GameMode>> modes;
		optional<RocketSim::GameMode> armMode;

		for (const Candidate& candidate : candidates) {
			optional<RocketSim::GameMode>& mode = modes.emplace_back();

			try {
				mode = ResolveModelGameMode(candidate.model.agentName, candidate.model.trainingSetupPath);
			} catch (const exception& error) {
				setup.excludedArms.push_back(candidate.model.sourceLabel + ": " + error.what());
				continue;
			}

			// The start segment comes first, but the arms are what the test compares.
			if (candidate.isArm && !armMode)
				armMode = mode;
		}

		setup.gameMode = armMode.value_or(RocketSim::GameMode::SOCCAR);

		for (size_t i = 0; i < candidates.size(); i++) {
			Candidate& candidate = candidates[i];
			if (!modes[i])
				continue;

			if (armMode && *modes[i] != setup.gameMode) {
				setup.excludedArms.push_back(
					candidate.model.sourceLabel + ": plays " + RocketForge::FormatGameModeName(*modes[i]) +
					", and the benchmark compares " + RocketForge::FormatGameModeName(setup.gameMode) + " models"
				);
				continue;
			}

			if (!candidate.segment.eligibleBenchmark) {
				candidate.segment.eligibleBenchmark = true;
				storage.SaveSegment(candidate.segment);
			}

			setup.models.push_back(std::move(candidate.model));
			setup.finishedArms += candidate.isArm;
		}
	}
}

ModelBenchmarkSelectedModelSettings MakeBenchmarkModel(
	const string& agentName,
	const string& buildName,
	const string& displayName,
	const BuildStorage& storage,
	const TrainingSegmentMetadata& segment)
{
	const fs::path checkpointPath = LatestCheckpointPath(storage, segment);
	if (checkpointPath.empty())
		throw runtime_error("Param Testing: segment has no saved checkpoint: " + segment.segmentId);

	ModelBenchmarkSelectedModelSettings model = {};
	model.agentName = agentName;
	model.buildName = buildName;
	model.stageName = segment.stageName;
	model.sourceLabel = displayName;
	model.versionId = segment.segmentId;
	model.checkpointPath = checkpointPath;
	model.trainingSetupPath = storage.SegmentRoot(segment.folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME;
	model.agentSetupSource = ModelBenchmarkAgentSetupSource::SavedSegment;
	model.latestTimesteps = CheckpointTimesteps(checkpointPath);
	model.notes = segment.notes;
	return model;
}

ParamTestBenchmarkSetup BuildParamTestBenchmarkSetup(const ForgeSettings& settings)
{
	if (!settings.paramTest.has_value())
		throw runtime_error("Benchmark setup requires a param test.");

	const ParamTestSettings& paramTest = *settings.paramTest;
	BuildStorage storage(ResolveAgentModelsFolder(settings.agentName), BuildNameOrDefault(settings));

	ParamTestBenchmarkSetup setup;
	vector<Candidate> candidates;

	if (paramTest.start.mode == ParamTestStart::Mode::Segment) {
		optional<TrainingSegmentMetadata> startSegment = storage.LoadSegmentById(paramTest.start.sourceSegmentId);
		if (!startSegment.has_value()) {
			setup.excludedArms.push_back(string(START_LABEL) + ": segment " + paramTest.start.sourceSegmentId + " was not found");
		} else {
			try {
				const bool isArm = false;
				candidates.push_back(MakeCandidate(settings, storage, START_LABEL, *startSegment, isArm));
			} catch (const runtime_error& error) {
				setup.excludedArms.push_back(string(START_LABEL) + ": " + error.what());
			}
		}
	}

	const uint64_t finalTarget = paramTest.chain.empty() ? 0 : paramTest.chain.back().targetTotalTimesteps;

	for (const ParamTestArm& arm : paramTest.arms) {
		if (arm.skipped) {
			setup.excludedArms.push_back(arm.name + ": skipped");
			continue;
		}

		const bool finalSlotRecorded = arm.segmentIds.size() == paramTest.chain.size() && !arm.segmentIds.empty() && !arm.segmentIds.back().empty();
		if (!finalSlotRecorded) {
			setup.excludedArms.push_back(arm.name + ": not trained through the last chain stage");
			continue;
		}

		optional<TrainingSegmentMetadata> finalSegment = storage.LoadSegmentById(LatestArmSegmentId(arm));
		if (!finalSegment.has_value()) {
			setup.excludedArms.push_back(arm.name + ": final segment " + LatestArmSegmentId(arm) + " was not found");
			continue;
		}

		const uint64_t timesteps = CheckpointTimesteps(LatestCheckpointPath(storage, *finalSegment));
		if (timesteps < finalTarget) {
			setup.excludedArms.push_back(arm.name + ": stopped at " + to_string(timesteps) + " of " + to_string(finalTarget) + " timesteps");
			continue;
		}

		const bool isArm = true;
		candidates.push_back(MakeCandidate(settings, storage, arm.name, *finalSegment, isArm));
	}

	SelectOneGameMode(setup, storage, candidates);

	return setup;
}

string ParamTestBenchmarkSetupBlocker(const ParamTestBenchmarkSetup& setup)
{
	if (setup.finishedArms == 0)
		return "no finished arm can be benchmarked";

	if (!IsModelBenchmarkGameMode(setup.gameMode))
		return "the benchmark doesn't play " + RocketForge::FormatGameModeName(setup.gameMode);

	return {};
}

bool WriteParamTestBenchmarkSetup(const ParamTestBenchmarkSetup& setup, const fs::path& benchmarkSettingsPath, string* error)
{
	const string blocker = ParamTestBenchmarkSetupBlocker(setup);
	if (!blocker.empty()) {
		if (error)
			*error = blocker;
		return false;
	}

	ModelBenchmarkSettings benchmarkSettings;

	if (fs::exists(benchmarkSettingsPath)) {
		ModelBenchmarkSettingsLoadResult loaded = LoadModelBenchmarkSettings(benchmarkSettingsPath);
		if (!loaded.ok) {
			const std::string reason = loaded.errors.empty() ? "unknown error" : loaded.errors.front().ToString();
			if (error)
				*error = "could not read the existing " + benchmarkSettingsPath.string() + ": " + reason;

			return false;
		}

		benchmarkSettings = std::move(loaded.value);
	}

	benchmarkSettings.SwitchGameMode(setup.gameMode);
	benchmarkSettings.selectedModels = setup.models;

	error_code createError;
	fs::create_directories(benchmarkSettingsPath.parent_path(), createError);

	return RocketForge::JsonSaveToFile(benchmarkSettings, benchmarkSettingsPath, error);
}
}
