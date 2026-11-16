#include "ParamTestBenchmarkSetup.h"

#include "AgentModelPaths.h"
#include "ParamTestExpansion.h"
#include "Storage/BuildStorage.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <GigaLearnCPP/TrainingStorage.h>

#include <stdexcept>

using namespace std;

namespace fs = std::filesystem;

namespace RocketForgeTraining {
namespace {

	const char* START_LABEL = "start";

	fs::path LatestCheckpointPath(const BuildStorage& storage, const TrainingSegmentMetadata& segment)
	{
		return GGL::TrainingStorage::GetMostRecentCheckpointIn(storage.SegmentCheckpointsRoot(segment.folderName));
	}

	uint64_t CheckpointTimesteps(const fs::path& checkpointPath)
	{
		if (checkpointPath.empty())
			return 0;

		const string filename = checkpointPath.filename().string();
		if (!GGL::TrainingStorage::IsAllDigits(filename))
			return 0;

		return static_cast<uint64_t>(stoull(filename));
	}

	/** The model for the segment; the segment is marked eligible only once the model exists. */
	ModelBenchmarkSelectedModelSettings MakeEligibleModel(
		const ForgeSettings& settings,
		BuildStorage& storage,
		const string& label,
		TrainingSegmentMetadata segment)
	{
		ModelBenchmarkSelectedModelSettings model = MakeBenchmarkModel(settings.agentName, BuildNameOrDefault(settings), label, storage, segment);

		if (!segment.eligibleBenchmark) {
			segment.eligibleBenchmark = true;
			storage.SaveSegment(segment);
		}

		return model;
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

	if (paramTest.start.mode == ParamTestStart::Mode::Segment) {
		optional<TrainingSegmentMetadata> startSegment = storage.LoadSegmentById(paramTest.start.sourceSegmentId);
		if (!startSegment.has_value()) {
			setup.excludedArms.push_back(string(START_LABEL) + ": segment " + paramTest.start.sourceSegmentId + " was not found");
		} else {
			try {
				setup.models.push_back(MakeEligibleModel(settings, storage, START_LABEL, *startSegment));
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

		setup.models.push_back(MakeEligibleModel(settings, storage, arm.name, *finalSegment));
		++setup.finishedArms;
	}

	return setup;
}

string ParamTestBenchmarkSetupBlocker(const ParamTestBenchmarkSetup& setup)
{
	return setup.finishedArms == 0 ? "no arm has finished yet, so there is nothing to benchmark" : string();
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
			if (error)
				*error = "could not read the existing " + benchmarkSettingsPath.string() + ": " + (loaded.errors.empty() ? "unknown error" : loaded.errors.front());
			return false;
		}

		benchmarkSettings = std::move(loaded.value);
	}

	benchmarkSettings.selectedModels = setup.models;

	error_code createError;
	fs::create_directories(benchmarkSettingsPath.parent_path(), createError);

	return GGL::JsonSaveToFile(benchmarkSettings, benchmarkSettingsPath, error);
}
}
