#include "StageQueueRunner.h"
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketSim/Engine.h>
#include "StageQueueSignals.h"
#include "QueueFileChanges.h"
#include "UnusedPolicies.h"
#include "ParamTesting/ParamTestBenchmarkSetup.h"
#include "ParamTesting/ParamTestExpansion.h"
#include "ForgeTrainingInternal.h"
#include "AgentModelPaths.h"
#include "Storage/BuildStorage.h"
#include "Storage/SettingsFileLock.h"
#include "Storage/TrainingBuildLock.h"
#include "StaticOpponents/StaticOpponentSelection.h"
#include "TrainingSetup/SegmentVersioning.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"
#include "TrainingSetup/VersionManagement.h"
#include "TrainingStage.h"

#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <vector>

namespace fs = std::filesystem;

namespace RocketForgeTraining {

	std::string MetricsProjectName(const ForgeSettings& settings) {
		return settings.globals.metricsProject.empty() ? settings.agentName : settings.globals.metricsProject;
	}

	std::string MakeWandbRunName(const std::string& wandbGroup, const TrainingSegmentMetadata& segment) {
		const std::string runName = wandbGroup + " - " + segment.segmentId + " - " + segment.stageName;
		return segment.branchName.empty() || segment.branchName == "main" ? runName : segment.branchName + " - " + runName;
	}

	namespace {
		/**
		 * A finished run's result stands even when the benchmark setup cannot be written, so a failure is only reported:
		 * warned on stderr and returned for the caller to show. Returns empty on success.
		 */
		std::string WriteParamTestBenchmarkSetupOrWarn(const ForgeSettings& settings, const fs::path& benchmarkSettingsPath)
		{
			std::string error;
			try {
				// The arms' slots are filled from the expanded stages only when progress is persisted.
				ForgeSettings recorded = settings;
				RecordParamTestProgress(recorded);

				const ParamTestBenchmarkSetup setup = BuildParamTestBenchmarkSetup(recorded);
				for (const std::string& excluded : setup.excludedArms)
					std::cout << "[Queue] Benchmark setup leaves out arm " << excluded << "\n";

				std::string writeError;
				if (!WriteParamTestBenchmarkSetup(setup, benchmarkSettingsPath, &writeError))
					error = writeError;
			} catch (const std::exception& buildError) {
				error = std::string("could not build it: ") + buildError.what();
			}

			if (!error.empty())
				std::cerr << "[Queue] Warning: the param-test benchmark setup was not written: " << error << "\n";

			return error;
		}

		std::string NormalizeBranchName(const std::string& branchName)
		{
			const size_t first = branchName.find_first_not_of(" \t\r\n");
			if (first == std::string::npos)
				return "main";

			const size_t last = branchName.find_last_not_of(" \t\r\n");
			return branchName.substr(first, last - first + 1);
		}

		std::string SelectedBootstrapSegmentId(const StageSettings& entry)
		{
			if (entry.bootstrap.mode == BootstrapConfig::Mode::ContinueExisting ||
				entry.bootstrap.mode == BootstrapConfig::Mode::ContinueLatest) {
				return entry.bootstrap.selectedExistingVersionId;
			}

			if (entry.bootstrap.mode == BootstrapConfig::Mode::LoadFromOtherStage)
				return entry.bootstrap.sourceVersionId;

			return {};
		}

		bool BranchModeStartsNewPath(BootstrapConfig::BranchMode mode)
		{
			return mode == BootstrapConfig::BranchMode::CreateNew ||
				mode == BootstrapConfig::BranchMode::ContinueSelected;
		}

		bool SegmentNeverCheckpointed(const CheckpointInfo& info)
		{
			return info.segmentExists && !info.hasCheckpoints && !info.trained;
		}

		// A run that failed before its first checkpoint leaves a segment with no model to load
		// or branch from. Retrain it in place from the segment it was originally created from;
		// the bootstrap fields can't be trusted for that, since they may name the empty segment itself.
		StageAction RetrainSegmentInPlace(const std::string& segmentId, const CheckpointInfo& info)
		{
			StageAction action;
			action.kind = ActionKind::StartNew;
			action.startNewReuseSegmentId = segmentId;
			action.startNewSourceSegmentId = info.parentSegmentId;
			return action;
		}

		std::string MakeWandbGroupName(const std::string& buildName)
		{
			return buildName;
		}

		bool UpdateWandbNames(const ForgeSettings& settings, TrainingSegmentMetadata& segment)
		{
			const std::string oldProject = segment.wandbProject;
			const std::string oldGroup = segment.wandbGroup;
			const std::string oldRunName = segment.wandbRunName;
			const std::string buildName = segment.buildName.empty()
				? BuildNameOrDefault(settings)
				: segment.buildName;

			segment.wandbProject = MetricsProjectName(settings);
			segment.wandbGroup = MakeWandbGroupName(buildName);
			segment.wandbRunName = MakeWandbRunName(segment.wandbGroup, segment);

			return oldProject != segment.wandbProject ||
				oldGroup != segment.wandbGroup ||
				oldRunName != segment.wandbRunName;
		}

		// A newer autosave is promoted first, so a branch records a source that outlives the temp folder's cleanup.
		fs::path LatestCheckpointPath(const BuildStorage& storage, TrainingSegmentMetadata& segment) {
			storage.PromoteNewestAutosave(segment);
			return RocketForge::CheckpointFolders::GetMostRecentCheckpointIn(storage.SegmentCheckpointsRoot(segment.folderName));
		}

		std::optional<TrainingSegmentMetadata> LatestBuildSegment(const BuildStorage& storage)
		{
			BuildMetadata build = storage.LoadBuild();
			if (build.activeSegmentId.empty())
				return std::nullopt;

			return storage.LoadSegmentById(build.activeSegmentId);
		}

		// Shared by the real run and its dry-walk resolvers so they all decide from the same first-stage target.
		void PrepareFirstStageContinueLatest(ForgeSettings& settings, const BuildStorage& storage)
		{
			if (settings.stages.empty() || settings.stages.front().bootstrap.mode != BootstrapConfig::Mode::ContinueLatest)
				return;

			std::optional<TrainingSegmentMetadata> latest = LatestBuildSegment(storage);
			settings.stages.front().bootstrap.selectedExistingVersionId = latest.has_value() ? latest->segmentId : std::string();
			if (latest.has_value() && settings.stages.front().bootstrap.branchMode == BootstrapConfig::BranchMode::ContinueExisting)
				settings.stages.front().branchName = NormalizeBranchName(latest->branchName);
		}

		uint64_t ParseCheckpointTimesteps(const fs::path& checkpoint)
		{
			const std::string name = checkpoint.filename().string();
			if (!RocketForge::CheckpointFolders::IsAllDigits(name))
				return 0;
			return static_cast<uint64_t>(std::stoull(name));
		}

		fs::path PreferredSegmentResumeRoot(const BuildStorage& storage, const TrainingSegmentMetadata& segment)
		{
			const std::optional<ResolvedCheckpoint> latest = storage.LatestSegmentCheckpoint(segment.folderName);
			if (!latest.has_value())
				return storage.SegmentCheckpointsRoot(segment.folderName);

			if (latest->isAutosave)
				RG_LOG("Resuming " << segment.segmentId << " from autosave " << latest->folder);

			return latest->root;
		}

		void CleanupSegmentTempCheckpoints(const BuildStorage& storage, const TrainingSegmentMetadata& segment)
		{
			const fs::path tempRoot = storage.SegmentTempCheckpointsRoot(segment.folderName);
			if (tempRoot.empty() || !fs::exists(tempRoot))
				return;

			if (RocketForge::CheckpointFolders::FindCheckpointDirs(storage.SegmentCheckpointsRoot(segment.folderName)).empty())
				return;

			try {
				fs::remove_all(tempRoot);
			} catch (const std::exception& e) {
				RG_LOG("Warning: failed to remove segment temp checkpoints " << tempRoot << ": " << e.what());
			}
		}

		void ConfigureStageIdentityForSegmentSnapshot(
			const BuildStorage& storage,
			const ForgeSettings& settings,
			RocketForge::TrainingStage* stage,
			const std::string& segmentId,
			const std::string& stageName)
		{
			RocketForge::LearnerRuntimeConfig& runtimeConfig = stage->learnerConfig.runtime;
			runtimeConfig.buildName = BuildNameOrDefault(settings);
			runtimeConfig.segmentId = segmentId;
			runtimeConfig.trainingStageName = stageName;
			runtimeConfig.staticOpponentsRegistryPath = storage.StaticOpponentsPath();
			runtimeConfig.skillReferencesRegistryPath = storage.SkillReferencesPath();
			stage->ApplyParameterOverrides();
		}

		/**
		 * What entry would now train differently from the setup segmentId was trained with.
		 * Empty when they match or the segment has no saved setup.
		 */
		std::vector<RocketForge::TrainingSetupDiff> FinishedSegmentSetupChanges(
			const BuildStorage& storage,
			const ForgeSettings& settings,
			const StageSettings& entry,
			const std::string& segmentId
		) {
			const std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(segmentId);
			if (!segment)
				return {};

			const auto saved = RocketForge::LoadExistingTrainingSetupSnapshot(
				storage.SegmentRoot(segment->folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME
			);
			const auto stage = CreateTrainingStage(settings.agentName, entry.stageName, settings.globals, entry);
			if (!saved || !stage)
				return {};

			RocketForge::RestorePpoHeadDefaults(*stage, *saved);
			ConfigureStageIdentityForSegmentSnapshot(storage, settings, stage.get(), segment->segmentId, segment->stageName);

			const RocketForge::TrainingSetupSnapshot current = RocketForge::MakeTrainingSetupSnapshot(stage.get(), segment->segmentId);
			if (BuildStorage::MakeSetupHash(current) == segment->setupHash)
				return RocketForge::DiffStageSetups(saved->stageSetup, current.stageSetup);

			std::vector<RocketForge::TrainingSetupDiff> changes = RocketForge::DiffTrainingSetupSnapshots(saved.value(), current);

			// A segment can continue under another warm start, but its finished model came from the saved one.
			const std::vector<RocketForge::TrainingSetupDiff> warmStart = RocketForge::DiffWarmStartSettings(saved.value(), current);
			changes.insert(changes.end(), warmStart.begin(), warmStart.end());
			return changes;
		}

		/** FinishedSegmentSetupChanges, but empty when the entry's overrides are the ones the segment recorded, in any order. */
		std::vector<RocketForge::TrainingSetupDiff> OverrideChangesSinceTraining(
			const BuildStorage& storage,
			const ForgeSettings& settings,
			const StageSettings& entry,
			const std::string& segmentId
		) {
			const std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(segmentId);
			if (!segment)
				return {};

			const fs::path setupPath = storage.SegmentRoot(segment->folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME;
			const auto saved = RocketForge::LoadTrainingSetupSnapshot(setupPath);
			if (!saved)
				return {};

			const std::vector<StageParameterOverride>& trained = saved->parameterOverrides;
			const std::vector<StageParameterOverride>& current = entry.parameterOverrides;
			if (std::is_permutation(trained.begin(), trained.end(), current.begin(), current.end()))
				return {};

			return FinishedSegmentSetupChanges(storage, settings, entry, segmentId);
		}

		/** True when the entry only records its predecessor's segment, because that was already past the entry's target. */
		bool AliasesPreviousEntry(const ForgeSettings& settings, size_t stageIndex) {
			return !IsChainStart(settings, stageIndex) &&
				settings.stages[stageIndex].createdSegmentId == settings.stages[stageIndex - 1].createdSegmentId;
		}

		std::string FormatSetupChanges(const std::vector<RocketForge::TrainingSetupDiff>& changes) {
			std::ostringstream text;
			for (size_t i = 0; i < changes.size(); ++i)
				text << (i ? ", " : "") << changes[i].field << ": " << changes[i].savedValue << " -> " << changes[i].currentValue;

			return text.str();
		}

		void SaveSegmentTrainingSetupSnapshot(
			const BuildStorage& storage,
			const TrainingSegmentMetadata& segment,
			const RocketForge::TrainingSetupSnapshot& snapshot
		) {
			std::string error = {};
			if (!RocketForge::JsonSaveToFile(
					snapshot,
					storage.SegmentRoot(segment.folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME,
					&error
				)) {
				RG_ERR_CLOSE("Failed to save training setup snapshot for " << segment.segmentId << ": " << error);
			}
		}

		/** The setup stage trains segmentId with as stageName, after pointing the stage at that segment. */
		RocketForge::TrainingSetupSnapshot MakeSegmentTrainingSetupSnapshot(
			const BuildStorage& storage,
			const ForgeSettings& settings,
			RocketForge::TrainingStage* stage,
			const std::string& segmentId,
			const std::string& stageName
		) {
			ConfigureStageIdentityForSegmentSnapshot(storage, settings, stage, segmentId, stageName);

			return RocketForge::MakeTrainingSetupSnapshot(stage, segmentId);
		}
	}

	static CheckpointInfo InspectBuildSegment(const BuildStorage& storage, const std::string& segmentId) {
		CheckpointInfo info;
		if (segmentId.empty())
			return info;

		std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(segmentId);
		info.segmentExists = segment.has_value();
		if (!segment.has_value())
			return info;
		info.stageName = segment->stageName;
		info.parentSegmentId = segment->parentSegmentId;
		info.rowParentSegmentId = segment->rowParentSegmentId;

		// Autosaves count: a run that stopped before its first durable save still has a model to resume or branch from.
		const std::optional<ResolvedCheckpoint> latest = storage.LatestSegmentCheckpoint(segment->folderName);
		info.hasCheckpoints = latest.has_value();
		info.trained = !segment->lastTrainedAt.empty() || segment->endTimestep > 0;
		if (info.hasCheckpoints)
			info.latestTimesteps = latest->timesteps;

		return info;
	}

	CheckpointInfo InspectSegmentFromDisk(const std::string& agentName, const std::string& buildName, const std::string& segmentId) {
		if (segmentId.empty())
			return {};

		return InspectBuildSegment(BuildStorage(ResolveAgentModelsFolder(agentName), buildName), segmentId);
	}

	StageAction DecideAction(const ForgeSettings& settings, size_t i, const SegmentInspector& inspect)
	{
		const StageSettings& entry = settings.stages[i];
		const bool chainStart = IsChainStart(settings, i);
		StageAction action;

		if (!entry.createdSegmentId.empty()) {
			CheckpointInfo info = inspect(settings.agentName, entry.stageName, entry.createdSegmentId);
			const bool userExplicitlyChoseNew = chainStart && entry.bootstrap.mode == BootstrapConfig::Mode::New;
			const std::string selectedBootstrapSegmentId = SelectedBootstrapSegmentId(entry);
			const bool userPickedDifferentExistingSegment = chainStart &&
				!selectedBootstrapSegmentId.empty() &&
				selectedBootstrapSegmentId != entry.createdSegmentId;
			std::string overrideVersionId;
			if (entry.versionOverride.has_value())
				overrideVersionId = RocketForge::MakeSegmentVersionId(entry.versionOverride->major, entry.versionOverride->minor);
			const bool userRequestedNewRevisionFromSegment = chainStart &&
				!selectedBootstrapSegmentId.empty() &&
				((!overrideVersionId.empty() && overrideVersionId != entry.createdSegmentId) ||
				 BranchModeStartsNewPath(entry.bootstrap.branchMode) ||
				 entry.versionIncrement != VersionIncrement::None);
			const bool userRequestedNewRevisionFromLaterSegment =
				!chainStart &&
				(BranchModeStartsNewPath(entry.bootstrap.branchMode) ||
				 (!overrideVersionId.empty() && overrideVersionId != entry.createdSegmentId) ||
				 entry.versionIncrement != VersionIncrement::None);
			const bool bypassCreatedSegment =
				userExplicitlyChoseNew ||
				userPickedDifferentExistingSegment ||
				userRequestedNewRevisionFromSegment ||
				userRequestedNewRevisionFromLaterSegment;

			if (!bypassCreatedSegment && info.segmentExists && info.hasCheckpoints && info.latestTimesteps >= entry.EffectiveTarget()) {
				action.kind = ActionKind::Skip;
				action.skipReason = "Segment already at or past target.";
				action.skipSegmentId = entry.createdSegmentId;
				return action;
			}

			if (SegmentNeverCheckpointed(info) && !bypassCreatedSegment) {
				action = RetrainSegmentInPlace(entry.createdSegmentId, info);

				// A segment that took over the row goes on from the row's earlier segment, not from the previous row.
				if (!chainStart && !info.rowParentSegmentId.has_value())
					action.startNewSourceSegmentId = settings.stages[i-1].createdSegmentId;
				return action;
			}

			if (info.segmentExists && !bypassCreatedSegment) {
				action.kind = ActionKind::Continue;
				action.continueSegmentId = entry.createdSegmentId;
				return action;
			}
		}

		// 1) Chain-start bootstrap.
		if (chainStart) {
			switch (entry.bootstrap.mode) {
				case BootstrapConfig::Mode::New:
					action.kind = ActionKind::StartNew;
					return action;

				case BootstrapConfig::Mode::ContinueLatest:
				case BootstrapConfig::Mode::ContinueExisting: {
					// If no version was selected (e.g. CLI fresh-agent path), treat as StartNew.
					if (entry.bootstrap.selectedExistingVersionId.empty()) {
						action.kind = ActionKind::StartNew;
						return action;
					}

					CheckpointInfo info = inspect(settings.agentName, entry.stageName, entry.bootstrap.selectedExistingVersionId);
					if (BranchModeStartsNewPath(entry.bootstrap.branchMode) ||
						entry.versionOverride.has_value() ||
						entry.versionIncrement != VersionIncrement::None) {
						if (SegmentNeverCheckpointed(info))
							return RetrainSegmentInPlace(entry.bootstrap.selectedExistingVersionId, info);

						action.kind = ActionKind::StartNew;
						action.startNewSourceStage     = entry.stageName;
						action.startNewSourceSegmentId = entry.bootstrap.selectedExistingVersionId;
						return action;
					}

					if (info.hasCheckpoints && info.latestTimesteps >= entry.EffectiveTarget()) {
						action.kind = ActionKind::Skip;
						action.skipReason = "Selected existing version already at target.";
						action.skipSegmentId = entry.bootstrap.selectedExistingVersionId;
						return action;
					}

					if (SegmentNeverCheckpointed(info))
						return RetrainSegmentInPlace(entry.bootstrap.selectedExistingVersionId, info);

					action.kind = ActionKind::Continue;
					action.continueSegmentId = entry.bootstrap.selectedExistingVersionId;
					return action;
				}

				case BootstrapConfig::Mode::LoadFromOtherStage:
					if (entry.bootstrap.sourceVersionId.empty()) {
						action.kind = ActionKind::StartNew;
						return action;
					}

					if (BranchModeStartsNewPath(entry.bootstrap.branchMode) ||
						entry.versionOverride.has_value() ||
						entry.versionIncrement != VersionIncrement::None) {
						const CheckpointInfo info = inspect(settings.agentName, entry.bootstrap.sourceStage, entry.bootstrap.sourceVersionId);
						if (SegmentNeverCheckpointed(info))
							return RetrainSegmentInPlace(entry.bootstrap.sourceVersionId, info);

						action.kind = ActionKind::StartNew;
						action.startNewSourceStage     = entry.bootstrap.sourceStage;
						action.startNewSourceSegmentId = entry.bootstrap.sourceVersionId;
						return action;
					}

					{
						CheckpointInfo info = inspect(settings.agentName, entry.bootstrap.sourceStage, entry.bootstrap.sourceVersionId);
						if (info.hasCheckpoints && info.latestTimesteps >= entry.EffectiveTarget()) {
							action.kind = ActionKind::Skip;
							action.skipReason = "Selected existing segment already at target.";
							action.skipSegmentId = entry.bootstrap.sourceVersionId;
							return action;
						}

						if (SegmentNeverCheckpointed(info))
							return RetrainSegmentInPlace(entry.bootstrap.sourceVersionId, info);
					}

					action.kind = ActionKind::Continue;
					action.continueSegmentId = entry.bootstrap.sourceVersionId;
					return action;
			}
		}

		// 2) Later entry in a chain with no created segment yet -> StartNew from previous stage.
		const StageSettings& prev = settings.stages[i - 1];
		if (!prev.createdSegmentId.empty()) {
			CheckpointInfo prevInfo = inspect(settings.agentName, prev.stageName, prev.createdSegmentId);
			if (prevInfo.hasCheckpoints && prevInfo.latestTimesteps >= entry.EffectiveTarget()) {
				action.kind = ActionKind::Skip;
				action.skipReason = "Previous segment already at or past target.";
				action.skipSegmentId = prev.createdSegmentId;
				return action;
			}
		}

		action.kind = ActionKind::StartNew;
		action.startNewSourceStage     = prev.stageName;
		action.startNewSourceSegmentId = prev.createdSegmentId;
		return action;
	}

	bool PrepareQueueLineage(ForgeSettings& settings, const SegmentInspector& inspect)
	{
		// Reconcile the persisted queue with the segment chain that will actually run.
		// Once an entry trains or switches outputs, every descendant must be recreated.

		bool mutated = false;

		// The versions that other entries ask for, which a recreated entry must leave to them.
		std::set<std::string> takenOverrideIds;

		for (const StageSettings& entry : settings.stages) {
			if (entry.versionOverride.has_value())
				takenOverrideIds.insert(RocketForge::MakeSegmentVersionId(entry.versionOverride->major, entry.versionOverride->minor));
		}

		const auto majorOf = [](const std::string& segmentId) -> std::optional<int> {
			const auto revision = BuildStorage::TryParseSegmentRevision(segmentId);
			return revision.has_value() ? std::optional<int>(revision->major) : std::nullopt;
		};

		// The major version of the segment that the entry will create, or nullopt when only its creation decides it.
		const auto newSegmentMajor = [](const StageSettings& entry, std::optional<int> parentMajor) -> std::optional<int> {
			if (entry.versionOverride.has_value())
				return entry.versionOverride->major;

			return entry.versionIncrement == VersionIncrement::Major ? std::nullopt : parentMajor;
		};

		// Recording a segment replaced the branch and numbering that the user asked for,
		// so the segment that takes its place would otherwise be a plain minor revision.
		const auto forgetCreatedSegment = [&](StageSettings& entry, std::optional<int> parentMajor) {
			entry.createdSegmentId.clear();
			mutated = true;

			const bool asksForNewRevision = BranchModeStartsNewPath(entry.bootstrap.branchMode) || entry.versionOverride.has_value() ||
				entry.versionIncrement != VersionIncrement::None;

			// A revision asked for since then is newer than the saved request.
			if (!entry.requestedSetup.has_value() || asksForNewRevision)
				return;

			const RequestedStageSetup& requested = *entry.requestedSetup;
			entry.branchName = requested.branchName;
			entry.versionIncrement = requested.versionIncrement;
			entry.versionOverride = requested.versionOverride;
			entry.bootstrap = requested.bootstrap;

			if (!entry.versionOverride.has_value())
				return;

			// The segment being replaced keeps its id, so the new one takes the next free id in the same major version.
			// After a parent in that version, a plain minor revision is that id, and it can't collide with the entries before it.
			if (parentMajor == entry.versionOverride->major) {
				entry.versionOverride.reset();
				return;
			}

			const auto overrideId = [&] {
				return RocketForge::MakeSegmentVersionId(entry.versionOverride->major, entry.versionOverride->minor);
			};

			while (takenOverrideIds.contains(overrideId()) || inspect(settings.agentName, entry.stageName, overrideId()).segmentExists)
				entry.versionOverride->minor++;

			takenOverrideIds.insert(overrideId());
		};

		bool invalidateFollowing = false;
		std::string previousOutputSegmentId;
		std::optional<int> previousOutputMajor;

		for (size_t i = 0; i < settings.stages.size(); ++i) {
			StageSettings& entry = settings.stages[i];
			const bool chainStart = IsChainStart(settings, i);

			// A chain start does not descend from the entry before it, so earlier chains never invalidate it.
			if (chainStart) {
				invalidateFollowing = false;
				previousOutputSegmentId.clear();
				previousOutputMajor = majorOf(SelectedBootstrapSegmentId(entry));
			}

			if (invalidateFollowing) {
				if (!entry.createdSegmentId.empty())
					forgetCreatedSegment(entry, previousOutputMajor);

				previousOutputMajor = newSegmentMajor(entry, previousOutputMajor);
				continue;
			}

			// A completed queue entry either aliases its predecessor (because its target
			// was already reached) or owns a child segment of that predecessor. Anything
			// else is stale after a stage edit, reorder, or external settings change.
			if (!chainStart && !entry.createdSegmentId.empty() &&
				entry.createdSegmentId != previousOutputSegmentId) {
				const CheckpointInfo info = inspect(settings.agentName, entry.stageName, entry.createdSegmentId);
				const bool stageChanged = info.segmentExists &&
					!info.stageName.empty() && info.stageName != entry.stageName;
				const bool parentChanged = info.segmentExists && info.RowParent() != previousOutputSegmentId;
				if (!info.segmentExists || stageChanged || parentChanged) {
					forgetCreatedSegment(entry, previousOutputMajor);
					previousOutputMajor = newSegmentMajor(entry, previousOutputMajor);
					invalidateFollowing = true;
					continue;
				}
			}

			const std::string originalSegmentId = entry.createdSegmentId;
			const StageAction action = DecideAction(settings, i, inspect);
			if (action.kind == ActionKind::Skip)
				previousOutputSegmentId = action.skipSegmentId;
			else if (action.kind == ActionKind::Continue)
				previousOutputSegmentId = action.continueSegmentId;
			else
				previousOutputSegmentId = action.startNewReuseSegmentId;

			previousOutputMajor =
				previousOutputSegmentId.empty() ? newSegmentMajor(entry, previousOutputMajor) : majorOf(previousOutputSegmentId);

			// Continuing or creating changes the weights that every later entry must
			// bootstrap from. A skip is stable only when it resolves to the same output ID.
			if (action.kind != ActionKind::Skip || previousOutputSegmentId != originalSegmentId)
				invalidateFollowing = true;
		}

		return mutated;
	}

	std::vector<QueueCheckpoint> ResolveQueueCheckpoints(const ForgeSettings& settings, const BuildStorage& storage) {
		const SegmentInspector inspect = [&storage](const std::string&, const std::string&, const std::string& id) {
			return InspectBuildSegment(storage, id);
		};
		ForgeSettings prepared = settings;
		PrepareFirstStageContinueLatest(prepared, storage);
		PrepareQueueLineage(prepared, inspect);

		std::vector<QueueCheckpoint> checkpoints;
		checkpoints.reserve(prepared.stages.size());

		for (size_t i = 0; i < prepared.stages.size(); ++i) {
			const StageAction action = DecideAction(prepared, i, inspect);
			std::string& output = prepared.stages[i].createdSegmentId;

			// A new row may read an existing checkpoint, but its own output isn't available to the next row yet.
			if (action.kind == ActionKind::StartNew) {
				checkpoints.push_back({action.kind, action.startNewSourceSegmentId});
				output.clear();
			} else {
				output = action.kind == ActionKind::Continue ? action.continueSegmentId : action.skipSegmentId;
				checkpoints.push_back({action.kind, output});
			}
		}

		return checkpoints;
	}

	void FlipBootstrapToContinueExisting(StageSettings& entry, const std::string& segmentId)
	{
		// Keep createdSegmentId and the selected resume target in lockstep. Downstream
		// entries use createdSegmentId as their bootstrap source, so updating only the
		// visible selection silently leaves them on the old lineage.
		entry.createdSegmentId = segmentId;
		entry.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
		entry.bootstrap.branchMode = BootstrapConfig::BranchMode::ContinueExisting;
		entry.bootstrap.selectedExistingVersionId = segmentId;
		entry.versionIncrement = VersionIncrement::None;
		entry.versionOverride.reset();

		// Source-stage fields no longer apply once we've baked their effect into the
		// new segment's checkpoint; clear them to keep the JSON tidy.
		entry.bootstrap.sourceStage.clear();
		entry.bootstrap.sourceVersionId.clear();
	}

	namespace {
		bool IsRevisionAfterOrEqual(const RocketForge::SegmentVersionNumber& a, const RocketForge::SegmentVersionNumber& b) {
			return a.major > b.major || (a.major == b.major && a.minor >= b.minor);
		}

		/** Revisions of every segment in the build plus the ids already predicted earlier in the same plan. */
		std::vector<RocketForge::SegmentVersionNumber> CollectKnownRevisions(
			const BuildStorage& storage,
			const std::vector<std::string>& plannedSegmentIds
		) {
			std::vector<RocketForge::SegmentVersionNumber> revisions;

			for (const std::string& segmentId : storage.UsedSegmentIds()) {
				if (std::optional<RocketForge::SegmentVersionNumber> parsed = BuildStorage::TryParseSegmentRevision(segmentId))
					revisions.push_back(parsed.value());
			}

			for (const std::string& plannedId : plannedSegmentIds) {
				if (std::optional<RocketForge::SegmentVersionNumber> parsed = BuildStorage::TryParseSegmentRevision(plannedId))
					revisions.push_back(parsed.value());
			}

			return revisions;
		}

		std::optional<RocketForge::SegmentVersionNumber> FindLatestRevision(const std::vector<RocketForge::SegmentVersionNumber>& revisions
		) {
			std::optional<RocketForge::SegmentVersionNumber> latest = {};

			for (const RocketForge::SegmentVersionNumber& revision : revisions) {
				if (!latest.has_value() || IsRevisionAfterOrEqual(revision, latest.value()))
					latest = revision;
			}
			return latest;
		}

		std::optional<RocketForge::SegmentVersionNumber> FindLatestRevisionInMajor(
			const std::vector<RocketForge::SegmentVersionNumber>& revisions,
			int major
		) {
			std::vector<RocketForge::SegmentVersionNumber> inMajor;

			for (const RocketForge::SegmentVersionNumber& revision : revisions) {
				if (revision.major == major)
					inMajor.push_back(revision);
			}
			return FindLatestRevision(inMajor);
		}

		std::string MakeSegmentRevisionId(const RocketForge::SegmentVersionNumber& version) {
			return BuildStorage::MakeSegmentId(version.major, version.minor);
		}

		std::optional<RocketForge::SegmentVersionNumber> FindMinorIncrementBaseRevision(
			const std::vector<RocketForge::SegmentVersionNumber>& revisions,
			const std::string& parentSegmentId
		) {
			std::optional<RocketForge::SegmentVersionNumber> parent = BuildStorage::TryParseSegmentRevision(parentSegmentId);
			if (!parent.has_value())
				return FindLatestRevision(revisions);

			std::optional<RocketForge::SegmentVersionNumber> latestInParentMajor = FindLatestRevisionInMajor(revisions, parent->major);
			if (latestInParentMajor.has_value() && IsRevisionAfterOrEqual(latestInParentMajor.value(), parent.value()))
				return latestInParentMajor;

			return parent;
		}
	}

	std::string ResolveNewSegmentId(
		const BuildStorage& storage,
		const StageSettings& entry,
		const std::string& reuseSegmentId,
		const std::string& parentSegmentId,
		const std::vector<std::string>& plannedSegmentIds)
	{
		if (!reuseSegmentId.empty())
			return reuseSegmentId;

		if (entry.versionOverride.has_value()) {
			const std::string overrideId = MakeSegmentRevisionId(entry.versionOverride.value());
			const bool planned = std::find(plannedSegmentIds.begin(), plannedSegmentIds.end(), overrideId) != plannedSegmentIds.end();

			// Taking an existing id would resume that segment's checkpoints and overwrite its history.
			if (planned)
				throw SegmentVersionTakenError(
					"Version " + overrideId + " is also created by an earlier stage of this queue; choose a different version."
				);

			const std::vector<std::string> usedIds = storage.UsedSegmentIds();
			if (std::find(usedIds.begin(), usedIds.end(), overrideId) != usedIds.end())
				throw SegmentVersionTakenError(
					"Version " + overrideId + " already exists in " + storage.BuildRoot().string() +
					"; continue it, or choose a new version."
				);

			return overrideId;
		}

		const std::vector<RocketForge::SegmentVersionNumber> revisions = CollectKnownRevisions(storage, plannedSegmentIds);

		if (entry.versionIncrement == VersionIncrement::Major) {
			std::optional<RocketForge::SegmentVersionNumber> latest = FindLatestRevision(revisions);
			if (!latest.has_value())
				return BuildStorage::MakeSegmentId(1, 0);

			RocketForge::SegmentVersionNumber next = latest.value();
			next.major += 1;
			next.minor = 0;
			return MakeSegmentRevisionId(next);
		}

		std::optional<RocketForge::SegmentVersionNumber> base = FindMinorIncrementBaseRevision(revisions, parentSegmentId);
		if (!base.has_value())
			return BuildStorage::MakeSegmentId(1, 0);

		RocketForge::SegmentVersionNumber next = base.value();
		next.minor += 1;
		return MakeSegmentRevisionId(next);
	}

	std::vector<QueuePlanEntry> PlanQueue(const ForgeSettings& settingsIn, const BuildStorage& storage, const SegmentInspector& inspect)
	{
		std::vector<QueuePlanEntry> plan;
		std::vector<std::string> plannedSegmentIds;

		// Operate on a copy: planning must never mutate the caller's settings.
		ForgeSettings settings = settingsIn;
		PrepareFirstStageContinueLatest(settings, storage);
		PrepareQueueLineage(settings, inspect);

		for (size_t i = 0; i < settings.stages.size(); ++i) {
			StageSettings& entry = settings.stages[i];
			const StageAction action = DecideAction(settings, i, inspect);

			QueuePlanEntry planEntry;
			planEntry.stageIndex = i;
			planEntry.stageName = entry.stageName;
			planEntry.kind = action.kind;
			planEntry.targetTotalTimesteps = entry.EffectiveTarget();

			switch (action.kind) {
				case ActionKind::Skip:
					planEntry.segmentId = action.skipSegmentId;
					planEntry.skipReason = action.skipReason;
					break;
				case ActionKind::Continue:
					planEntry.segmentId = action.continueSegmentId;
					break;
				case ActionKind::StartNew:
					planEntry.sourceStage = action.startNewSourceStage;
					planEntry.sourceSegmentId = action.startNewSourceSegmentId;
					planEntry.segmentId = ResolveNewSegmentId(
						storage, entry, action.startNewReuseSegmentId, action.startNewSourceSegmentId, plannedSegmentIds);
					break;
			}

			if (action.kind != ActionKind::StartNew && !planEntry.segmentId.empty())
				planEntry.currentTimesteps = inspect(settings.agentName, entry.stageName, planEntry.segmentId).latestTimesteps;

			const std::string& neededSegmentId = action.kind == ActionKind::StartNew ? planEntry.sourceSegmentId : planEntry.segmentId;
			const bool planned = std::find(plannedSegmentIds.begin(), plannedSegmentIds.end(), neededSegmentId) != plannedSegmentIds.end();

			if (!neededSegmentId.empty() && !planned) {
				const CheckpointInfo needed = inspect(settings.agentName, entry.stageName, neededSegmentId);

				if (!needed.segmentExists)
					planEntry.missingSegmentId = neededSegmentId;
				else if (needed.trained && !needed.hasCheckpoints)
					planEntry.missingCheckpointsSegmentId = neededSegmentId;
			}

			// Later entries bootstrap from this entry's output, as a real run records once the stage finishes.
			if (!planEntry.segmentId.empty()) {
				FlipBootstrapToContinueExisting(entry, planEntry.segmentId);
				plannedSegmentIds.push_back(planEntry.segmentId);
			}

			plan.push_back(std::move(planEntry));
		}

		return plan;
	}

	std::vector<QueuePlanEntry> PlanQueue(const ForgeSettings& settings)
	{
		const std::string buildName = BuildNameOrDefault(settings);
		BuildStorage storage(ResolveAgentModelsFolder(settings.agentName), buildName);
		SegmentInspector inspect = [&](const std::string& agentName, const std::string&, const std::string& id) {
			return InspectSegmentFromDisk(agentName, buildName, id);
		};
		return PlanQueue(settings, storage, inspect);
	}

	static std::string DescribeMissingCheckpoints(const QueuePlanEntry& entry) {
		return "Stage " + std::to_string(entry.stageIndex + 1) + " (" + entry.stageName + "): segment " +
			entry.missingCheckpointsSegmentId +
			" was trained, but its checkpoints aren't on this computer. Pull them, or choose another segment to start from.";
	}

	std::vector<std::string> ValidateQueuePlan(const ForgeSettings& settings) {
		if (settings.agentName.empty() || settings.stages.empty())
			return {};

		std::vector<std::string> errors;

		try {
			for (const QueuePlanEntry& entry : PlanQueue(settings)) {
				// ValidateParamTestAgainstBuild reports a param test's start segment once instead of once per arm.
				const bool isTestStart =
					settings.paramTest.has_value() && entry.missingCheckpointsSegmentId == settings.paramTest->start.sourceSegmentId;

				if (!entry.missingCheckpointsSegmentId.empty() && !isTestStart)
					errors.push_back(DescribeMissingCheckpoints(entry));

				if (entry.missingSegmentId.empty() || settings.paramTest.has_value())
					continue;

				errors.push_back(
					"Stage " + std::to_string(entry.stageIndex + 1) + " (" + entry.stageName + "): segment " + entry.missingSegmentId +
					" isn't in build " + BuildNameOrDefault(settings) + ". Choose another segment to start from."
				);
			}
		} catch (const SegmentVersionTakenError& error) {
			errors.push_back(error.what());
		}

		return errors;
	}

	QueueStart ResolveQueueStart(const ForgeSettings& settings, const BuildStorage& storage, const SegmentInspector& inspect)
	{
		QueueStart result;

		for (const QueuePlanEntry& planEntry : PlanQueue(settings, storage, inspect)) {
			if (planEntry.kind == ActionKind::Skip)
				continue;

			result.resolved = true;
			result.stageName = planEntry.stageName;
			result.segmentId = planEntry.segmentId;
			result.isNew = planEntry.kind == ActionKind::StartNew;
			return result;
		}

		return result;
	}

	QueueStart ResolveQueueStart(const ForgeSettings& settings)
	{
		const std::string buildName = BuildNameOrDefault(settings);
		BuildStorage storage(ResolveAgentModelsFolder(settings.agentName), buildName);
		SegmentInspector inspect = [&](const std::string& agentName, const std::string&, const std::string& id) {
			return InspectSegmentFromDisk(agentName, buildName, id);
		};
		return ResolveQueueStart(settings, storage, inspect);
	}

	std::vector<std::string> ResolveQueueSegmentIds(const ForgeSettings& settings, const BuildStorage& storage, const SegmentInspector& inspect)
	{
		std::vector<std::string> ids = {};
		std::set<std::string> seen = {};
		auto addId = [&](const std::string& id) {
			if (!id.empty() && seen.insert(id).second)
				ids.push_back(id);
		};

		for (const StageSettings& entry : settings.stages) {
			addId(entry.createdSegmentId);
			addId(entry.bootstrap.selectedExistingVersionId);
			addId(entry.bootstrap.sourceVersionId);
		}

		for (const std::string& id : settings.finishedRunSegmentIds)
			addId(id);

		// A skipped arm expands to no entries, but its recorded segments still belong to the run.
		if (settings.paramTest.has_value()) {
			for (const ParamTestArm& arm : settings.paramTest->arms) {
				for (const std::string& id : arm.segmentIds)
					addId(id);
			}
		}

		try {
			for (const QueuePlanEntry& planEntry : PlanQueue(settings, storage, inspect)) {
				addId(planEntry.sourceSegmentId);
				addId(planEntry.segmentId);
			}
		} catch (const SegmentVersionTakenError&) {
			// A finished queue asks for its version again, and that segment exists by now. What it trained is already listed above.
		}

		return ids;
	}

	namespace {
		/** Replaces what the segment records about its setup with the entry's, on disk too. */
		void UpdateSegmentSetupMetadata(
			BuildStorage& storage,
			const ForgeSettings& settings,
			const StageSettings& entry,
			TrainingSegmentMetadata& segment,
			const RocketForge::TrainingSetupSnapshot& snapshot,
			const std::string& setupHash
		) {
			segment.buildName = BuildNameOrDefault(settings);
			segment.branchName = NormalizeBranchName(entry.branchName);
			segment.stageName = entry.stageName;
			segment.setupHash = setupHash;
			segment.updatedAt = BuildStorage::MakeTimestamp();
			segment.notes = entry.versionNotes;
			UpdateWandbNames(settings, segment);
			storage.SaveSegment(segment);
			SaveSegmentTrainingSetupSnapshot(storage, segment, snapshot);
		}

		TrainingSegmentMetadata CreateSegmentMetadata(
			BuildStorage& storage,
			const ForgeSettings& settings,
			RocketForge::TrainingStage* stage,
			const StageSettings& entry,
			const std::string& reuseSegmentId,
			const std::string& parentSegmentId,
			const fs::path& sourceCheckpoint)
		{
			const std::string timestamp = BuildStorage::MakeTimestamp();
			const std::string buildName = BuildNameOrDefault(settings);
			const std::string segmentId = ResolveNewSegmentId(storage, entry, reuseSegmentId, parentSegmentId);

			stage->ApplySegmentId(segmentId, entry.versionNotes);
			const RocketForge::TrainingSetupSnapshot snapshot =
				MakeSegmentTrainingSetupSnapshot(storage, settings, stage, segmentId, entry.stageName);

			// A reused segment keeps its folder even when another stage retrains it, so its id never names two folders.
			const std::optional<TrainingSegmentMetadata> reused = storage.LoadSegmentById(reuseSegmentId);

			TrainingSegmentMetadata segment = {};
			segment.segmentId = segmentId;
			segment.folderName = reused ? reused->folderName : storage.MakeSegmentFolderName(segmentId, entry.stageName);
			segment.buildName = buildName;
			segment.parentSegmentId = parentSegmentId;
			segment.branchName = NormalizeBranchName(entry.branchName);
			segment.status = "active";
			segment.stageName = entry.stageName;
			segment.setupHash = BuildStorage::MakeSetupHash(snapshot);
			segment.createdAt = timestamp;
			segment.updatedAt = timestamp;
			segment.startTimestep = ParseCheckpointTimesteps(sourceCheckpoint);
			segment.sourceCheckpointPath = sourceCheckpoint.empty() ? std::string() : storage.MakeRelativeToBuild(sourceCheckpoint);
			UpdateWandbNames(settings, segment);
			segment.notes = entry.versionNotes;
			return segment;
		}

		void SaveBuildAfterSegment(BuildStorage& storage, const TrainingSegmentMetadata& segment)
		{
			BuildMetadata build = storage.LoadBuild();
			build.activeSegmentId = segment.segmentId;
			build.activeTimesteps = segment.endTimestep;
			build.totalTrainedTimesteps = 0;

			for (const TrainingSegmentMetadata& existing : storage.ListSegments())
				build.totalTrainedTimesteps += existing.endTimestep >= existing.startTimestep ? existing.endTimestep - existing.startTimestep : 0;

			build.updatedAt = BuildStorage::MakeTimestamp();
			storage.SaveBuild(build);
		}

		void RefreshSegmentCheckpointMetadata(
			BuildStorage& storage,
			const std::string& segmentId,
			const std::string& folderName,
			uint64_t timesteps,
			const fs::path& checkpointFolder)
		{
			if (storage.RecordSavedCheckpoint(segmentId, folderName, timesteps, checkpointFolder))
				return;

			RG_LOG("Reconciling checkpoint metadata for segment " << segmentId);
			std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(segmentId);
			if (!segment.has_value()) {
				RG_LOG("Warning: checkpoint save completed for missing segment " << segmentId);
				return;
			}

			storage.RefreshSegmentCheckpoints(segment.value(), true);
			storage.SaveSegment(segment.value());
			SaveBuildAfterSegment(storage, segment.value());
		}

		/** The tick skips segment and its ancestors trained at, oldest first; currentTickSkip stands in where a setup recorded none. */
		std::vector<RocketForge::TickSkipSpan> TickSkipHistory(
			const BuildStorage& storage,
			const TrainingSegmentMetadata& segment,
			int currentTickSkip
		) {
			RocketForge::AgentSetupSnapshot current;
			current.tickSkip = currentTickSkip;

			std::vector<RocketForge::TickSkipSpan> history;
			std::set<std::string> seen;
			std::optional<TrainingSegmentMetadata> ancestor = segment;

			while (ancestor && seen.insert(ancestor->segmentId).second) {
				// An unreadable setup only makes the game hours less exact, so it doesn't stop training.
				const auto setup = RocketForge::LoadTrainingSetupSnapshot(
					storage.SegmentRoot(ancestor->folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME
				);
				history.push_back({ancestor->startTimestep, RocketForge::ResolvePlayingAgentSetup(setup, current).tickSkip});
				ancestor = storage.LoadSegmentById(ancestor->parentSegmentId);
			}

			std::reverse(history.begin(), history.end());
			return history;
		}

		void ConfigureStageForSegment(
			BuildStorage& storage,
			const ForgeSettings& settings,
			RocketForge::TrainingStage* stage,
			TrainingSegmentMetadata& segment,
			const fs::path& checkpointLoadFolder)
		{
			const fs::path checkpointFolder = storage.SegmentCheckpointsRoot(segment.folderName);
			const fs::path tempCheckpointFolder = storage.SegmentTempCheckpointsRoot(segment.folderName);

			if (checkpointLoadFolder.empty()) {
				if (const std::optional<fs::path> promoted = storage.PromoteNewestAutosave(segment))
					RG_LOG("Promoted autosave " << promoted->filename() << " of " << segment.segmentId << " before resuming");
			}

			stage->ApplySegmentId(segment.segmentId, segment.notes);
			RocketForge::LearnerRuntimeConfig& runtimeConfig = stage->learnerConfig.runtime;
			runtimeConfig.buildName = BuildNameOrDefault(settings);
			runtimeConfig.segmentId = segment.segmentId;
			runtimeConfig.trainingStageName = segment.stageName;
			runtimeConfig.checkpointFolder = tempCheckpointFolder;
			runtimeConfig.checkpointSnapshotFolder = checkpointFolder;
			runtimeConfig.persistCheckpointSnapshotsDuringTraining = settings.globals.persistSegmentSnapshotsDuringTraining;
			runtimeConfig.bootstrapCheckpoint = !checkpointLoadFolder.empty();
			runtimeConfig.checkpointLoadFolder = checkpointLoadFolder.empty()
				? PreferredSegmentResumeRoot(storage, segment)
				: checkpointLoadFolder;
			runtimeConfig.recentPolicyVersionsFolder = storage.RecentPolicyVersionsRoot();
			runtimeConfig.recentPolicyVersionSourceIds = storage.RecentPolicyVersionSourceIds(segment);
			runtimeConfig.skillBenchmarkFolder = storage.SkillBenchmarksRoot();
			runtimeConfig.staticOpponentsRegistryPath = storage.StaticOpponentsPath();
			runtimeConfig.skillReferencesRegistryPath = storage.SkillReferencesPath();
			stage->learnerConfig.metricsProjectName = MetricsProjectName(settings);
			stage->learnerConfig.metricsGroupName = segment.wandbGroup;
			stage->learnerConfig.metricsRunName = MakeWandbRunName(segment.wandbGroup, segment);
			runtimeConfig.onCheckpointSaved = [&storage, stage, segmentId = segment.segmentId, folderName = segment.folderName](uint64_t timesteps, const fs::path& checkpointFolder) {
				try {
					RefreshSegmentCheckpointMetadata(storage, segmentId, folderName, timesteps, checkpointFolder);
					RefreshRLBotExportAfterCheckpoint(stage, segmentId, timesteps, checkpointFolder, folderName);
				} catch (const std::exception& e) {
					RG_LOG("Warning: failed to refresh segment metadata after checkpoint save: " << e.what());
				}
			};
			stage->ApplyParameterOverrides();

			// Capture before training can prune the source or replace autosaves.
			if (segment.skillStartRatings.empty()) {
				segment.skillStartRatings = storage.ResolveSegmentSkillStartRatings(segment, stage->learnerConfig.skillTracker.initialMu);
				if (!segment.skillStartRatings.empty())
					storage.SaveSegment(segment);
			}
		}
	}

	std::vector<RocketSim::EngineId> ResolveTrainingSimulation(ForgeSettings& settings)
	{
		std::vector<RocketSim::EngineId> engines;
		if (settings.agentName.empty())
			return engines;

		BuildStorage storage(ResolveAgentModelsFolder(settings.agentName), BuildNameOrDefault(settings));
		const auto checkpoints = ResolveQueueCheckpoints(settings, storage);

		const std::unique_ptr<Agent> agent = AgentRegistry::Create(settings.agentName);
		const RocketForge::AgentSetupSnapshot defaults = RocketForge::CaptureAgentSetupSnapshot(*agent);
		RocketForge::AgentSetupSnapshot inherited = defaults;
		bool trainsAgainstStaticOpponents = false;
		const auto addEngine = [&engines](RocketSim::EngineId engine) {
			if (std::find(engines.begin(), engines.end(), engine) == engines.end())
				engines.push_back(engine);
		};

		for (size_t i = 0; i < settings.stages.size(); ++i) {
			const StageSettings& entry = settings.stages[i];
			const std::string& source = checkpoints[i].segmentId;

			// A saved setup choice is valid only for a checkpoint this row can load:
			// one on disk, or the one that the row before it will train with the same saved setup.
			const bool loadsCheckpoint = !source.empty() || entry.preserveRestoredAgentSetup;
			RocketForge::AgentSetupSnapshot setup = loadsCheckpoint ? entry.agentSetupOverride.value_or(defaults) : defaults;

			// A new descendant inherits its parent's lineage even before the parent exists on disk.
			if (!IsChainStart(settings, i))
				RocketForge::CopyAgentLineage(setup, inherited);

			if (!source.empty()) {
				const std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(source);
				if (!segment)
					throw std::runtime_error("Cannot restore saved simulator: segment " + source + " was not found in build " + BuildNameOrDefault(settings));

				const fs::path path = storage.SegmentRoot(segment->folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME;
				const auto saved = RocketForge::LoadExistingTrainingSetupSnapshot(path);
				const auto restored = RocketForge::ResolveSavedAgentSetup(saved, defaults);
				RocketForge::CopyAgentLineage(setup, restored);
			}

			RocketForge::ResolveAgentSimulation(setup);
			inherited = setup;

			if (checkpoints[i].kind == ActionKind::Skip)
				continue;

			settings.stages[i].agentSetupOverride = setup;
			trainsAgainstStaticOpponents = trainsAgainstStaticOpponents ||
				StageTrainsAgainstStaticOpponents(settings.agentName, entry.stageName, entry.staticOpponentsEnabled);
			for (RocketSim::EngineId engine : RocketForge::RequiredEngines(setup))
				addEngine(engine);
		}

		if (trainsAgainstStaticOpponents)
			for (RocketSim::EngineId engine : ResolveStaticOpponentEngines(settings.agentName, BuildNameOrDefault(settings)))
				addEngine(engine);

		return engines;
	}

	namespace {
		bool PersistQueueSettings(const ForgeSettings& settings, const RunPersistence& persistence, std::string* error)
		{
			if (persistence.settingsPath.empty())
				return true;

			// A param-test file never stores its expanded stages, so progress reaches it only through the arms.
			ForgeSettings persisted = settings;
			RecordParamTestProgress(persisted);

			if (persistence.persistedGlobals.has_value())
				persisted.globals = *persistence.persistedGlobals;

			return RocketForge::JsonSaveToFile(persisted, persistence.settingsPath, error);
		}

		/** The index of the last expanded entry of the param-test arm that stages[stageIndex] belongs to. */
		size_t LastParamTestArmEntry(const ForgeSettings& settings, size_t stageIndex)
		{
			const size_t armIndex = settings.stages[stageIndex].paramTestOrigin->armIndex;

			size_t lastIndex = stageIndex;
			while (lastIndex + 1 < settings.stages.size()) {
				const std::optional<ParamTestOrigin>& nextOrigin = settings.stages[lastIndex + 1].paramTestOrigin;
				if (!nextOrigin.has_value() || nextOrigin->armIndex != armIndex)
					break;

				++lastIndex;
			}

			return lastIndex;
		}
	}

	void SaveRequestedSetup(StageSettings& entry)
	{
		if (!entry.createdSegmentId.empty() && entry.requestedSetup.has_value())
			return;

		RequestedStageSetup& setup = entry.requestedSetup.emplace();
		setup.targetTotalTimesteps = entry.targetTotalTimesteps;
		setup.branchName = entry.branchName;
		setup.versionIncrement = entry.versionIncrement;
		setup.versionOverride = entry.versionOverride;
		setup.bootstrap = entry.bootstrap;
	}

	bool RestoreRequestedSetup(StageSettings& entry)
	{
		if (!entry.requestedSetup.has_value())
			return false;

		const RequestedStageSetup& setup = *entry.requestedSetup;
		entry.targetTotalTimesteps = setup.targetTotalTimesteps;
		entry.branchName = setup.branchName;
		entry.versionIncrement = setup.versionIncrement;
		entry.versionOverride = setup.versionOverride;
		entry.bootstrap = setup.bootstrap;
		entry.requestedSetup.reset();
		return true;
	}

	void ResetQueueProgress(ForgeSettings& settings)
	{
		for (size_t i = 0; i < settings.stages.size(); ++i)
			ResetEntryProgress(settings, i);

		settings.finishedRunSegmentIds.clear();
	}

	void ResetEntryProgress(ForgeSettings& settings, size_t stageIndex) {
		StageSettings& entry = settings.stages[stageIndex];

		// A file recorded before entries saved their requestedSetup can only start over from scratch.
		if (!RestoreRequestedSetup(entry) && !entry.createdSegmentId.empty()) {
			if (IsChainStart(settings, stageIndex)) {
				entry.bootstrap.mode = BootstrapConfig::Mode::New;
				entry.bootstrap.branchMode = BootstrapConfig::BranchMode::ContinueExisting;
				entry.bootstrap.selectedExistingVersionId.clear();
			}

			entry.branchName = "main";
		}

		entry.createdSegmentId.clear();
	}

	std::vector<FinishedEntryChange> FindFinishedEntriesWithChangedOverrides(const ForgeSettings& settings, const BuildStorage& storage) {
		std::vector<FinishedEntryChange> finished;
		if (settings.paramTest.has_value())
			return finished;

		const std::vector<QueueCheckpoint> checkpoints = ResolveQueueCheckpoints(settings, storage);

		for (size_t i = 0; i < settings.stages.size(); ++i) {
			const StageSettings& entry = settings.stages[i];
			const QueueCheckpoint& checkpoint = checkpoints[i];

			const bool finishedOwnSegment = checkpoint.kind == ActionKind::Skip && !checkpoint.segmentId.empty() &&
				entry.createdSegmentId == checkpoint.segmentId && !AliasesPreviousEntry(settings, i);
			if (!finishedOwnSegment)
				continue;

			std::vector<RocketForge::TrainingSetupDiff> changes =
				OverrideChangesSinceTraining(storage, settings, entry, checkpoint.segmentId);
			if (!changes.empty())
				finished.push_back({i, checkpoint.segmentId, std::move(changes)});
		}

		return finished;
	}

	void RestartFinishedEntries(ForgeSettings& settings, const BuildStorage& storage, const std::vector<FinishedEntryChange>& finished) {
		const auto restart = [&](size_t stageIndex) {
			ResetEntryProgress(settings, stageIndex);

			StageSettings& entry = settings.stages[stageIndex];

			const std::vector<std::string> usedIds = storage.UsedSegmentIds();
			const auto isUsed = [&usedIds](const std::string& id) {
				return std::find(usedIds.begin(), usedIds.end(), id) != usedIds.end();
			};

			if (entry.versionOverride && isUsed(MakeSegmentRevisionId(*entry.versionOverride))) {
				entry.versionOverride.reset();
				entry.versionIncrement = VersionIncrement::Minor;
			}
		};

		for (const FinishedEntryChange& change : finished) {
			restart(change.stageIndex);

			// Entries that never ran keep their fields, which may be newer than any requestedSetup they carry.
			for (size_t i = change.stageIndex + 1; i < settings.stages.size() && !IsChainStart(settings, i); ++i) {
				if (!settings.stages[i].createdSegmentId.empty())
					restart(i);
			}

			StageSettings& entry = settings.stages[change.stageIndex];
			BootstrapConfig& bootstrap = entry.bootstrap;
			if (!IsChainStart(settings, change.stageIndex) || bootstrap.mode != BootstrapConfig::Mode::ContinueLatest)
				continue;

			// Without a new revision the entry trained the latest segment itself, so that is all it can go back to.
			const bool startedNewSegment =
				BranchModeStartsNewPath(bootstrap.branchMode) || entry.versionIncrement != VersionIncrement::None || entry.versionOverride;
			const std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(change.segmentId);
			const std::string start =
				startedNewSegment && segment ? segment->rowParentSegmentId.value_or(segment->parentSegmentId) : change.segmentId;

			bootstrap.mode = start.empty() ? BootstrapConfig::Mode::New : BootstrapConfig::Mode::ContinueExisting;
			bootstrap.selectedExistingVersionId = start;
		}
	}

	QueueProgressDescription DescribeQueueProgress(const ForgeSettings& settings)
	{
		QueueProgressDescription description;
		std::ostringstream text;
		bool anyWithoutRequestedSetup = false;

		for (size_t i = 0; i < settings.stages.size(); ++i) {
			const StageSettings& entry = settings.stages[i];
			if (entry.createdSegmentId.empty())
				continue;

			++description.recordedCount;
			anyWithoutRequestedSetup |= !entry.requestedSetup.has_value();
			text << (i + 1) << ". " << entry.stageName << "  " << entry.createdSegmentId << "\n";
		}

		if (description.recordedCount > 0)
			text << "Every entry goes back to the start, branch and target it had before the queue ran.\n";

		if (anyWithoutRequestedSetup)
			text << "Entries recorded by an older version go back to branch main instead, and each chain start to starting from scratch.\n";

		description.text = text.str();
		return description;
	}

	RunResult RunStageQueue(ForgeSettings& settings, const RunPersistence& persistence, const StageEvents& events)
	{
		// Cleared before the slow preparation below, so a stop requested during it ends the run before the first stage.
		StageQueueSignalState::Reset();

		RunResult result;
		try {
			for (RocketSim::EngineId engine : ResolveTrainingSimulation(settings))
				RocketSim::RequireEngine(engine);
		} catch (const RocketSim::EngineUnavailableError& error) {
			result.status = RunStatus::Error;
			result.errorMessage = error.what();
			result.unavailableEngine = error.engine;
			return result;
		} catch (const std::exception& error) {
			result.status = RunStatus::Error;
			result.errorMessage = error.what();
			return result;
		}

		const std::string buildName = BuildNameOrDefault(settings);
		BuildStorage buildStorage(ResolveAgentModelsFolder(settings.agentName), buildName);
		TrainingBuildLock writerLock(buildStorage.BuildRoot());
		std::optional<SettingsFileLock> settingsLock;
		if (!persistence.settingsPath.empty())
			settingsLock.emplace(persistence.settingsPath);

		if (settingsLock && persistence.loadedFile) {
			const ForgeSettingsLoadResult current = LoadForgeSettings(persistence.settingsPath);

			if (!current.ok || !IsSameSettingsFile(current.value, *persistence.loadedFile)) {
				result.status = RunStatus::Error;
				result.errorMessage = persistence.settingsPath.string() + " changed while the run was starting. Start it again.";
				return result;
			}
		}

		buildStorage.EnsureBuildExists();

		settings.finishedRunSegmentIds.clear();

		for (StageSettings& entry : settings.stages)
			SaveRequestedSetup(entry);

		PrepareFirstStageContinueLatest(settings, buildStorage);

		SegmentInspector inspector = [&](const std::string& agentName, const std::string& stageName, const std::string& id) {
			(void)stageName;
			return InspectSegmentFromDisk(agentName, buildName, id);
		};

		// Checked before the lineage prep below, which would forget the progress of the entries after the missing segment.
		try {
			for (const QueuePlanEntry& planned : PlanQueue(settings, buildStorage, inspector)) {
				if (planned.missingCheckpointsSegmentId.empty())
					continue;

				result.status = RunStatus::Error;
				result.errorMessage = DescribeMissingCheckpoints(planned);
				return result;
			}
		} catch (const SegmentVersionTakenError&) {
			// The entry that asks for the version reports it when its turn comes.
		}

		// Reconcile stale descendants before any stage can resolve its bootstrap source.
		if (PrepareQueueLineage(settings, inspector)) {
			std::string saveErr;
			if (!PersistQueueSettings(settings, persistence, &saveErr))
				std::cerr << "[Queue] Warning: failed to persist queue-lineage prep: " << saveErr << "\n";
		}

		// Listed before any entry trains, so what this run saves is never taken for a leftover.
		std::vector<UnusedPolicies> unusedPolicies;

		if (!settings.globals.render) {
			try {
				unusedPolicies = FindUnusedPolicies(settings, buildStorage, persistence.settingsPath);
			} catch (const std::exception& error) {
				// An entry that can't be set up reports it when its turn comes, and the files do no harm.
				std::cerr << "[Queue] Warning: could not look for files that later training left: " << error.what() << "\n";
			}
		}

		const auto handleUnusedPolicies = [&](size_t stageIndex, const std::string& segmentId) {
			for (const UnusedPolicies& unused : unusedPolicies) {
				if (unused.stageIndex != stageIndex)
					continue;

				const bool deleting = settings.globals.deleteUnusedPolicies;
				std::cout << "[Queue] " << (deleting ? "Deleting " : "Keeping ") << DescribeUnusedPolicies({unused})
						  << " that later training left and this run won't use, starting from " << unused.startSegmentId << "\n";

				if (deleting)
					DeleteUnusedPolicies(buildStorage, unused);
				else
					KeepUnusedPolicies(unused, segmentId);
			}
		};

		// A skip in a param test gives up on the whole arm and leaves the chain's targets as they are.
		// Returns the index of the arm's last entry, so the loop continues at the next arm's chain start.
		const auto abandonParamTestArm = [&](size_t stageIndex) {
			ParamTestArm& arm = settings.paramTest->arms[settings.stages[stageIndex].paramTestOrigin->armIndex];
			arm.skipped = true;

			std::string saveErr;
			if (!PersistQueueSettings(settings, persistence, &saveErr))
				std::cerr << "[Queue] Warning: failed to persist abandoned param-test arm: " << saveErr << "\n";

			const std::string message = "Arm '" + arm.name + "' abandoned.";
			std::cout << "[Queue] " << message << "\n";
			if (events.onStageSkipped)
				events.onStageSkipped((int)stageIndex, message);

			return LastParamTestArmEntry(settings, stageIndex);
		};

		for (size_t i = 0; i < settings.stages.size(); ++i) {
			StageSettings& entry = settings.stages[i];

			// Check for in-flight signals raised between stages.
			if (StageQueueSignalState::ConsumeStop()) {
				result.status = RunStatus::Stopped;
				return result;
			}
			// Skip raised between stages: still advance, but log it.
			if (StageQueueSignalState::ConsumeSkip()) {
				if (entry.paramTestOrigin.has_value()) {
					i = abandonParamTestArm(i);
					continue;
				}

				// A skipped entry that made no segment aliases the one it would have started from:
				// the previous entry's output, or the segment chosen for a chain start.
				// Without that alias, the following entry would start from scratch.
				const bool chainStart = IsChainStart(settings, i);
				std::string inheritedSegmentId;
				if (chainStart)
					inheritedSegmentId = SelectedBootstrapSegmentId(entry);
				else if (entry.createdSegmentId.empty())
					inheritedSegmentId = settings.stages[i - 1].createdSegmentId;

				if (!inheritedSegmentId.empty() && inheritedSegmentId != entry.createdSegmentId) {
					if (std::optional<TrainingSegmentMetadata> segment = buildStorage.LoadSegmentById(inheritedSegmentId))
						entry.branchName = NormalizeBranchName(segment->branchName);
					FlipBootstrapToContinueExisting(entry, inheritedSegmentId);
				}

				// Reaching the entry's old target would otherwise train that segment itself on the next launch.
				if (!entry.createdSegmentId.empty()) {
					const CheckpointInfo output = inspector(settings.agentName, entry.stageName, entry.createdSegmentId);
					if (output.hasCheckpoints && output.latestTimesteps > 0)
						entry.targetTotalTimesteps = std::min(entry.targetTotalTimesteps, output.latestTimesteps);

					std::string saveErr;
					if (!PersistQueueSettings(settings, persistence, &saveErr))
						std::cerr << "[Queue] Warning: failed to persist between-stage skip target: " << saveErr << "\n";
				}

				if (events.onStageSkipped)
					events.onStageSkipped((int)i, "Skip raised between stages.");
				continue;
			}

			StageAction action = DecideAction(settings, i, inspector);

			if (action.kind == ActionKind::Skip) {
				// A param test compares each arm's finished model,
				// so an arm edited after it finished would otherwise be compared under its new settings.
				const bool checkFinishedArm = entry.paramTestOrigin.has_value() && settings.paramTest.has_value() &&
					entry.paramTestOrigin->armIndex < settings.paramTest->arms.size() && !action.skipSegmentId.empty() &&
					!entry.allowSegmentSetupMismatch;

				if (checkFinishedArm) {
					const std::vector<RocketForge::TrainingSetupDiff> changes =
						FinishedSegmentSetupChanges(buildStorage, settings, entry, action.skipSegmentId);

					if (!changes.empty()) {
						std::ostringstream message;
						message << "Param test arm \"" << settings.paramTest->arms[entry.paramTestOrigin->armIndex].name << "\" finished "
								<< action.skipSegmentId << " with a different setup than it has now (" << FormatSetupChanges(changes)
								<< "). Reset the arm to train it again.";

						result.status = RunStatus::Error;
						result.errorMessage = message.str();
						return result;
					}
				}

				std::cout << "[Queue] Stage " << (i+1) << " (" << entry.stageName << ") skipped: " << action.skipReason << "\n";

				const bool finishedOwnSegment =
					!settings.paramTest.has_value() && entry.createdSegmentId == action.skipSegmentId && !AliasesPreviousEntry(settings, i);

				if (finishedOwnSegment) {
					const std::vector<RocketForge::TrainingSetupDiff> changes =
						OverrideChangesSinceTraining(buildStorage, settings, entry, action.skipSegmentId);

					if (!changes.empty())
						std::cerr << "[Queue] Warning: the overrides of stage " << (i + 1) << " changed after it finished "
								  << action.skipSegmentId << " (" << FormatSetupChanges(changes)
								  << "). Reset the queue's progress to train it again.\n";
				}

				// A stage finished by an autosave alone keeps that model among its durable checkpoints,
				// where benchmarks and exports look for it.
				if (std::optional<TrainingSegmentMetadata> finished = buildStorage.LoadSegmentById(action.skipSegmentId))
					buildStorage.PromoteNewestAutosave(finished.value());

				if (!action.skipSegmentId.empty() && entry.createdSegmentId != action.skipSegmentId) {
					if (std::optional<TrainingSegmentMetadata> segment = buildStorage.LoadSegmentById(action.skipSegmentId))
						entry.branchName = NormalizeBranchName(segment->branchName);
					FlipBootstrapToContinueExisting(entry, action.skipSegmentId);

					std::string saveErr;
					if (!PersistQueueSettings(settings, persistence, &saveErr))
						std::cerr << "[Queue] Warning: failed to persist skipped segment target: " << saveErr << "\n";
				}

				if (events.onStageSkipped)
					events.onStageSkipped((int)i, action.skipReason);

				continue;
			}

			auto stage = CreateTrainingStage(settings.agentName, entry.stageName, settings.globals, entry);

			if (!stage) {
				result.status = RunStatus::Error;
				result.errorMessage = "Failed to create training stage: " + entry.stageName;
				return result;
			}

			if (const std::string fittedGames = stage->DescribeFittedGames(); !fittedGames.empty())
				RG_LOG(fittedGames);

			if (events.onStageCreated)
				events.onStageCreated((int)i, stage.get());

			double stageTrainingElapsedSeconds = 0.0;
			auto runTraining = [&](const std::function<void()>& launch) {
				const auto startTime = std::chrono::steady_clock::now();
				try {
					launch();
				} catch (...) {
					stageTrainingElapsedSeconds +=
						std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
					throw;
				}
				stageTrainingElapsedSeconds +=
					std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
			};

			auto refreshTrainedSegment = [&](bool stageFinished) {
				if (entry.createdSegmentId.empty())
					return;

				std::optional<TrainingSegmentMetadata> segment = buildStorage.LoadSegmentById(entry.createdSegmentId);
				if (!segment.has_value())
					return;

				// A failed stage never wrote its final durable save, so its progress since the last one lives only in autosaves
				if (!stageFinished) {
					try {
						if (const std::optional<fs::path> promoted = buildStorage.PromoteNewestAutosave(segment.value()))
							RG_LOG("Promoted autosave " << promoted->filename() << " of failed " << segment->segmentId);
					} catch (const std::exception& e) {
						RG_LOG("Warning: failed to promote the newest autosave of " << segment->segmentId << ": " << e.what());
					}
				}

				buildStorage.RefreshSegmentCheckpoints(segment.value(), true);
				if (stageTrainingElapsedSeconds > 0.0)
					segment->totalTrainingSeconds += stageTrainingElapsedSeconds;
				buildStorage.SaveSegment(segment.value());
				SaveBuildAfterSegment(buildStorage, segment.value());
				if (stageFinished)
					CleanupSegmentTempCheckpoints(buildStorage, segment.value());
				stageTrainingElapsedSeconds = 0.0;
			};

			try {
				if (action.kind == ActionKind::Continue) {
					std::optional<TrainingSegmentMetadata> segment = buildStorage.LoadSegmentById(action.continueSegmentId);
					if (!segment.has_value())
						RG_ERR_CLOSE("Segment \"" << action.continueSegmentId << "\" was not found in Build " << buildName);

					if (entry.bootstrap.branchMode == BootstrapConfig::BranchMode::ContinueExisting)
						entry.branchName = NormalizeBranchName(segment->branchName);

					if (entry.createdSegmentId != segment->segmentId) {
						FlipBootstrapToContinueExisting(entry, segment->segmentId);

						std::string saveErr;
						if (!PersistQueueSettings(settings, persistence, &saveErr))
							std::cerr << "[Queue] Warning: failed to persist continued segment target: " << saveErr << "\n";
					}

					if (UpdateWandbNames(settings, segment.value())) {
						segment->updatedAt = BuildStorage::MakeTimestamp();
						buildStorage.SaveSegment(segment.value());
					}

					const auto savedSetup = RocketForge::LoadExistingTrainingSetupSnapshot(
						buildStorage.SegmentRoot(segment->folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME
					);

					if (savedSetup && !entry.setupChangesConfirmed) {
						for (const std::string& head : RocketForge::RestorePpoHeadDefaults(*stage, *savedSetup)) {
							RG_LOG(
								segment->segmentId << " was trained without " << head << ", which stays off although the stage has it on."
							);
							RG_LOG("To train with it, set the Training / " << head << " override to true.");
						}
					}

					// Read now, because allowing a setup mismatch overwrites the segment's recorded tick skip below.
					RocketForge::LearnerConfig& learnerConfig = stage->learnerConfig;
					learnerConfig.runtime.tickSkipHistory = TickSkipHistory(buildStorage, segment.value(), learnerConfig.tickSkip);

					stage->ApplySegmentId(segment->segmentId, entry.versionNotes);

					const RocketForge::TrainingSetupSnapshot snapshot =
						MakeSegmentTrainingSetupSnapshot(buildStorage, settings, stage.get(), segment->segmentId, segment->stageName);
					const std::string setupHash = BuildStorage::MakeSetupHash(snapshot);
					const bool setupHashMatches = buildStorage.SegmentSetupHashMatches(segment.value(), snapshot, setupHash);
					const bool rendering = settings.globals.render;

					// A param test compares each arm's model, which must not be trained partly under one setup and partly under another.
					if (!setupHashMatches && !entry.allowSegmentSetupMismatch && !rendering && entry.paramTestOrigin &&
						settings.paramTest) {
						std::ostringstream message;
						message << "Param test arm \"" << settings.paramTest->arms.at(entry.paramTestOrigin->armIndex).name
								<< "\" has trained part of " << segment->segmentId << " with a different setup than it has now";
						if (savedSetup)
							message << " (" << FormatSetupChanges(RocketForge::DiffTrainingSetupSnapshots(*savedSetup, snapshot)) << ")";
						message << ". Reset the arm to train it again, or change its setup back.";

						result.status = RunStatus::Error;
						result.errorMessage = message.str();
						return result;
					}

					if (!setupHashMatches && !entry.allowSegmentSetupMismatch && !rendering) {
						const fs::path sourceCheckpoint = LatestCheckpointPath(buildStorage, segment.value());

						if (sourceCheckpoint.empty())
							RG_ERR_CLOSE("Segment \"" << segment->segmentId << "\" setup changed, but it has no checkpoint to branch from.");

						TrainingSegmentMetadata nextSegment = CreateSegmentMetadata(
							buildStorage,
							settings,
							stage.get(),
							entry,
							{},
							segment->segmentId,
							sourceCheckpoint);
						nextSegment.rowParentSegmentId = segment->rowParentSegmentId.value_or(segment->parentSegmentId);

						ConfigureStageForSegment(buildStorage, settings, stage.get(), nextSegment, sourceCheckpoint.parent_path());
						buildStorage.SaveSegment(nextSegment);
						SaveSegmentTrainingSetupSnapshot(
							buildStorage,
							nextSegment,
							MakeSegmentTrainingSetupSnapshot(
								buildStorage,
								settings,
								stage.get(),
								nextSegment.segmentId,
								nextSegment.stageName
							)
						);
						learnerConfig.runtime.onCheckpointLoaded = [&handleUnusedPolicies, i, segmentId = nextSegment.segmentId] {
							handleUnusedPolicies(i, segmentId);
						};

						entry.createdSegmentId = nextSegment.segmentId;
						FlipBootstrapToContinueExisting(entry, nextSegment.segmentId);

						std::string saveErr;
						if (!PersistQueueSettings(settings, persistence, &saveErr))
							std::cerr << "[Queue] Warning: failed to persist createdSegmentId: " << saveErr << "\n";

						if (events.onStageStarted)
							events.onStageStarted((int)i, entry.stageName, nextSegment.segmentId);

						runTraining([&]() { LaunchNewStageTraining(stage.get(), !entry.keepRunId); });
					} else {
						const bool replaceSetup = !setupHashMatches && entry.allowSegmentSetupMismatch && !rendering;
						TrainingSegmentMetadata updated = segment.value();

						ConfigureStageForSegment(buildStorage, settings, stage.get(), updated, fs::path());

						if (replaceSetup) {
							learnerConfig.runtime.trainingStageName = entry.stageName;
							updated.stageName = entry.stageName;
							updated.branchName = NormalizeBranchName(entry.branchName);
							learnerConfig.metricsRunName = MakeWandbRunName(updated.wandbGroup, updated);
						}

						// The new setup replaces the saved one only once the model has loaded with it:
						// a setup that doesn't fit would otherwise lose the only record of the one that does.
						learnerConfig.runtime.onCheckpointLoaded = [&, i, replaceSetup, rendering] {
							if (replaceSetup) {
								const RocketForge::TrainingSetupSnapshot replacement =
									RocketForge::MakeTrainingSetupSnapshot(stage.get(), updated.segmentId);
								UpdateSegmentSetupMetadata(buildStorage, settings, entry, updated, replacement, setupHash);
								entry.allowSegmentSetupMismatch = false;
								entry.setupChangesConfirmed = false;

								std::string saveErr;
								if (!PersistQueueSettings(settings, persistence, &saveErr))
									std::cerr << "[Queue] Warning: failed to clear segment setup mismatch override: " << saveErr << "\n";
							} else if (savedSetup && savedSetup->stageSetup.empty() && !rendering) {
								// Saved before the stage's setup was recorded: from now on, a change to it is noticed.
								RocketForge::TrainingSetupSnapshot completed = *savedSetup;
								completed.stageSetup = snapshot.stageSetup;
								SaveSegmentTrainingSetupSnapshot(buildStorage, updated, completed);
							}

							handleUnusedPolicies(i, updated.segmentId);
						};

						if (events.onStageStarted)
							events.onStageStarted((int)i, entry.stageName, segment->segmentId);

						runTraining([&]() { LaunchContinueTraining(stage.get()); });
					}

				}
				// New stage
				else {
					fs::path sourceCheckpoint = {};
					std::string parentSegmentId = {};
					std::optional<TrainingSegmentMetadata> parentSegment = std::nullopt;
					if (!action.startNewSourceSegmentId.empty()) {
						parentSegment = buildStorage.LoadSegmentById(action.startNewSourceSegmentId);
						if (parentSegment.has_value()) {
							parentSegmentId = parentSegment->segmentId;
							sourceCheckpoint = LatestCheckpointPath(buildStorage, parentSegment.value());
							if (sourceCheckpoint.empty())
								RG_ERR_CLOSE("Source segment \"" << parentSegment->segmentId << "\" has no saved checkpoint.");

							RocketForge::LearnerConfig& learnerConfig = stage->learnerConfig;
							learnerConfig.runtime.tickSkipHistory =
								TickSkipHistory(buildStorage, parentSegment.value(), learnerConfig.tickSkip);
						}
					}

					if (parentSegment.has_value() && entry.bootstrap.branchMode == BootstrapConfig::BranchMode::ContinueExisting)
						entry.branchName = NormalizeBranchName(parentSegment->branchName);
					else
						entry.branchName = NormalizeBranchName(entry.branchName);

					TrainingSegmentMetadata segment = CreateSegmentMetadata(
						buildStorage,
						settings,
						stage.get(),
						entry,
						action.startNewReuseSegmentId,
						parentSegmentId,
						sourceCheckpoint);

					// Retraining a segment in place rewrites its metadata, but it still belongs to the same row.
					if (!action.startNewReuseSegmentId.empty()) {
						const std::optional<TrainingSegmentMetadata> replaced = buildStorage.LoadSegmentById(action.startNewReuseSegmentId);
						if (replaced && replaced->parentSegmentId == parentSegmentId)
							segment.rowParentSegmentId = replaced->rowParentSegmentId;
					}

					ConfigureStageForSegment(buildStorage, settings, stage.get(), segment, sourceCheckpoint.parent_path());
					buildStorage.SaveSegment(segment);
					SaveSegmentTrainingSetupSnapshot(
						buildStorage,
						segment,
						MakeSegmentTrainingSetupSnapshot(buildStorage, settings, stage.get(), segment.segmentId, segment.stageName)
					);
					stage->learnerConfig.runtime.onCheckpointLoaded = [&handleUnusedPolicies, i, segmentId = segment.segmentId] {
						handleUnusedPolicies(i, segmentId);
					};

					entry.createdSegmentId = segment.segmentId;
					FlipBootstrapToContinueExisting(entry, segment.segmentId);

					std::string saveErr;
					if (!PersistQueueSettings(settings, persistence, &saveErr))
						std::cerr << "[Queue] Warning: failed to persist createdSegmentId: " << saveErr << "\n";
					if (events.onStageStarted)
						events.onStageStarted((int)i, entry.stageName, segment.segmentId);

					runTraining([&]() { LaunchNewStageTraining(stage.get(), !entry.keepRunId); });
				}
			} catch (const std::exception& e) {
				refreshTrainedSegment(false);
				result.status = RunStatus::Error;
				if (const auto* unavailable = dynamic_cast<const RocketSim::EngineUnavailableError*>(&e)) {
					result.unavailableEngine = unavailable->engine;
					result.errorMessage = e.what();
				} else {
					result.errorMessage = std::string("Stage ") + entry.stageName + " failed: " + e.what();
				}
				return result;
			}

			if (!entry.createdSegmentId.empty()) {
				refreshTrainedSegment(true);
			}

			// After learner exits, inspect signals.
			const bool stopFired = StageQueueSignalState::ConsumeStop();
			if (stopFired) {
				result.status = RunStatus::Stopped;
				return result;
			}

			const bool skipFired = StageQueueSignalState::ConsumeSkip();
			if (skipFired && entry.paramTestOrigin.has_value()) {
				const CheckpointInfo info = inspector(settings.agentName, entry.stageName, entry.createdSegmentId);
				const bool armFinished = LastParamTestArmEntry(settings, i) == i && info.latestTimesteps >= entry.EffectiveTarget();

				// A skip that lands after the arm's final stage reached its target leaves nothing to abandon.
				if (!armFinished) {
					i = abandonParamTestArm(i);
					continue;
				}
			} else if (skipFired) {
				CheckpointInfo info = inspector(settings.agentName, entry.stageName, entry.createdSegmentId);
				if (info.hasCheckpoints && info.latestTimesteps > 0)
					entry.targetTotalTimesteps = info.latestTimesteps;

				std::string saveErr;
				if (!PersistQueueSettings(settings, persistence, &saveErr))
					std::cerr << "[Queue] Warning: failed to persist skip-rewritten target: " << saveErr << "\n";

				if (events.onStageSkipped)
					events.onStageSkipped((int)i, "Skipped by user; target rewritten to current progress.");

				continue;
			}

			if (events.onStageCompleted)
				events.onStageCompleted((int)i);
		}

		// A finished queue starts over on its next launch; a param test's recorded segments are its result and stay.
		if (!settings.paramTest.has_value() && !settings.stages.empty()) {
			std::vector<std::string> trainedSegmentIds;

			for (const StageSettings& entry : settings.stages) {
				if (!entry.createdSegmentId.empty())
					trainedSegmentIds.push_back(entry.createdSegmentId);
			}

			ResetQueueProgress(settings);
			settings.finishedRunSegmentIds = std::move(trainedSegmentIds);

			std::string saveErr;
			if (!PersistQueueSettings(settings, persistence, &saveErr))
				std::cerr << "[Queue] Warning: failed to reset state after completion: " << saveErr << "\n";
		}

		if (settings.paramTest.has_value() && !persistence.paramTestBenchmarkSetupPath.empty()) {
			result.benchmarkSetupError = WriteParamTestBenchmarkSetupOrWarn(settings, persistence.paramTestBenchmarkSetupPath);
			result.benchmarkSetupWritten = result.benchmarkSetupError.empty();
		}

		result.status = RunStatus::Completed;
		return result;
	}
}
