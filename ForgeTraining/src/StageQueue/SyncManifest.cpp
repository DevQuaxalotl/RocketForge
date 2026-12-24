#include "SyncManifest.h"
#include "AgentModelPaths.h"
#include "ParamTesting/ParamTestExpansion.h"
#include "Storage/BuildStorage.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketForgeInference/Core/SaveFormat.h>
#include <RocketForgeLearner/Ratings/SkillBenchmarkRegistry.h>

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

using nlohmann::json;

namespace RocketForgeTraining {

	namespace {
		const char* const BOTS_ROOT_PREFIX = "Bots/";

		// Filter rules are relative to the Bots/ directory the consumers copy from.
		std::string BotsRelativeRule(const std::string& path)
		{
			const std::string prefix = BOTS_ROOT_PREFIX;
			if (path.rfind(prefix, 0) == 0)
				return "/" + path.substr(prefix.size());
			return "/" + path;
		}

		bool Contains(const std::vector<std::string>& ids, const std::string& id) {
			return std::find(ids.begin(), ids.end(), id) != ids.end();
		}

		// Every queue id plus its parent chain, so lineage-filtered pools sync too.
		std::vector<std::string> LineageSegmentIds(const BuildStorage& storage, const std::vector<std::string>& queueIds)
		{
			std::vector<std::string> ids = {};
			std::set<std::string> seen = {};

			for (const std::string& queueId : queueIds) {
				std::string current = queueId;
				while (!current.empty() && seen.insert(current).second) {
					ids.push_back(current);
					std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(current);
					current = segment.has_value() ? segment->parentSegmentId : std::string();
				}
			}

			return ids;
		}

		// Lists the save-format marker of the Models folder that relativeGlob is in, because loading a model from there checks it.
		void AddSaveFormatMarker(SyncManifest& manifest, const std::string& relativeGlob) {
			const std::string modelsFolder = "/Models/";
			const size_t models = relativeGlob.find(modelsFolder);
			if (models == std::string::npos)
				return;

			const std::string marker = relativeGlob.substr(0, models) + modelsFolder + RocketForge::SAVE_FORMAT_FILE_NAME;
			if (!Contains(manifest.metadataPaths, marker))
				manifest.metadataPaths.push_back(marker);
		}

		// A transfer stage reads its teacher checkpoint, which usually belongs to a build outside the queue.
		void AddTransferTeacher(SyncManifest& manifest, const std::string& savedCheckpoint) {
			const std::filesystem::path teacher = ResolveSavedRepoPath(savedCheckpoint);
			const std::string relative = MakeRepoRelativePath(teacher);
			if (relative.rfind(BOTS_ROOT_PREFIX, 0) != 0)
				throw std::runtime_error("Transfer teacher checkpoint is outside Bots/, so it can't be synced: " + savedCheckpoint);

			manifest.folderGlobs.push_back(RcloneGlobLiteral(relative) + "/**");

			// <segment>/checkpoints/<timesteps> also needs the segment's setup files.
			const std::filesystem::path relativePath(relative);

			if (relativePath.parent_path().filename() == "checkpoints") {
				const std::string segment = RcloneGlobLiteral(relativePath.parent_path().parent_path().generic_string());
				manifest.metadataPaths.push_back(segment + "/" + BuildStorage::SEGMENT_FILE_NAME);
				manifest.metadataPaths.push_back(segment + "/" + RocketForge::TrainingSetupSnapshot::FILE_NAME);
			}

			AddSaveFormatMarker(manifest, RcloneGlobLiteral(relative));
		}
	}

	std::string RcloneGlobLiteral(const std::string& text)
	{
		std::string escaped = {};
		for (char c : text) {
			if (c == '*' || c == '?' || c == '[' || c == ']' || c == '{' || c == '}' || c == '\\')
				escaped.push_back('\\');
			escaped.push_back(c);
		}
		return escaped;
	}

	SyncManifest BuildSyncManifest(
		const ForgeSettings& settings,
		const BuildStorage& storage,
		const SegmentInspector& inspect,
		const SyncManifestContext& context)
	{
		SyncManifest manifest;

		const std::string modelsRel = RcloneGlobLiteral(context.modelsRel);
		const std::string buildRel = modelsRel + "/" + RcloneGlobLiteral(storage.BuildRoot().filename().string());
		const std::string segmentsRel = buildRel + "/" + BuildStorage::SEGMENTS_FOLDER_NAME;
		const std::string recentRel = buildRel + "/" + BuildStorage::RECENT_POLICY_VERSIONS_FOLDER_NAME;
		const std::string benchmarksRel = buildRel + "/" + BuildStorage::SKILL_BENCHMARKS_FOLDER_NAME;

		if (!context.settingsRel.empty())
			manifest.metadataPaths.push_back(RcloneGlobLiteral(context.settingsRel));

		// Without its marker, a remote copy of a converted Models folder reads as the old save format and training refuses it.
		const std::vector<std::string> buildMetadata = {
			modelsRel + "/" + BuildStorage::BUILD_REGISTRY_FILE_NAME,
			modelsRel + "/" + RocketForge::SAVE_FORMAT_FILE_NAME,
			buildRel + "/" + BuildStorage::BUILD_FILE_NAME,
			buildRel + "/" + BuildStorage::STATIC_OPPONENTS_FILE_NAME,
			buildRel + "/" + BuildStorage::SKILL_REFERENCES_FILE_NAME,
			buildRel + "/" + BuildStorage::RLBOT_EXPORTS_FILE_NAME,
			recentRel + "/" + BuildStorage::RECENT_POLICY_VERSIONS_FILE_NAME,
			benchmarksRel + "/" + RocketForge::SkillBenchmarkRegistry::REGISTRY_FILE_NAME,
			segmentsRel + "/*/" + BuildStorage::SEGMENT_FILE_NAME,
			segmentsRel + "/*/" + RocketForge::TrainingSetupSnapshot::FILE_NAME,
		};
		manifest.metadataPaths.insert(manifest.metadataPaths.end(), buildMetadata.begin(), buildMetadata.end());

		const std::vector<std::string> queueIds = ResolveQueueSegmentIds(settings, storage, inspect);
		for (const std::string& id : queueIds) {
			const std::string segmentGlob = segmentsRel + "/" + RcloneGlobLiteral(id) + "_*";
			manifest.folderGlobs.push_back(segmentGlob + "/**");
			manifest.tempCheckpointGlobs.push_back(
				segmentGlob + "/" + BuildStorage::TEMP_CHECKPOINTS_FOLDER_NAME + "/**");

			const std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(id);
			if (!segment)
				continue;

			const std::optional<ResolvedCheckpoint> latest = storage.LatestSegmentCheckpoint(segment->folderName);

			if (latest && latest->isAutosave) {
				manifest.unsavedAutosaveGlobs.push_back(
					segmentsRel + "/" + RcloneGlobLiteral(segment->folderName) + "/" + BuildStorage::TEMP_CHECKPOINTS_FOLDER_NAME + "/" +
					latest->folder.filename().string() + "/**"
				);
			}
		}

		for (const std::string& id : LineageSegmentIds(storage, queueIds)) {
			manifest.folderGlobs.push_back(recentRel + "/" + RcloneGlobLiteral(id) + "_*/**");
			manifest.folderGlobs.push_back(benchmarksRel + "/" + RcloneGlobLiteral(id) + "_*/**");
		}

		for (const StageSettings& stage : settings.stages) {
			if (stage.transfer)
				AddTransferTeacher(manifest, stage.transfer->teacherCheckpoint);
		}

		for (const std::string& glob : context.staticOpponentGlobs) {
			manifest.folderGlobs.push_back(glob + "/**");
			AddSaveFormatMarker(manifest, glob);
		}

		return manifest;
	}

	std::string FormatRcloneFilter(const SyncManifest& manifest, SyncManifestScope scope)
	{
		std::string filter = {};

		if (scope == SyncManifestScope::TempCheckpoints || scope == SyncManifestScope::UnsavedAutosaves) {
			const std::vector<std::string>& globs =
				scope == SyncManifestScope::TempCheckpoints ? manifest.tempCheckpointGlobs : manifest.unsavedAutosaveGlobs;

			for (const std::string& glob : globs)
				filter += "+ " + BotsRelativeRule(glob) + "\n";
			filter += "- **\n";
			return filter;
		}

		// Unanchored, so temp checkpoints are dropped at any depth before any include can claim them.
		filter += "- temp_checkpoints/**\n";
		filter += "- Temp Checkpoints/**\n";

		for (const std::string& path : manifest.metadataPaths)
			filter += "+ " + BotsRelativeRule(path) + "\n";

		if (scope == SyncManifestScope::Full) {
			for (const std::string& glob : manifest.folderGlobs)
				filter += "+ " + BotsRelativeRule(glob) + "\n";
		}

		filter += "- **\n";

		return filter;
	}

	namespace {
		// The entry as the user set it, without what the runner recorded in it.
		json SettingsOf(StageSettings entry) {
			RestoreRequestedSetup(entry);
			entry.createdSegmentId.clear();
			json saved;
			RocketForge::JsonSave(entry, saved);

			return saved;
		}

		// For each entry of from, the entry of to that it became, if that is clear.
		// Identical entries are paired in order, then the edited ones by stage where both sides have as many of them left.
		std::vector<std::optional<size_t>> MatchEntries(const std::vector<StageSettings>& from, const std::vector<StageSettings>& to) {
			std::vector<std::optional<size_t>> matches(from.size());
			std::vector<bool> taken(to.size(), false);
			std::vector<json> toSettings;

			for (const StageSettings& entry : to)
				toSettings.push_back(SettingsOf(entry));

			for (size_t i = 0; i < from.size(); ++i) {
				const json settings = SettingsOf(from[i]);

				for (size_t j = 0; j < to.size() && !matches[i]; ++j) {
					if (taken[j] || toSettings[j] != settings)
						continue;

					matches[i] = j;
					taken[j] = true;
				}
			}

			std::map<std::string, std::vector<size_t>> unmatchedFrom, unmatchedTo;

			for (size_t i = 0; i < from.size(); ++i) {
				if (!matches[i])
					unmatchedFrom[from[i].stageName].push_back(i);
			}

			for (size_t j = 0; j < to.size(); ++j) {
				if (!taken[j])
					unmatchedTo[to[j].stageName].push_back(j);
			}

			for (const auto& [stageName, fromIndices] : unmatchedFrom) {
				const std::vector<size_t>& toIndices = unmatchedTo[stageName];
				if (toIndices.size() != fromIndices.size())
					continue;

				for (size_t k = 0; k < fromIndices.size(); ++k)
					matches[fromIndices[k]] = toIndices[k];
			}

			return matches;
		}

		std::set<std::string> RecordedIds(const ForgeSettings& settings) {
			std::set<std::string> ids(settings.finishedRunSegmentIds.begin(), settings.finishedRunSegmentIds.end());

			for (const StageSettings& entry : settings.stages)
				ids.insert(entry.createdSegmentId);

			if (settings.paramTest) {
				for (const ParamTestArm& arm : settings.paramTest->arms)
					ids.insert(arm.segmentIds.begin(), arm.segmentIds.end());
			}

			ids.erase("");

			return ids;
		}

		// Segment ids are only unique within a build, and a queue's progress means nothing to a param test.
		bool RecordTheSameWork(const ForgeSettings& a, const ForgeSettings& b) {
			return BuildNameOrDefault(a) == BuildNameOrDefault(b) && a.paramTest.has_value() == b.paramTest.has_value();
		}

		bool HasSameProgress(const StageSettings& a, const StageSettings& b) {
			return a.createdSegmentId == b.createdSegmentId && a.targetTotalTimesteps == b.targetTotalTimesteps;
		}

		// Points entry at the segment remoteEntry recorded. Returns the number of changes.
		int AdoptEntryProgress(StageSettings& entry, const StageSettings& remoteEntry) {
			int updated = 0;
			SaveRequestedSetup(entry);

			if (entry.createdSegmentId != remoteEntry.createdSegmentId) {
				// The whole continue-target must move with the id: a leftover version bump would make the queue plan a new segment.
				FlipBootstrapToContinueExisting(entry, remoteEntry.createdSegmentId);
				entry.branchName = remoteEntry.branchName;
				++updated;
			}

			// Skipping a stage lowers its target to where it stopped.
			// Without that, the next run would train it on and drop the later stages.
			const bool targetIsRecorded = remoteEntry.requestedSetup &&
				remoteEntry.requestedSetup->targetTotalTimesteps != remoteEntry.targetTotalTimesteps &&
				remoteEntry.requestedSetup->targetTotalTimesteps == entry.targetTotalTimesteps;

			if (targetIsRecorded) {
				entry.targetTotalTimesteps = remoteEntry.targetTotalTimesteps;
				++updated;
			}

			return updated;
		}

		int AdoptFinishedRun(ForgeSettings& local, const ForgeSettings& remote, const ForgeSettings* lastSynced) {
			if (lastSynced && lastSynced->finishedRunSegmentIds == remote.finishedRunSegmentIds)
				return 0;

			int updated = 0;

			for (size_t i = 0; i < local.stages.size(); ++i) {
				const std::string& recordedId = local.stages[i].createdSegmentId;
				if (recordedId.empty() || !Contains(remote.finishedRunSegmentIds, recordedId))
					continue;

				ResetEntryProgress(local, i);
				++updated;
			}

			const std::vector<std::string> listedBefore = local.finishedRunSegmentIds;

			// A list the last sync left here belongs to an older run than the remote's. One from a run here is still needed.
			if (lastSynced && listedBefore == lastSynced->finishedRunSegmentIds)
				local.finishedRunSegmentIds.clear();

			for (const std::string& id : remote.finishedRunSegmentIds) {
				if (!Contains(local.finishedRunSegmentIds, id))
					local.finishedRunSegmentIds.push_back(id);
			}

			if (local.finishedRunSegmentIds != listedBefore)
				++updated;

			return updated;
		}

		int AdoptQueueProgress(ForgeSettings& local, const ForgeSettings& remote, const ForgeSettings* lastSynced) {
			const std::vector<std::optional<size_t>> localMatches = MatchEntries(remote.stages, local.stages);
			std::vector<std::optional<size_t>> syncedMatches(remote.stages.size());
			if (lastSynced)
				syncedMatches = MatchEntries(remote.stages, lastSynced->stages);

			int updated = 0;

			for (size_t i = 0; i < remote.stages.size(); ++i) {
				const StageSettings& remoteEntry = remote.stages[i];
				if (remoteEntry.createdSegmentId.empty() || !localMatches[i])
					continue;

				StageSettings& entry = local.stages[*localMatches[i]];

				if (syncedMatches[i]) {
					const StageSettings& synced = lastSynced->stages[*syncedMatches[i]];
					if (HasSameProgress(remoteEntry, synced))
						continue;

					const bool recordedHereToo = !entry.createdSegmentId.empty() && entry.createdSegmentId != synced.createdSegmentId &&
						entry.createdSegmentId != remoteEntry.createdSegmentId;
					if (recordedHereToo)
						continue;
				}

				updated += AdoptEntryProgress(entry, remoteEntry);
			}

			return updated;
		}

		int AdoptParamTestProgress(ParamTestSettings& local, ParamTestSettings remote, const ParamTestSettings* lastSynced) {
			for (ParamTestArm& arm : remote.arms) {
				if (!lastSynced)
					break;

				const auto synced = std::find_if(lastSynced->arms.begin(), lastSynced->arms.end(), [&arm](const ParamTestArm& candidate) {
					return candidate.name == arm.name;
				});
				if (synced == lastSynced->arms.end())
					continue;

				for (size_t slot = 0; slot < std::min(arm.segmentIds.size(), synced->segmentIds.size()); ++slot) {
					if (arm.segmentIds[slot] == synced->segmentIds[slot])
						arm.segmentIds[slot].clear();
				}

				arm.skipped = arm.skipped && !synced->skipped;
			}

			return AdoptRecordedParamTestProgress(local, remote, ArmProgressAdoption::RecordedOnly);
		}
	}

	RecordedProgressMerge MergeRecordedSegmentIds(ForgeSettings& local, const ForgeSettings& remote, const ForgeSettings* lastSynced) {
		if (lastSynced && !RecordTheSameWork(*lastSynced, remote))
			lastSynced = nullptr;

		const bool comparable = RecordTheSameWork(local, remote);
		const std::set<std::string> idsBefore = RecordedIds(local);
		RecordedProgressMerge merge;

		if (comparable && local.paramTest) {
			merge.updated = AdoptParamTestProgress(*local.paramTest, *remote.paramTest, lastSynced ? &*lastSynced->paramTest : nullptr);
			ExpandParamTest(local);
		} else if (comparable) {
			merge.updated = AdoptFinishedRun(local, remote, lastSynced);
			merge.updated += AdoptQueueProgress(local, remote, lastSynced);
		}

		const std::set<std::string> localIds = comparable ? RecordedIds(local) : std::set<std::string>{};
		const std::set<std::string> syncedIds = lastSynced ? RecordedIds(*lastSynced) : std::set<std::string>{};

		for (const std::string& id : RecordedIds(remote)) {
			if (!localIds.contains(id)) {
				if (!syncedIds.contains(id))
					merge.unplacedSegmentIds.push_back(id);
			} else if (!idsBefore.contains(id)) {
				merge.adoptedSegmentIds.push_back(id);
			}
		}

		return merge;
	}
}
