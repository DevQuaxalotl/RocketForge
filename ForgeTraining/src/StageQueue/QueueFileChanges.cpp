#include "QueueFileChanges.h"

#include <RocketForgeInference/Core/JsonArchive.h>

#include <utility>
#include <vector>

using nlohmann::json;

namespace RocketForgeTraining {
	namespace {
		template <typename T>
		json ToJson(const T& value) {
			json saved;
			RocketForge::JsonSave(value, saved);

			return saved;
		}

		// The fields that say where an entry's training starts, without what is only looked up from the build.
		json StartOf(const StageSettings& entry) {
			StageSettings start;
			start.versionIncrement = entry.versionIncrement;
			start.versionOverride = entry.versionOverride;
			start.bootstrap = entry.bootstrap;

			if (entry.bootstrap.branchMode != BootstrapConfig::BranchMode::ContinueExisting)
				start.branchName = entry.branchName;
			if (entry.bootstrap.mode == BootstrapConfig::Mode::ContinueLatest)
				start.bootstrap.selectedExistingVersionId.clear();

			return ToJson(start);
		}

		void CopyStart(const StageSettings& from, StageSettings& to) {
			to.branchName = from.branchName;
			to.versionIncrement = from.versionIncrement;
			to.versionOverride = from.versionOverride;
			to.bootstrap = from.bootstrap;
		}

		json RecordOf(const StageSettings& entry) {
			StageSettings record;
			record.createdSegmentId = entry.createdSegmentId;
			record.requestedSetup = entry.requestedSetup;

			return ToJson(record);
		}

		// What a recorded segment belongs to: once one of these changes, the segment is no longer the entry's.
		json TrainedStageOf(const StageSettings& entry) {
			StageSettings trained;
			trained.stageName = entry.stageName;
			trained.startsNewChain = entry.startsNewChain;
			trained.transfer = entry.transfer;

			return ToJson(trained);
		}

		bool ChangedOnlyInProgress(const ForgeSettings& file, const ForgeSettings& onDisk) {
			if (file.stages.size() != onDisk.stages.size())
				return false;

			ForgeSettings withoutProgress = onDisk;
			withoutProgress.finishedRunSegmentIds = file.finishedRunSegmentIds;

			for (size_t i = 0; i < file.stages.size(); ++i) {
				const StageSettings& before = file.stages[i];
				StageSettings& entry = withoutProgress.stages[i];

				entry.createdSegmentId = before.createdSegmentId;
				entry.requestedSetup = before.requestedSetup;
				entry.targetTotalTimesteps = before.targetTotalTimesteps;
				entry.allowSegmentSetupMismatch = before.allowSegmentSetupMismatch;
				CopyStart(before, entry);
			}

			return IsSameSettingsFile(file, withoutProgress);
		}
	}

	bool IsSameSettingsFile(const ForgeSettings& a, const ForgeSettings& b) {
		return ToJson(a) == ToJson(b);
	}

	bool AdoptRecordedQueueProgress(ForgeSettings& edited, const QueueEditBase& base, const ForgeSettings& onDisk) {
		if (edited.paramTest || onDisk.paramTest)
			return false;

		// An editor shows another build when the file's build doesn't exist yet, and the segments belong to the file's.
		if (edited.buildName != base.shown.buildName || edited.buildName != onDisk.buildName)
			return false;
		if (edited.stages.size() != onDisk.stages.size() || base.shown.stages.size() != onDisk.stages.size())
			return false;
		if (!ChangedOnlyInProgress(base.file, onDisk))
			return false;

		std::vector<StageSettings> merged = edited.stages;

		for (size_t i = 0; i < merged.size(); ++i) {
			StageSettings& entry = merged[i];
			const StageSettings& before = base.file.stages[i];
			const StageSettings& shown = base.shown.stages[i];
			const StageSettings& recorded = onDisk.stages[i];

			const bool recordChanged = RecordOf(recorded) != RecordOf(before);
			const bool startChanged = StartOf(recorded) != StartOf(before);

			if ((recordChanged || startChanged) && TrainedStageOf(entry) != TrainedStageOf(shown))
				return false;

			if (recordChanged) {
				entry.createdSegmentId = recorded.createdSegmentId;
				entry.requestedSetup = recorded.requestedSetup;
			}

			if (startChanged) {
				if (StartOf(entry) != StartOf(shown))
					return false;

				CopyStart(recorded, entry);
			}

			const bool targetEdited = entry.targetTotalTimesteps != shown.targetTotalTimesteps;

			if (recorded.targetTotalTimesteps != before.targetTotalTimesteps) {
				if (targetEdited)
					return false;

				entry.targetTotalTimesteps = recorded.targetTotalTimesteps;
			} else if (targetEdited && entry.requestedSetup) {
				// A progress reset puts the requested target back, so it follows the user's edit.
				entry.requestedSetup->targetTotalTimesteps = entry.targetTotalTimesteps;
			}
		}

		edited.stages = std::move(merged);
		edited.finishedRunSegmentIds = onDisk.finishedRunSegmentIds;

		return true;
	}
}
