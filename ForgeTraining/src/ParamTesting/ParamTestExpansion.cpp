#include "ParamTestExpansion.h"

#include "StageQueue/StageQueueRunner.h"
#include "Storage/BuildStorage.h"

#include <algorithm>
#include <optional>
#include <sstream>
#include <vector>

using namespace std;

namespace RocketForgeTraining {

	namespace {
		bool SameOverrideTarget(const StageParameterOverride& a, const StageParameterOverride& b)
		{
			return a.kind == b.kind && a.group == b.group && a.name == b.name;
		}

		vector<StageParameterOverride> LayerOverrides(const ParamTestChainStage& stage, const ParamTestArm& arm)
		{
			vector<StageParameterOverride> overrides;
			for (const StageParameterOverride& chainOverride : stage.parameterOverrides) {
				const bool armReplacesIt = any_of(arm.parameterOverrides.begin(), arm.parameterOverrides.end(),
					[&](const StageParameterOverride& armOverride) { return SameOverrideTarget(armOverride, chainOverride); });

				if (!armReplacesIt)
					overrides.push_back(chainOverride);
			}

			overrides.insert(overrides.end(), arm.parameterOverrides.begin(), arm.parameterOverrides.end());
			return overrides;
		}

		string MakeEntryNotes(
			const ParamTestStart& start,
			const ParamTestChainStage& stage,
			const ParamTestArm& arm,
			const vector<StageParameterOverride>& overrides)
		{
			ostringstream out;
			if (!stage.notes.empty())
				out << stage.notes << "\n\n";

			out << "Param test arm: " << arm.name;
			if (!arm.notes.empty())
				out << "\n" << arm.notes;

			if (start.mode == ParamTestStart::Mode::New)
				out << "\nStart: new";
			else
				out << "\nStart: " << start.sourceSegmentId << " (" << start.sourceStage << ")";

			if (!overrides.empty()) {
				out << "\nOverrides:";
				for (const StageParameterOverride& override : overrides) {
					const string group = override.kind == StageParameterOverrideKind::RewardWeight ? "Reward" : override.group;
					out << "\n- " << group << " / " << override.name << " = " << override.value;
				}
			}

			return out.str();
		}

		void ApplyFreshChainStart(StageSettings& entry, const ParamTestStart& start)
		{
			entry.bootstrap.branchMode = BootstrapConfig::BranchMode::CreateNew;

			// A fresh model has no parent major to share, so each fresh arm becomes its own version line.
			// An arm branching off a saved segment stays inside that segment's major.
			if (start.mode == ParamTestStart::Mode::New) {
				entry.bootstrap.mode = BootstrapConfig::Mode::New;
				entry.versionIncrement = VersionIncrement::Major;
			} else {
				entry.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
				entry.bootstrap.sourceStage = start.sourceStage;
				entry.bootstrap.sourceVersionId = start.sourceSegmentId;
				entry.versionIncrement = VersionIncrement::Minor;
			}
		}
	}

	void ExpandParamTest(ForgeSettings& settings)
	{
		if (!settings.paramTest.has_value())
			return;

		ParamTestSettings& paramTest = *settings.paramTest;
		const size_t chainLength = paramTest.chain.size();
		settings.stages.clear();

		for (size_t armIndex = 0; armIndex < paramTest.arms.size(); ++armIndex) {
			ParamTestArm& arm = paramTest.arms[armIndex];
			arm.segmentIds.resize(chainLength);

			if (arm.skipped)
				continue;

			for (size_t chainIndex = 0; chainIndex < chainLength; ++chainIndex) {
				const ParamTestChainStage& stage = paramTest.chain[chainIndex];
				const string& recordedSegmentId = arm.segmentIds[chainIndex];
				const bool armStart = chainIndex == 0;

				StageSettings entry;
				entry.stageName = stage.stageName;
				entry.targetTotalTimesteps = stage.targetTotalTimesteps;
				entry.warmStartPolicy = stage.warmStartPolicy;
				entry.warmStartIterations = stage.warmStartIterations;
				entry.staticOpponentsEnabled = stage.staticOpponentsEnabled;
				entry.branchName = ParamTestBranchName(arm);
				entry.parameterOverrides = LayerOverrides(stage, arm);
				entry.versionNotes = MakeEntryNotes(paramTest.start, stage, arm, entry.parameterOverrides);
				entry.startsNewChain = armStart;
				entry.paramTestOrigin = ParamTestOrigin{ armIndex, chainIndex };

				if (!recordedSegmentId.empty())
					FlipBootstrapToContinueExisting(entry, recordedSegmentId);
				else if (armStart)
					ApplyFreshChainStart(entry, paramTest.start);
				else
					entry.versionIncrement = VersionIncrement::Minor;

				settings.stages.push_back(std::move(entry));
			}
		}
	}

	void RecordParamTestProgress(ForgeSettings& settings)
	{
		if (!settings.paramTest.has_value())
			return;

		vector<ParamTestArm>& arms = settings.paramTest->arms;
		for (const StageSettings& entry : settings.stages) {
			if (!entry.paramTestOrigin.has_value() || entry.paramTestOrigin->armIndex >= arms.size())
				continue;

			vector<string>& segmentIds = arms[entry.paramTestOrigin->armIndex].segmentIds;
			if (segmentIds.size() <= entry.paramTestOrigin->chainIndex)
				segmentIds.resize(entry.paramTestOrigin->chainIndex + 1);

			segmentIds[entry.paramTestOrigin->chainIndex] = entry.createdSegmentId;
		}
	}

	bool ResetParamTestProgress(ForgeSettings& settings, const string& armName)
	{
		if (!settings.paramTest.has_value())
			return false;

		vector<ParamTestArm>& arms = settings.paramTest->arms;
		const bool everyArm = armName.empty();
		if (!everyArm && none_of(arms.begin(), arms.end(), [&](const ParamTestArm& arm) { return arm.name == armName; }))
			return false;

		// Re-expansion rebuilds every arm from its slots, so the other arms' progress must be in them first.
		RecordParamTestProgress(settings);

		for (ParamTestArm& arm : arms) {
			if (!everyArm && arm.name != armName)
				continue;

			arm.segmentIds.clear();
			arm.skipped = false;
		}

		ExpandParamTest(settings);
		return true;
	}

	string ParamTestBranchName(const ParamTestArm& arm)
	{
		return BuildStorage::SanitizeFolderPart(arm.name);
	}

	string LatestArmSegmentId(const ParamTestArm& arm)
	{
		const auto latest = find_if(arm.segmentIds.rbegin(), arm.segmentIds.rend(), [](const string& id) { return !id.empty(); });
		return latest == arm.segmentIds.rend() ? string() : *latest;
	}

	vector<ParamTestArmStatus> DescribeParamTestArms(const ForgeSettings& settings, const vector<QueuePlanEntry>& plan)
	{
		vector<ParamTestArmStatus> statuses;
		if (!settings.paramTest.has_value())
			return statuses;

		const ParamTestSettings& paramTest = *settings.paramTest;
		const size_t chainLength = paramTest.chain.size();
		vector<bool> planned(paramTest.arms.size(), false);
		vector<optional<size_t>> firstWork(paramTest.arms.size());

		for (const ParamTestArm& arm : paramTest.arms) {
			ParamTestArmStatus status;
			status.segmentIds = arm.segmentIds;
			status.segmentIds.resize(chainLength);
			statuses.push_back(std::move(status));
		}

		for (const QueuePlanEntry& planEntry : plan) {
			if (planEntry.stageIndex >= settings.stages.size())
				continue;

			const optional<ParamTestOrigin>& origin = settings.stages[planEntry.stageIndex].paramTestOrigin;
			if (!origin.has_value() || origin->armIndex >= statuses.size() || origin->chainIndex >= chainLength)
				continue;

			planned[origin->armIndex] = true;

			if (!planEntry.segmentId.empty())
				statuses[origin->armIndex].segmentIds[origin->chainIndex] = planEntry.segmentId;

			if (planEntry.kind != ActionKind::Skip && !firstWork[origin->armIndex].has_value())
				firstWork[origin->armIndex] = origin->chainIndex;
		}

		for (size_t armIndex = 0; armIndex < statuses.size(); ++armIndex) {
			const ParamTestArm& arm = paramTest.arms[armIndex];
			ParamTestArmStatus& status = statuses[armIndex];
			const bool recorded = !LatestArmSegmentId(arm).empty();

			const auto firstEmpty = find(status.segmentIds.begin(), status.segmentIds.end(), string());
			const size_t recordedSlots = static_cast<size_t>(firstEmpty - status.segmentIds.begin());
			const bool everySlotRecorded = chainLength > 0 && recordedSlots == chainLength;

			if (arm.skipped) {
				status.state = ParamTestArmStatus::State::Skipped;
			} else if (!recorded) {
				status.state = ParamTestArmStatus::State::NotStarted;
			} else if (planned[armIndex] ? !firstWork[armIndex].has_value() : everySlotRecorded) {
				status.state = ParamTestArmStatus::State::Finished;
			} else {
				status.state = ParamTestArmStatus::State::InProgress;
				status.nextChainIndex = firstWork[armIndex].has_value() ? *firstWork[armIndex] : recordedSlots;
			}
		}

		return statuses;
	}

	int AdoptRecordedParamTestProgress(ParamTestSettings& edited, const ParamTestSettings& recorded, ArmProgressAdoption adoption)
	{
		const bool recordedOnly = adoption == ArmProgressAdoption::RecordedOnly;
		const size_t sharedChainLength = min(edited.chain.size(), recorded.chain.size());
		int changed = 0;

		for (ParamTestArm& arm : edited.arms) {
			const auto recordedArm = find_if(recorded.arms.begin(), recorded.arms.end(),
				[&arm](const ParamTestArm& candidate) { return candidate.name == arm.name; });

			if (recordedArm == recorded.arms.end())
				continue;

			if (recordedArm->skipped != arm.skipped && (recordedArm->skipped || !recordedOnly)) {
				arm.skipped = recordedArm->skipped;
				++changed;
			}

			arm.segmentIds.resize(edited.chain.size());

			for (size_t chainIndex = 0; chainIndex < sharedChainLength; ++chainIndex) {
				if (edited.chain[chainIndex].stageName != recorded.chain[chainIndex].stageName)
					continue;

				const string recordedId = chainIndex < recordedArm->segmentIds.size() ? recordedArm->segmentIds[chainIndex] : string();
				if (recordedId == arm.segmentIds[chainIndex] || (recordedOnly && recordedId.empty()))
					continue;

				arm.segmentIds[chainIndex] = recordedId;
				++changed;
			}
		}

		return changed;
	}

	vector<string> ValidateParamTestAgainstBuild(const ForgeSettings& settings, const SegmentInspector& inspect)
	{
		vector<string> errors;
		if (!settings.paramTest.has_value())
			return errors;

		const ParamTestSettings& paramTest = *settings.paramTest;
		const ParamTestStart& start = paramTest.start;

		if (start.mode == ParamTestStart::Mode::Segment) {
			const CheckpointInfo source = inspect(settings.agentName, start.sourceStage, start.sourceSegmentId);
			const string startLabel = "start segment " + start.sourceSegmentId;

			if (!source.segmentExists) {
				errors.push_back(startLabel + " is not in build " + BuildNameOrDefault(settings) + ".");
			} else if (!source.hasCheckpoints) {
				errors.push_back(
					startLabel +
					(source.trained ? " was trained, but its checkpoints aren't on this computer. Pull them, or choose another start."
									: " has no checkpoint to start from.")
				);
			} else {
				if (!source.stageName.empty() && source.stageName != start.sourceStage)
					errors.push_back(startLabel + " was trained as " + source.stageName + ", not " + start.sourceStage + ".");

				if (!paramTest.chain.empty() && paramTest.chain[0].targetTotalTimesteps <= source.latestTimesteps) {
					ostringstream message;
					message << "the first chain stage's target (" << paramTest.chain[0].targetTotalTimesteps << ") must exceed "
							<< startLabel << "'s " << source.latestTimesteps << " timesteps.";
					errors.push_back(message.str());
				}
			}
		}

		const bool startsFresh = start.mode == ParamTestStart::Mode::New;
		const string expectedStartParent = startsFresh ? string() : start.sourceSegmentId;
		const string testStart = startsFresh ? string("a new model") : start.sourceSegmentId;

		for (const ParamTestArm& arm : paramTest.arms) {
			if (arm.skipped)
				continue;

			const string resetHint = "; run `reset-progress --arm \"" + arm.name + "\"`";

			for (size_t chainIndex = 0; chainIndex < arm.segmentIds.size(); ++chainIndex) {
				const string& segmentId = arm.segmentIds[chainIndex];
				if (segmentId.empty())
					continue;

				const string stageName = chainIndex < paramTest.chain.size() ? paramTest.chain[chainIndex].stageName : string();
				const CheckpointInfo recorded = inspect(settings.agentName, stageName, segmentId);

				if (!recorded.segmentExists) {
					const string where = "which is not in build " + BuildNameOrDefault(settings);
					errors.push_back("arm '" + arm.name + "' records segment " + segmentId + ", " + where + resetHint);
					continue;
				}

				// Lineage preparation checks the stage and parent of every later slot against its predecessor,
				// but a chain start has no predecessor, so its stage and its parent (the test's start) are only checked here.
				if (chainIndex != 0)
					continue;

				if (!recorded.stageName.empty() && !stageName.empty() && recorded.stageName != stageName) {
					errors.push_back("arm '" + arm.name + "' starts from segment " + segmentId + ", trained as " + recorded.stageName
						+ ", but the chain starts with " + stageName + resetHint);
				}

				if (recorded.RowParent() != expectedStartParent) {
					const string recordedStart = recorded.RowParent().empty() ? string("a new model") : recorded.RowParent();
					errors.push_back("arm '" + arm.name + "' starts from segment " + segmentId + ", which branched from " + recordedStart
						+ ", but the test starts from " + testStart + resetHint);
				}
			}
		}

		return errors;
	}
}
