#pragma once

#include "Settings/ForgeSettings.h"
#include "StageQueue/StageQueueRunner.h"

#include <string>
#include <vector>

namespace RocketForgeTraining {

	/**
	 * Rebuilds settings.stages from settings.paramTest: one entry per chain stage for every arm that is not skipped,
	 * in arm order, each tagged with its paramTestOrigin. No-op when there is no param test.
	 * Recorded arm slots expand as continue targets, so re-expanding a partly trained test resumes it.
	 */
	void ExpandParamTest(ForgeSettings& settings);

	/** Copies each expanded entry's createdSegmentId into its arm's slot. No-op for a queue. */
	void RecordParamTestProgress(ForgeSettings& settings);

	/**
	 * Clears the recorded progress (segmentIds and skipped) of one arm, or of every arm when armName is empty,
	 * then re-expands. Returns false when armName names no arm. Segments on disk are untouched.
	 */
	bool ResetParamTestProgress(ForgeSettings& settings, const std::string& armName = {});

	/** The branch an arm trains on: its name through BuildStorage::SanitizeFolderPart. */
	std::string ParamTestBranchName(const ParamTestArm& arm);

	/** The last non-empty recorded segment id, or empty. */
	std::string LatestArmSegmentId(const ParamTestArm& arm);

	/** Where one arm of a param test stands. */
	struct ParamTestArmStatus {
		enum class State {
			NotStarted,
			InProgress,
			Finished,
			Skipped,
		};

		State state = State::NotStarted;

		/** InProgress only: the chain index the arm trains next. */
		size_t nextChainIndex = 0;

		/** One per chain stage: the segment the plan continues or would create, else the recorded one, else empty. */
		std::vector<std::string> segmentIds;
	};

	/**
	 * The status of every arm of an expanded param test, from its bookkeeping and from plan (PlanQueue of the same settings).
	 * An arm is finished when every one of its entries plans a Skip, which only a recorded segment at its target does.
	 * With no plan entries for an arm, the status comes from its recorded slots alone, and every slot recorded reads as finished.
	 */
	std::vector<ParamTestArmStatus> DescribeParamTestArms(const ForgeSettings& settings, const std::vector<QueuePlanEntry>& plan);

	/** Which of recorded's arm bookkeeping AdoptRecordedParamTestProgress takes. */
	enum class ArmProgressAdoption {
		/** Every matched slot and skipped flag, so a reset recorded elsewhere sticks. */
		Everything,

		/** Only recorded segment ids and skips, so progress is never lost. */
		RecordedOnly,
	};

	/**
	 * Copies recorded's arm bookkeeping (segmentIds and skipped) into edited.
	 * Arms match by name, and a slot is taken where the chain stage at that index has the same name in both,
	 * since either file may have gained, lost, reordered or renamed arms and stages while the other ran.
	 * Unmatched arms and slots keep their own bookkeeping.
	 * Returns the number of slots and skipped flags changed.
	 */
	int AdoptRecordedParamTestProgress(
		ParamTestSettings& edited,
		const ParamTestSettings& recorded,
		ArmProgressAdoption adoption = ArmProgressAdoption::Everything);

	/**
	 * Checks a param test against the build on disk: the start segment and every arm's recorded progress.
	 * Empty when valid or when settings is a queue.
	 */
	std::vector<std::string> ValidateParamTestAgainstBuild(const ForgeSettings& settings, const SegmentInspector& inspect);
}
