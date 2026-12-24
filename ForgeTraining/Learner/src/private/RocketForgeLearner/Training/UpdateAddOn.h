#pragma once

#include "PolicyUpdateState.h"
#include <RocketForgeLearner/Metrics/Report.h>

namespace RocketForge {
	/**
	 * Rows [start, stop) of inputs for one microbatch; obs, actionMasks and valid hold just those rows.
	 * During graph replay inputs are the fixed staging tensors.
	 */
	struct UpdateSlice {
		const RocketForge::ExperienceTensors& inputs;
		int64_t start, stop;
		const torch::Tensor& obs;
		const torch::Tensor& actionMasks;
		const torch::Tensor& valid;

		/** Undefined when a full-precision auxiliary head must compute its own features. */
		const torch::Tensor& auxiliaryFeatures;
		PolicyUpdateState& state;

		/** What the policy reads: the shared head's output in the training precision, or obs when the pass doesn't run one. */
		const torch::Tensor& features;

		/**
		 * The policy's FP32 probabilities, each taken action's log probability and each row's normalized entropy.
		 * The last two are undefined until the policy loss has run, and all three are while the policy doesn't train.
		 */
		const torch::Tensor& probs;
		const torch::Tensor& logProbs;
		const torch::Tensor& entropies;
	};

	/**
	 * One instance per active feature per policy pass.
	 * Batch probes and reports run eagerly, though a batch probe may record steps of its own.
	 * Loss, scoring backward and clipping may be recorded on the capture stream.
	 * The order MakeUpdateAddOns creates them in is the order their losses are added, which the golden updates depend on.
	 */
	class UpdateAddOn {
	public:
		virtual ~UpdateAddOn() = default;

		/**
		 * True only when the hooks that may be recorded read per-batch values from tensors,
		 * and ConfigureGraph adds every host value they bake in to the recording key; a replay never reads a host value again.
		 * An add-on returning false keeps the whole update eager.
		 */
		virtual bool SupportsCapture() const { return false; }

		/** What the log names as the reason the update runs eagerly; read only when SupportsCapture is false. */
		virtual std::string CaptureBlocker() const { return "an update add-on"; }

		/** True computes value features for ValueLoss even when the critic isn't trained. */
		virtual bool NeedsValueFeatures() const { return false; }

		/** True runs the shared head for the slice's features even when neither the policy nor the critic trains. */
		virtual bool NeedsSharedFeatures() const { return false; }

		/** Runs only when a training graph is requested: records this feature's settings and adds the groups it steps. */
		virtual void ConfigureGraph(PolicyGraphSettings&, std::vector<TrainableGroup*>&, const RocketForge::ExperienceTensors&) {}

		/** May replace the entropy coefficient once, for every batch and epoch of the update. */
		virtual void SetEntropyCoefficient(float&) const {}

		/**
		 * Sees the first epoch's shuffled batches before any of them trains, and only when the policy trains.
		 * recordings is set only while this update runs inside the training graphs' stream.
		 */
		virtual void ObserveShuffle(
			const ExperienceTensors& rollout,
			const std::vector<ExperienceTensors>& batches,
			PolicyUpdateState* recordings,
			Report& report
		) {}

		/** Runs eagerly at the start of each pass over the rollout, for a feature with optimizers outside TrainableNetworks. */
		virtual void BeginPass(int pass) {}

		/**
		 * Runs eagerly before each batch's microbatches; lossScale is the FP16 loss scale, or 1.
		 * Fisher can replay its chunk backward on the training stream.
		 */
		virtual void BeginBatch(const RocketForge::ExperienceTensors&, PolicyUpdateState&, float lossScale) {}

		/** Runs eagerly before each chunk's forward and backward, recorded or not, to stage that chunk's own inputs. */
		virtual void StageChunk(int64_t chunk) {}

		/**
		 * Returns each row's policy loss term, as [rows], to train on in place of the stage's objective,
		 * or an undefined tensor to leave the objective as it is.
		 * Runs only when the policy trains, after the slice's log probabilities are set.
		 */
		virtual torch::Tensor ReplacementPolicyTerms(const UpdateSlice&) { return {}; }

		/** Adds to the policy loss when the policy trains; microDivisor is the microbatch's valid-row count, at least 1. */
		virtual void PolicyLoss(
			const UpdateSlice&,
			const torch::Tensor& probs,
			const torch::Tensor& logProbs,
			const torch::Tensor& microDivisor,
			torch::Tensor& loss
		) {}

		/** Adds to the value loss, which is undefined when the critic isn't trained. */
		virtual void ValueLoss(const UpdateSlice&, const torch::Tensor& valueFeatures, torch::Tensor& loss) {}

		/** Adds to the policy-side loss, which is undefined when the policy isn't trained. */
		virtual void AuxiliaryLoss(const UpdateSlice&, torch::Tensor& loss) {}

		/** Read after BeginBatch; true runs the scoring hooks for this batch. */
		virtual bool FitsScoring() const { return false; }

		/**
		 * Captured, runs inside each microbatch on the staged rows.
		 * Eager, runs after clipping and before the optimizer step, so it sees the pre-update features,
		 * and is skipped for a batch rejected for nonfinite gradients.
		 */
		virtual void ScoringBackward(const RocketForge::ExperienceTensors&, int64_t start, int64_t stop) {}

		/**
		 * The hooks from here to FinishBatch are skipped for a batch rejected for nonfinite gradients.
		 * BeforeClip always runs eagerly; the clip hooks may be recorded.
		 */
		virtual void BeforeClip() {}

		virtual void ClipGradients() {}

		/** Runs only inside a captured step; eager StepScoring clips its own groups. */
		virtual void ClipScoringGradients() {}

		/** Runs only for an eager step. */
		virtual void StepScoring(RocketForge::Report&) {}

		virtual void FinishBatch(PolicyUpdateState&) {}

		/** Runs once per update; accepted is false when any batch of it was rejected for nonfinite gradients. */
		virtual void FinishUpdate(RocketForge::Report&, PolicyUpdateState&, bool accepted, bool firstIteration) {}
	};
}
