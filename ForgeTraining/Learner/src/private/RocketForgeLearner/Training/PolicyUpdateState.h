#pragma once

#include <RocketForgeLearner/AddOns/Fisher/FisherPenaltyConfig.h>
#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/Training/TrainableGroup.h>
#include <RocketForgeLearner/Util/Timer.h>
#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace RocketForge {
	/** Accumulates a mean on the device, so adding a value never waits on the host. */
	struct TensorAvgTracker {
		torch::Tensor total, count;

		/** Skips NaN values, and values whose condition is false. */
		void Add(const torch::Tensor& value, const torch::Tensor& condition = {});

		/** Adds a sum and the number of samples behind it, without the filtering that Add does. */
		void AddTotals(const torch::Tensor& sum, const torch::Tensor& samples);

		/** Adds a mean over `samples` values, weighted by that count; skips a NaN mean. */
		void AddMean(const torch::Tensor& mean, const torch::Tensor& samples);

		/** Adds a sum over `samples` values; skips the whole sum when it isn't finite. */
		void AddFiniteSum(const torch::Tensor& sum, const torch::Tensor& samples);

		/** The mean in double precision, or nothing before the first sample. Waits for the device, unlike the rest. */
		std::optional<double> ReadMean() const;

		/** Set by PolicyUpdateState::ReadMetrics; zero for a tracker that saw no values. */
		float mean = 0;
	};

	struct PolicyUpdateMetrics {
		TensorAvgTracker entropy, divergence, policyLoss, policyLossAbs, entropyBonus, relativeEntropyLoss;
		TensorAvgTracker goalLoss, silLoss, guidingLoss, clip, positiveAboveClip, gradientNorm, appliedGradientScale;

		auto All() {
			return std::array{
				&entropy,
				&divergence,
				&policyLoss,
				&policyLossAbs,
				&entropyBonus,
				&relativeEntropyLoss,
				&goalLoss,
				&silLoss,
				&guidingLoss,
				&clip,
				&positiveAboveClip,
				&gradientNorm,
				&appliedGradientScale
			};
		}
	};

	struct FisherGraphSettings {
		FisherEstimator estimator;
		int64_t fullRows, tailRows;
		bool operator==(const FisherGraphSettings&) const = default;
	};

	/** The parts of a transfer's imitation loss that its recordings embed. */
	struct TransferGraphSettings {
		bool hardActionLabels, klDivergence;
		float reverseKlFraction, lossScale, lossExponent;
		bool operator==(const TransferGraphSettings&) const = default;
	};

	/** Host decisions embedded in a recording. */
	struct PolicyGraphSettings {
		bool trainPolicy, trainCritic, trainShared, maskEntropy, bf16, fp16, histogramLive;

		/** Stages the value targets for an add-on that reads them, which the critic's own loss does only when it trains. */
		bool stageValueTargets;

		/** Stages the rows' entropy coefficients for an add-on or a custom update, which can read them while the policy doesn't train. */
		bool stageEntropyCoefficients;

		/** What a custom update's step computes besides its own loss; false for the learner's own update. */
		bool valueFeatures, addOnLosses;

		/** Graphs bind columns by position. Equal shapes and types alone cannot identify the column each loss reads. */
		std::vector<std::vector<std::string>> addOnColumns;

		int objective;
		float clipRange, lowerClip, upperClip, temperature, probabilityFloor;
		std::optional<float> guidingStrength, silCoefficient;
		std::optional<FisherGraphSettings> fisher;

		/** Set only by a transfer's update, which trains on the imitation loss instead of a policy objective. */
		std::optional<TransferGraphSettings> transfer;
		std::vector<uint64_t> generations;
		std::vector<std::pair<const void*, bool>> parameters;
		std::vector<const void*> affineBuffers;
		bool operator==(const PolicyGraphSettings&) const = default;
	};

	struct FisherChunkBuffers {
		torch::Tensor observations, masks, draws, termScale;
		std::vector<torch::Tensor> channelScores;
	};

	struct EntropyProbeRows {
		torch::Tensor states, masks, actions, logProbs, advantages;
	};

	/** Inputs and outputs whose storage stays bound to one recorded probe shape. */
	struct EntropyChunkBuffers {
		EntropyProbeRows inputs;
		torch::Tensor rowNumbers, rowCount;
		torch::Tensor policyGradient, entropyGradient, meanEntropies;
	};

	/** Owns graph-bound storage independently of shuffles, optimizer batches and reports. */
	struct PolicyUpdateState {
		PolicyUpdateMetrics metrics;

		/** Kept apart from metrics because an update reads it in double precision. */
		TensorAvgTracker criticLoss;

		torch::Tensor entropyScale, goalRows, silRows, silLoss;
		RocketForge::ExperienceTensors staged;

		PolicyUpdateState();
		~PolicyUpdateState();

		/** Zeroes every tracker's totals in place, so their device storage stays bound to the recordings. */
		void ClearMetrics();

		/** Writes the coefficient into entropyScale, whose storage the recordings read. */
		void SetEntropyScale(float coefficient, const torch::Device& device);

		/** The entropy coefficient of rows [start, stop) of inputs, as [rows]: each row's own when inputs has them, else entropyScale. */
		torch::Tensor EntropyScaleRows(const ExperienceTensors& inputs, int64_t start, int64_t stop) const;

		/** Copies every tracker's mean to the host in one transfer. */
		void ReadMetrics(double& metricSyncTime);

		/** Runs the update on the graph stream until Finish; destroying it unfinished discards the partial batch's gradients. */
		struct StreamScope {
			virtual ~StreamScope() = default;

			/** Makes the caller's stream wait for the update's work. Call it once, before reading anything that the update wrote. */
			virtual void Finish() = 0;
		};

		/** Settings that differ from the previous pass's discard every recording. */
		std::unique_ptr<StreamScope> EnterStream(
			const torch::Device& device,
			const PolicyGraphSettings& settings,
			const std::vector<RocketForge::TrainableGroup*>& groups
		);

		/** Copies one chunk of source, starting at row start, into the fixed staged tensors that the recordings read. */
		void Stage(const RocketForge::ExperienceTensors& source, int64_t start, int criticCount);

		/** Zeroes the recorded gradient buffers and points each parameter's gradient at its buffer. Call it inside the stream scope. */
		void BindGradients();

		/**
		 * Ends a batch after its optimizer step.
		 * The first call notes which parameters received gradients and marks the warm-up done.
		 * Every call then resets those gradients to undefined.
		 */
		void FinishBatch(const std::vector<RocketForge::TrainableGroup*>& groups);

		/** Replays the staged chunk's recording, recording it first; a different `variant` keeps a separate recording. */
		void Microbatch(int64_t variant, const std::function<void()>& run);
		void OptimizerStep(const std::function<void()>& run);

		/** Returns staging for a reusable Fisher chunk size, or null for eager execution. */
		FisherChunkBuffers* FisherChunkFor(int64_t rows);

		/** Records or replays the Fisher backward on its staged inputs and bound parameter gradients. */
		void RunFisherChunk(int64_t rows, const std::function<void()>& run);

		/** Returns staging for a reusable entropy-probe chunk size, or null for eager execution. */
		EntropyChunkBuffers* EntropyChunkFor(int64_t rows);

		/** Records or replays the entropy probe's head gradients on its staged inputs. */
		void RunEntropyChunk(int64_t rows, const std::function<void()>& run);

		/** Recordings replayed since EnterStream. */
		int64_t Replays() const;

		/** Times since EnterStream that a layout or settings change discarded warmed-up recordings, each costing an eager batch. */
		int64_t Recaptures() const;

	private:
		struct Graphs;
		std::unique_ptr<Graphs> graphs;
	};

	/** What the learner keeps between iterations for one kind of step of a custom update. */
	struct CustomStepState {
		PolicyUpdateState update;

		/** Whether the microbatch size has been checked against the memory such a step took. */
		bool memoryMeasured = false;
	};
}
