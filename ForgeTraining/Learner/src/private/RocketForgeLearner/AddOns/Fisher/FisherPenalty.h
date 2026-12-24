#pragma once

#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <limits>
#include <optional>

namespace RocketForge {
	struct PolicyUpdateState;
	struct FisherChunkBuffers;
	struct FisherGraphSettings;

	struct FisherPassStats {
		/** Mean score per channel in forward order. An empty collection indicates an unmeasured pass. */
		std::vector<std::vector<double>> channelScores;

		/** Penalty over primary policy gradient norm for whole optimizer batches, or NaN when the probe did not measure both. */
		double gradShare = std::numeric_limits<double>::quiet_NaN();
	};

	/** One learning pass shares its Fisher diagnostics across all optimizer batches and epochs. */
	class FisherPenalty {
	public:
		/** A coefficient of zero, as when Fisher is off, makes every call a no-op. */
		FisherPenalty(RocketForge::NetworkSet& models, const RocketForge::LearnerConfig& config, double coefficient);

		/**
		 * Run first on cleared optimizer gradients so the probe can capture the penalty before the primary loss accumulates.
		 * The batch must already be shuffled, because its first rows are the sample.
		 * Training graphs replay reusable chunk sizes on fixed input buffers.
		 */
		void BackwardBatch(
			torch::Tensor observations,
			torch::Tensor masks,
			double lossScale = 1,
			RocketForge::PolicyUpdateState* recordings = nullptr
		);

		/** What the recordings of an update with this penalty depend on; absent when the penalty is off. */
		std::optional<FisherGraphSettings> GraphSettings() const;

		/** Measures the gradient share once the optimizer batch's gradients are complete and before they are clipped. */
		void EndBatch();

		FisherPassStats ReportMetrics(Report& report, const char* primaryNormName) const;

	private:
		/**
		 * Backpropagates one chunk's weighted penalty and returns each site's channel scores.
		 * A defined termScale holds the weight on the device, so a recording reads each batch's weight.
		 */
		std::vector<torch::Tensor> BackwardChunk(
			torch::Tensor observations,
			torch::Tensor masks,
			torch::Tensor draws,
			double termWeight,
			const torch::Tensor& termScale = {}
		);

		void RecordedChunk(
			FisherChunkBuffers& chunk,
			RocketForge::PolicyUpdateState& recordings,
			const torch::Tensor& observations,
			const torch::Tensor& masks,
			const torch::Tensor& draws,
			double termWeight,
			double statWeight
		);

		void AddChannelScores(const std::vector<torch::Tensor>& channelScores, double statWeight);

		RocketForge::NetworkSet& _models;
		FisherPenaltyConfig _settings;
		float _temperature, _minActionProbability;
		double _coefficient;
		std::vector<torch::Tensor> _trainedParameters, _policyParameters;
		torch::Tensor _penaltyNormSum, _primaryNormSum;
		int64_t _measuredBatches = 0;

		/** Independent snapshots because the primary backward adds to the same parameter gradients. */
		std::vector<torch::Tensor> _batchPolicyPenaltyGrads;

		/** Per site, each channel's score summed over represented rows. */
		std::vector<torch::Tensor> _channelScoreSums;

		int64_t _representedRows = 0, _sampledRows = 0, _batches = 0;
	};
}
