#pragma once

#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/Critic/DecomposedCritic.h>
#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeLearner/LearnerIteration.h>
#include <RocketForgeInference/Networks/HlGaussCheckpoint.h>
#include <RocketForgeLearner/Rollout/RolloutRewardHeads.h>
#include <RocketForgeInference/Networks/NetworkSet.h>

#include <functional>

namespace RocketForge {
	struct CriticNeeds {
		enum class Units { Scaled, Raw };
		int streams;
		Units units;
		bool valueTrunk;
		static CriticNeeds FromConfig(const LearnerConfig& config, int outputs);
	};

	struct RewardStreams {
		torch::Tensor rewards, weights, presence;
	};

	struct CriticLoss {
		torch::Tensor regression, histogram;

		torch::Tensor Total() const { return histogram.defined() ? regression + histogram : regression; }
	};

	/**
	 * Each ensemble member trains on its slice of a packed batch.
	 * The slices split the padded rows, so the split points stay put while the valid-row count varies between rollouts,
	 * and a captured update keeps its recordings.
	 * Padding sits at the end, so the last member gets fewer valid rows;
	 * when that leaves it under MIN_PADDED_SPLIT_SHARE of an even share, the slices split the valid rows instead.
	 * A single valid row trains every member with equal weight.
	 */
	struct CriticRowPartition {
		/** The smallest share of an even split of the valid rows that the last member may get from a split of the padded rows. */
		static constexpr double MIN_PADDED_SPLIT_SHARE = 0.95;

		int networks;
		int64_t validRows, paddedRows, chunkStart, chunkRows;

		bool SharesRows() const { return networks > 1 && validRows == 1; }

		bool SplitsPaddedRows() const {
			if (networks == 1 || paddedRows <= validRows)
				return false;
			const int64_t lastMemberRows = validRows - (networks - 1) * paddedRows / networks;
			return (double)lastMemberRows * networks >= MIN_PADDED_SPLIT_SHARE * (double)validRows;
		}

		std::pair<int64_t, int64_t> Slice(int index) const {
			if (networks == 1 || SharesRows())
				return {0, chunkRows};
			const int64_t splitRows = SplitsPaddedRows() ? paddedRows : validRows;
			auto boundary = [&](int i) { return std::clamp(i * splitRows / networks - chunkStart, int64_t{0}, chunkRows); };
			const int64_t begin = boundary(index);
			return {begin, boundary(index + 1) - begin};
		}
	};

	/**
	 * Owns the value readout, reward streams, critic targets, minibatch loss and checkpoint interpretation.
	 * For a set without critic networks it values every observation at zero and trains nothing.
	 * The network set owns the critic networks and the training groups own their optimizers.
	 */
	class Critic {
	public:
		static std::unique_ptr<Critic> Create(NetworkSet& networks, const LearnerConfig& config);
		virtual ~Critic() = default;

		const CriticNeeds& Needs() const { return _needs; }

		torch::Device Device() const { return _networks.Policy().device; }

		/**
		 * Receives the critic's forward of one batch, so an add-on's head reuses it.
		 * goalInput is what the goal head reads: the value trunk's features, or obs itself when the set has no value trunk.
		 * valueFeatures is what the critic heads read: the value trunk's features, or the shared features when the set has no value trunk.
		 */
		using ValueInputHook = std::function<void(const torch::Tensor& goalInput, const torch::Tensor& valueFeatures)>;

		/** The critic's values for obs, read as Readout names. onValueInput, when set, is called once. */
		torch::Tensor Predict(const torch::Tensor& obs, torch::Tensor* disagreement, const ValueInputHook& onValueInput = {}) const;

		/** Predict's values from features that are already computed. Writes the networks' disagreement when it is non-null. */
		virtual torch::Tensor Values(const torch::Tensor& features, torch::Tensor* disagreement = nullptr) const;
		virtual torch::Tensor RewardUnits(const torch::Tensor& predictions) const;

		/** The reward rows GAE runs on: scalar rewards, or the unweighted heads with their weights and presence. */
		virtual RewardStreams Streams(const RocketForge::RolloutTensors& tensors, const RolloutRewardHeads& heads) const;

		virtual RocketForge::CriticTargets PrepareTargets(
			const RocketForge::RolloutTensors& tensors,
			const RocketForge::RolloutValues& values,
			const RocketForge::RolloutAdvantages& advantages,
			RocketForge::Report& report
		);

		/** True when Loss allocates a workspace per row, so CPU updates keep each chunk to the microbatch size. */
		virtual bool BoundsLossRows() const { return false; }

		/** A staged microbatch starts at index zero in its tensors and at batchOffset in the ensemble's row partition. */
		virtual CriticLoss Loss(
			const RocketForge::ExperienceTensors& batch,
			int64_t start,
			int64_t stop,
			const torch::Tensor& features,
			int epoch,
			int64_t batchOffset = 0
		);

		/** Loss computes different values in some epochs; each distinct value needs its own CUDA graph recording. */
		virtual int64_t RecordingVariant(int epoch) const { return 0; }

		virtual void BeginPass() {}

		virtual void FinishPass(RocketForge::Report&) {}

		/** The critic mean, or the HL-Gauss histogram once its head is live. */
		virtual CriticReadout Readout() const { return {}; }

		virtual std::optional<RocketForge::HlGaussCheckpoint> HistogramState() const { return {}; }

		virtual void RestoreHistogram(const std::optional<RocketForge::HlGaussCheckpoint>& state) {}

		virtual RocketForge::PopArtStats* HeadStats() const { return nullptr; }

		/** Names the reward heads of the per-head stats; throws unless the critic is decomposed. */
		virtual void SetHeadNames(const std::vector<std::string>& names);

		struct RestorePlan {
			std::optional<RocketForge::HlGaussCheckpoint> histogram;
			bool savedGoal, savedTrunk, convert, restoreHistogram;
			int restoredNetworks;
		};

		/**
		 * Writes HLG_STATE.json into the folder when there is a histogram state, and nothing otherwise.
		 * Throws if the write fails.
		 */
		void SaveCheckpoint(const std::filesystem::path& folder) const;

		RestorePlan PlanRestore(
			const std::filesystem::path& folder,
			bool bootstrap,
			bool remap,
			RocketForge::Model* goal,
			std::vector<RocketForge::Model*>& load
		) const;

		void RestoreWeights(
			const std::filesystem::path& folder,
			const RestorePlan& plan,
			const std::vector<std::string>& savedNames,
			const std::vector<std::string>& headNames
		);

		/** Writes the per-head value stats into stats; leaves it untouched when the critic has none. */
		void SaveStats(nlohmann::json& stats) const;

		/** Restores the per-head value stats SaveStats wrote; the result says which heads were found. */
		RocketForge::ValueHeadsLoadResult LoadStats(const nlohmann::json& stats);

	protected:
		Critic(NetworkSet& networks, const LearnerConfig& config);

		virtual RocketForge::CriticTargets
		BuildTargets(const RocketForge::RolloutTensors&, const RocketForge::RolloutValues&, const RocketForge::RolloutAdvantages& advantages, RocketForge::Report&);
		NetworkSet& _networks;
		const LearnerConfig& _config;
		CriticNeeds _needs;
	};
}
