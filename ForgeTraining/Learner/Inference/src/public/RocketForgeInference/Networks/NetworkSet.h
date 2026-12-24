#pragma once

#include "CriticReadout.h"
#include "Model.h"
#include "NetworkSetConfig.h"

namespace RocketForge {
	struct NetworkShape {
		int obsSize;
		int numActions;
		int criticOutputs = 1;
		int criticNetworks = 0;
		bool valueTrunk = false;
		int histogramBins = 0;
	};

	struct PolicyActivations {
		torch::Tensor logits;
		std::vector<torch::Tensor> hidden;
	};

	/** Owns one actor and its optional value networks. Version snapshots contain only the actor path. */
	class NetworkSet {
	public:
		NetworkSet() = default;

		NetworkSet(
			const NetworkSetConfig& config,
			NetworkShape shape,
			torch::Device device,
			std::unique_ptr<RocketForge::Model>* goalHead = nullptr
		);

		/** Throws when policy is null. sharedHead may be null. */
		NetworkSet(std::unique_ptr<RocketForge::Model> sharedHead, std::unique_ptr<RocketForge::Model> policy);
		NetworkSet(NetworkSet&&) noexcept = default;
		NetworkSet& operator=(NetworkSet&&) noexcept = default;

		/** Throws when the set has no policy. */
		RocketForge::Model& Policy() const;

		RocketForge::Model* SharedHead() const { return _sharedHead.get(); }

		RocketForge::Model* ValueTrunk() const { return _valueTrunk.get(); }

		RocketForge::Model* Histogram() const { return _histogram.get(); }

		/** Returns null when index is out of range. */
		RocketForge::Model* Critic(int index = 0) const;

		int CriticNetworkCount() const { return static_cast<int>(_critics.size()); }

		const NetworkInferenceSettings& Inference() const { return _inference; }

		/** The critic models in head order; empty for an inference-only set. */
		std::vector<RocketForge::Model*> Critics() const;

		/** Every model in the set, in the order shared head, policy, value trunk, critics, histogram head. Absent models are skipped. */
		std::vector<RocketForge::Model*> Models() const;

		/** Returns the model whose modelName matches, or null. */
		RocketForge::Model* Find(std::string_view name) const;

		/** Returns an eval-mode copy of the shared head and policy with gradients disabled, or an empty set when there is no policy. */
		NetworkSet ClonePolicy() const;

		/** Runs the shared head, or returns obs unchanged when the set has none. */
		torch::Tensor SharedFeatures(torch::Tensor obs) const;

		torch::Tensor PolicyTrunk(torch::Tensor features, int headDepth = 1) const;
		torch::Tensor PolicyHead(torch::Tensor trunk, int headDepth = 1) const;
		std::vector<torch::Tensor> PolicyHeadParameters(int headDepth = 1) const;

		/** Returns action probabilities for features from SharedFeatures, using the set's inference temperature and probability floor. */
		torch::Tensor PolicyProbs(torch::Tensor features, const torch::Tensor& masks) const;

		/** Runs obs through the shared head and policy, collecting each one's hidden activations alongside the policy logits. */
		PolicyActivations PolicyWithActivations(torch::Tensor obs) const;

		/** Runs the value trunk, or returns features unchanged when the set has none. */
		torch::Tensor ValueFeatures(torch::Tensor features) const;

		/** Throws when index is not a valid critic. */
		torch::Tensor CriticOutput(int index, torch::Tensor valueFeatures) const;

		/**
		 * Returns the critic value that readout names: the histogram head's expected value, or the mean of the critic outputs.
		 * disagreementSum, when given, receives the critics' summed spread around their mean, or an undefined tensor with a single critic.
		 * Throws when readout uses the histogram and the set has no histogram head.
		 */
		torch::Tensor CriticHeadsFromFeatures(
			torch::Tensor valueFeatures,
			torch::Tensor* disagreementSum = nullptr,
			const CriticReadout& readout = {}
		) const;

		/** Sets the observation standardization on every model that reads the observation. */
		void SetInputAffine(const torch::Tensor& affine);

		/** Writes every model to folder, and deletes a leftover SHARED_HEAD.lt when the set has no shared head. */
		void Save(const std::filesystem::path& folder) const;

		/** Throws when folder holds a policy checkpoint whose shared head presence differs from this set. */
		void ValidateCheckpoint(const std::filesystem::path& folder) const;

		/**
		 * Validates folder, then loads the shared head and policy, plus every other model when includeCritic is set.
		 * allowNotExist lets a missing model file pass with a warning instead of failing.
		 * Also warns when the checkpoint trained on standardized observations but its policy holds no scaling for them.
		 */
		void Load(const std::filesystem::path& folder, bool includeCritic = true, bool allowNotExist = false);

	private:
		std::unique_ptr<RocketForge::Model> _sharedHead, _policy, _valueTrunk, _histogram;
		std::vector<std::unique_ptr<RocketForge::Model>> _critics;
		NetworkInferenceSettings _inference;
	};
}
