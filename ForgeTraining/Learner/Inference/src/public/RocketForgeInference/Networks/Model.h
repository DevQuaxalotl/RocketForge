#pragma once
#include <RLGymCPP/Framework.h>
#include <RocketForgeInference/Core/FrameworkTorch.h>

#include <torch/nn/modules/activation.h>
#include <torch/nn/modules/container/sequential.h>

#include "ModelConfig.h"
#include "ModelNames.h"

namespace RocketForge {
	enum class ParameterRole { Input, Hidden, Head };

	struct ModelParameter {
		torch::Tensor tensor;
		ParameterRole role;
	};
}

namespace RocketForge {
	class Encoder;

	/** Appends the activation layer for type to seq; throws on a type that has no layer. */
	void AddActivationFunc(torch::nn::Sequential& seq, ModelActivationType type);

	class Model : public torch::nn::Module {
		struct DenseLayer {
			size_t begin;
			int inputWidth;
			RocketForge::ParameterRole role;
		};

		// FP16 or BF16 copies of the weights for no-grad inference under CUDA autocast.
		struct ReducedWeights {
			at::ScalarType type;
			torch::Device device;
			std::vector<torch::Tensor> sources, copies;

			// Whether each copy is its source's transpose.
			std::vector<bool> transposed;

			// Each dense module's weight and bias indices in copies, or -1 when it has none. The encoder keeps its own order.
			std::vector<std::array<int, 2>> moduleIndices;

			// Module i's tensors are the entries from moduleStarts[i] up to moduleStarts[i + 1].
			std::vector<size_t> moduleStarts;
		};

		torch::Tensor _inputAffine;
		std::vector<DenseLayer> _denseLayers;

		// The first module's encoder interface, when the network has an encoder of either kind.
		Encoder* _encoder = nullptr;

		// Captured graphs of either type write to these copies, so using one type must not free the other's.
		std::shared_ptr<const ReducedWeights> _halfWeights, _bfloatWeights;
		const DenseLayer& FirstHeadLayer(int headDepth) const;

		/** Whether module `index` is the projection of a dense layer that normalizes and gates its output. */
		bool StartsNormalizedGate(size_t index) const;

		/** Callers that differentiate a gradient turn `allowFused` off, because a fused layer rebuilds its graph for that. */
		torch::Tensor ForwardRange(torch::Tensor input, size_t begin, size_t end, bool allowFused = true);
		std::shared_ptr<const ReducedWeights> RefreshReducedWeights(const torch::Tensor& input, size_t begin, size_t end);

	public:
		std::string modelName;
		torch::Device device;
		torch::nn::Sequential seq;
		ModelConfig config;

		Model() : config(PartialModelConfig{}), device({}) {} // Uninitialized init

		/** Throws when config is invalid, or names a custom encoder this program can't build. */
		Model(std::string modelName, ModelConfig config, torch::Device device);

		/** As above, drawing the initial weights from generator when one is given instead of the global generator. */
		Model(std::string modelName, ModelConfig config, torch::Device device, const std::optional<at::Generator>& generator);

		virtual torch::Tensor Forward(torch::Tensor input);

		/** Returns every parameter tagged with its role: observation input, hidden layer, or output head. */
		virtual std::vector<RocketForge::ModelParameter> Parameters() const;

		/**
		 * Depth counts trailing dense projections.
		 * Each projection includes its normalization and activation.
		 * A depth outside 1 to DenseLayerCount() throws.
		 */
		virtual torch::Tensor ForwardTrunk(torch::Tensor input, int headDepth = 1);

		/** Runs the trailing headDepth projections on the output of ForwardTrunk with the same depth. */
		virtual torch::Tensor ForwardHead(torch::Tensor trunk, int headDepth = 1);

		/** Returns the parameters of the trailing headDepth projections. */
		virtual std::vector<torch::Tensor> HeadParameters(int headDepth = 1) const;

		/** Returns the width of the trunk output that ForwardHead takes at this depth. */
		virtual int TrunkWidth(int headDepth = 1) const;

		/** Captures connected activations after gating for channel ablations during training. */
		torch::Tensor ForwardWithActivations(torch::Tensor input, std::vector<torch::Tensor>& activations);

		int DenseLayerCount() const { return static_cast<int>(_denseLayers.size()); }

		/** Optional [offset, scale] for the first StandardizedWidth() inputs, frozen for each PPO rollout and saved with the model. */
		const torch::Tensor& GetInputAffine() const { return _inputAffine; }

		/** Sets the transform, which must be [2, StandardizedWidth()], or clears it with an undefined tensor. */
		void SetInputAffine(const torch::Tensor& affine);

		/** Returns rows with affine applied to their leading columns, or rows unchanged when affine is undefined. */
		static torch::Tensor ApplyInputAffine(torch::Tensor rows, const torch::Tensor& affine);

		std::filesystem::path GetSuffixedSavePath(std::filesystem::path folder, std::string suffix) const {
			std::string filename = modelName + suffix;
			for (char& c : filename)
				c = toupper(c);
			filename += ".lt";
			return folder / filename;
		}

		std::filesystem::path GetSavePath(std::filesystem::path folder) const {
			return GetSuffixedSavePath(folder, "");
		}

		virtual void Save(std::filesystem::path folder);
		virtual void Load(std::filesystem::path folder, bool allowNotExist);

		/** A flat CPU copy of every parameter, detached from autograd. */
		virtual torch::Tensor CopyParams() const;

		// NOTE: Resets parameters
		std::unique_ptr<Model> MakeEmptyClone() const { return std::make_unique<Model>(modelName, config, device); }

		/** Copies weights and the frozen input normalization between identically shaped models. */
		void CopyWeightsFrom(const Model& source) {
			RG_NO_GRAD;
			auto fromParams = source.parameters();
			auto toParams = parameters();
			RG_ASSERT(toParams.size() == fromParams.size());
			for (size_t i = 0; i < toParams.size(); ++i)
				toParams[i].copy_(fromParams[i], true);

			SetInputAffine(source.GetInputAffine());
		}

		virtual std::unique_ptr<Model> MakeClone() const {
			auto clone = MakeEmptyClone();
			clone->CopyWeightsFrom(*this);
			return clone;
		}

		uint64_t GetParamCount() {
			uint64_t total = 0;
			for (auto& param : this->parameters()) {
				if (!param.requires_grad())
					continue;
				total += param.numel();
			}

			return total;
		}

		// NOTE: Releases any cached CUDA graphs captured from this model.
		virtual ~Model();
	};
}
