#pragma once

#include "BigPadToken.h"
#include <RocketForgeInference/Networks/Encoders/Encoder.h>
#include <RocketForgeInference/Networks/Layers/FusedEncoderLayers.h>
#include <RocketForgeInference/Networks/ModelConfig.h>
#include <torch/nn/cloneable.h>
#include <torch/nn/modules/linear.h>
#include <torch/nn/modules/normalization.h>
#include <optional>

namespace RocketForge {
	/** Builds an encoder plan's token embeddings, layers and readouts over packed entity observation rows. */
	class EntityEncoderImpl : public torch::nn::Cloneable<EntityEncoderImpl>, public Encoder {
	public:
		/** Throws std::invalid_argument for an invalid plan, and c10::Error when its packed groups don't add up to `obsWidth`. */
		EntityEncoderImpl(
			int obsWidth,
			const Entity::EncoderPlan& plan,
			const std::optional<at::Generator>& generator,
			RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR
		);

		void reset() override;
		torch::Tensor forward(torch::Tensor rows);

		/**
		 * Like forward, also appending each feed-forward activation to `hidden` when it isn't null.
		 * A non-null `hidden` also selects the attention path that supports second derivatives.
		 */
		torch::Tensor ForwardWithActivations(torch::Tensor rows, std::vector<torch::Tensor>* hidden);

		torch::Tensor ForwardWithActivations(torch::Tensor rows, std::vector<torch::Tensor>& hidden) override {
			return ForwardWithActivations(std::move(rows), &hidden);
		}

		/** The projection weights of the layers that run as fused kernels; a transposed one is a copy of its source's transpose. */
		std::vector<ReducibleWeight> ReducibleWeights() const override;

		/** Like forward, for a no-grad pass whose weights were already converted. */
		torch::Tensor ForwardReduced(torch::Tensor rows, at::TensorList weights) override;

		void save(torch::serialize::OutputArchive& archive) const override;

		/** Rejects an archive saved by a plan with a different layout before reading any parameter. */
		void load(torch::serialize::InputArchive& archive) override;

	private:
		struct Embedding {
			Entity::TokenGroup group;
			torch::nn::Linear first{nullptr}, second{nullptr};
		};

		struct Attention {
			int heads = 0;
			torch::nn::Linear query{nullptr}, keyValue{nullptr}, output{nullptr}, gate{nullptr};
			torch::nn::LayerNorm keyNorm{nullptr};

			/**
			 * Reads `memory` for each `input` token through the output projection.
			 * When `outputBias` isn't null and the output projection can defer its bias,
			 * the result leaves the bias out and `outputBias` receives it.
			 */
			torch::Tensor Read(
				const torch::Tensor& input,
				const torch::Tensor& memory,
				const torch::Tensor& present,
				bool higherDerivatives,
				torch::Tensor* outputBias = nullptr
			);
		};

		struct Step {
			Entity::Layer spec;
			Attention attention;
			torch::nn::LayerNorm norm{nullptr};
			torch::nn::Linear up{nullptr}, down{nullptr};

			// Where the step's weights start in ReducibleWeights.
			size_t firstReducible = 0;
		};

		struct Pool {
			Entity::Readout spec;
			Attention attention;
			torch::Tensor seed;
		};

		void Build(const std::optional<at::Generator>& generator);
		torch::Tensor Select(const torch::Tensor& tokens, Entity::Tokens group) const;
		torch::Tensor Replace(const torch::Tensor& tokens, Entity::Tokens group, torch::Tensor update) const;
		torch::Tensor PoolTokens(Pool& pool, const torch::Tensor& tokens, const torch::Tensor& present, bool higherDerivatives);

		/** Whether fused kernels can run the whole step on tokens like these. */
		bool RunsFused(const Step& step, const torch::Tensor& tokens) const;

		/** Whether fused kernels exist for what the step computes. */
		static bool HasFusedKernels(const Entity::Layer& spec);

		struct FixedMemories {
			// The memory of each fused step that reads the input embeddings, which such steps share. Other steps' entries are empty.
			std::vector<FusedLayers::SharedMemory> steps;

			// The Self token to use with them, when one of them covers every embedding.
			torch::Tensor self;
		};

		/**
		 * Each embedding group's [rows, tokens, features] features, read from the rows or, for pad tokens, computed from them.
		 * Absent cars aren't masked yet.
		 */
		std::vector<torch::Tensor> GroupFeatures(const torch::Tensor& rows) const;

		/**
		 * The embeddings from one kernel, when it can make them and the layers only need them as a memory for fused reads.
		 * Such a pass has no table of tokens.
		 */
		std::optional<FusedLayers::EmbeddedTokens> EmbedFused(const torch::Tensor& rows) const;

		/** Whether every layer updates only the Self token from memories that no layer changes, and that token is the output. */
		bool RefinesOnlySelf() const;

		FixedMemories ShareFixedMemory(const std::vector<torch::Tensor>& embeddings, const std::vector<bool>& fused) const;

		torch::Tensor RunFused(
			const Step& step,
			const torch::Tensor& target,
			const torch::Tensor& tokens,
			const torch::Tensor& present,
			FusedLayers::SharedMemory memory,
			at::TensorList reduced
		) const;

		torch::Tensor Run(torch::Tensor rows, std::vector<torch::Tensor>* hidden, at::TensorList reduced);

		std::string LayoutIdentity() const;

		int _obsWidth, _entityCount = 0, _carCount = 0;
		RocketSim::GameMode _gameMode = RocketSim::GameMode::SOCCAR;
		Entity::EncoderPlan _plan;
		std::vector<Embedding> _embeddings;
		std::vector<Step> _steps;
		std::vector<Pool> _pools;
		torch::Tensor _padPositions;
		std::optional<BigPadToken> _bigPadToken;
	};

	TORCH_MODULE(EntityEncoder);
}
