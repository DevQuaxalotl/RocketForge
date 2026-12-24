#pragma once

#include <RocketForgeInference/Core/Framework.h>
#include <RocketForgeInference/Networks/ModelActivationType.h>

namespace RocketForge::Entity {
	/** Self is the controlled car. Field is the ball and other cars. Input groups are frozen cross-attention memory. */
	enum class Tokens { Self, Field, All, InputEntities, InputEntitiesAndPads };
	enum class Norm { Pre, Post, None };
	enum class KeyNorm { None, PerHead };
	enum class Gate { None, DoubleSigmoid };
	enum class GroupKind { Self, Ball, Cars, Pads };

	struct TokenGroup {
		GroupKind kind{};
		int count = 1, features = 0;
		bool operator==(const TokenGroup&) const = default;
		void Serialize(JsonArchive& ar);
	};

	struct TokenInput {
		/** Empty selects EntityObs v1. Custom rows pack groups in order, followed by one presence bit per car. */
		std::vector<TokenGroup> groups;

		/** A positive width adds a ReLU hidden layer to each group's embedding. */
		int embeddingHidden = 0;

		/** EntityObs v1 only: a token for each boost pad, holding its value and field position, instead of the values in the car's token. */
		bool boostPadTokens = false;

		/**
		 * EntityObs v1 only, and not with boostPadTokens: one token of the big pads, built from the car's pad values and pose.
		 * It holds each big pad's value, position in the car's frame and distance, in a fixed order; the small pads are left out.
		 * One token keeps a 3v3 read of the entities and the pads to eight tokens, which the fused read holds in registers.
		 * The car's position and rotation must reach the encoder unstandardized.
		 */
		bool bigPadTokens = false;

		/** Whether the pads have tokens of their own instead of riding in the controlled car's token. */
		bool SeparatesPads() const { return boostPadTokens || bigPadTokens; }

		bool operator==(const TokenInput&) const = default;
		void Serialize(JsonArchive& ar);
	};

	struct LayerOptions {
		Norm norm = Norm::Pre;
		bool residual = true;
		bool affine = true;
		bool operator==(const LayerOptions&) const = default;
	};

	struct SelfAttention {
		Tokens tokens;
		int heads;
		LayerOptions options{};
	};

	struct CrossAttention {
		Tokens query, memory;
		int heads;
		KeyNorm keyNorm = KeyNorm::None;
		Gate gate = Gate::None;
		LayerOptions options{};
	};

	struct FeedForward {
		Tokens tokens;
		int hidden;
		ModelActivationType activation = ModelActivationType::SWIGLU;
		LayerOptions options{};
	};

	struct Normalize {
		Tokens tokens;
		bool affine = true;
	};

	struct TransformerBlock {
		Tokens tokens;
		int heads, hidden;
		ModelActivationType activation = ModelActivationType::SWIGLU;
		LayerOptions options{};
	};

	/** Only primitive operations enter snapshots and checkpoints, so equivalent shorthand has the same identity. */
	struct Layer {
		enum class Kind { SelfAttention, CrossAttention, FeedForward, Normalize };
		Kind kind{};
		Tokens target = Tokens::All, memory = Tokens::All;
		int heads = 1, hidden = 0;
		ModelActivationType activation = ModelActivationType::SWIGLU;
		KeyNorm keyNorm = KeyNorm::None;
		Gate gate = Gate::None;
		LayerOptions options{};
		bool operator==(const Layer&) const = default;
		void Serialize(JsonArchive& ar);
	};

	struct Block {
		std::vector<Layer> steps;
		Block() = default;
		Block(SelfAttention op);
		Block(CrossAttention op);
		Block(FeedForward op);
		Block(Normalize op);
		Block(TransformerBlock op);
		Block(std::initializer_list<Block> blocks);
		bool operator==(const Block&) const = default;
	};

	/** Concatenates `count` copies of the block's steps; throws std::invalid_argument for a negative count. */
	Block Repeat(int count, const Block& block);

	struct SelfToken {};

	struct MeanPool {
		Tokens tokens;
	};

	struct MinPool {
		Tokens tokens;
	};

	struct MaxPool {
		Tokens tokens;
	};

	struct SumPool {
		Tokens tokens;
	};

	struct AttentionPool {
		Tokens tokens;
		int heads;
	};

	struct Readout {
		enum class Kind { Self, Mean, Min, Max, Sum, Attention };
		Kind kind = Kind::Self;
		Tokens tokens = Tokens::Self;
		int heads = 1;
		Readout() = default;

		Readout(SelfToken) {}

		Readout(MeanPool op) : kind(Kind::Mean), tokens(op.tokens) {}

		Readout(MinPool op) : kind(Kind::Min), tokens(op.tokens) {}

		Readout(MaxPool op) : kind(Kind::Max), tokens(op.tokens) {}

		Readout(SumPool op) : kind(Kind::Sum), tokens(op.tokens) {}

		Readout(AttentionPool op) : kind(Kind::Attention), tokens(op.tokens), heads(op.heads) {}

		bool operator==(const Readout&) const = default;
		void Serialize(JsonArchive& ar);
	};

	/** Layers update token embeddings in order. Readouts concatenate their results before the dense head. */
	struct EncoderPlan {
		TokenInput input;
		int width = 192;
		Block layers;
		std::vector<Readout> readout{SelfToken{}};

		bool operator==(const EncoderPlan&) const = default;

		/** Throws std::invalid_argument when the widths, heads, token groups or layer targets can't build an encoder. */
		void Validate() const;

		/** The width times the readout count; throws std::invalid_argument when that isn't a positive int. */
		int OutputWidth() const;

		/** The leading observation features that are standardized: the controlled car's and the ball's. */
		int NormalizedPrefix() const;

		void Serialize(JsonArchive& ar);

		/** The saved JSON of the plan, which feeds setup hashes and compatibility checks. */
		std::string Identity() const;
	};
}
