#include "EntityEncoder.h"
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>

using namespace RocketForge;
using namespace RocketForge::Entity;
using enum Tokens;

PartialModelConfig EncoderExamples::TransformerPolicy() {
	const auto read = [](Tokens memory) -> Block {
		const LayerOptions preNorm{.affine = false};
		return {
			CrossAttention{Self, memory, 10, KeyNorm::PerHead, Gate::DoubleSigmoid, preNorm},
			FeedForward{Self, 1280, ModelActivationType::SWIGLU, preNorm},
		};
	};

	// The token groups stay paired by kind on each line.
	// clang-format off
	PartialModelConfig policy;
	policy.encoder = EncoderPlan{
		.input = {
			.groups = {
				{GroupKind::Self, 1, 108}, {GroupKind::Ball, 1, 66},
				{GroupKind::Cars, 2, 100}, {GroupKind::Cars, 3, 100},
				{GroupKind::Pads, 6, 9}, {GroupKind::Pads, 1, 75}, {GroupKind::Pads, 1, 65},
			},
			.embeddingHidden = 320,
		},
		.width = 320,
		.layers = {
			Repeat(3, {Repeat(2, read(InputEntitiesAndPads)), Repeat(4, read(InputEntities))}),
			Normalize{Self, false},
		},
		.readout = {SelfToken{}},
	};

	// clang-format on

	policy.layerSizes = {320};
	policy.activationType = ModelActivationType::RELU;
	policy.denseNormAffine = false;
	return policy;
}

PartialModelConfig EncoderExamples::AttentionPoolingPolicy() {
	PartialModelConfig policy;
	policy.encoder = EncoderPlan{
		.width = 192,
		.readout = {AttentionPool{All, 6}},
	};
	policy.layerSizes = {256, 256, 256, 256};
	policy.activationType = ModelActivationType::SWIGLU;
	return policy;
}

int main() {
	using namespace EncoderExamples;
	const auto transformer = TransformerPolicy();
	int packedWidth = 0, carCount = 0;

	for (const auto& group : transformer.encoder->input.groups) {
		packedWidth += group.count * group.features;
		if (group.kind == GroupKind::Cars)
			carCount += group.count;
	}

	RunPolicy("18-block transformer", transformer, packedWidth + carCount, carCount);

	const int stockWidth = RocketForge::EntityObsLayout::Width(3);
	RunPolicy("Attention pooling", AttentionPoolingPolicy(), stockWidth, RocketForge::EntityObsLayout::CarSlots(stockWidth));
}
