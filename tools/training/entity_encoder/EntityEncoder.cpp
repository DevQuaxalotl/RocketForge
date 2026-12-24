#include "EntityEncoder.h"
#include <RocketForgeInference/Networks/Model.h>
#include <iostream>

void EncoderExamples::RunPolicy(const char* name, const RocketForge::PartialModelConfig& policy, int observationWidth, int carCount) {
	RocketForge::ModelConfig config(policy);
	config.numInputs = observationWidth;
	config.numOutputs = 90;
	RocketForge::Model model("policy", config, torch::kCPU);
	auto rows = torch::randn({2, observationWidth});
	rows.slice(1, observationWidth - carCount).fill_(1);
	rows[1].slice(0, observationWidth - carCount).zero_();
	auto logits = model.Forward(rows);
	logits.square().mean().backward();
	TORCH_CHECK(logits.isfinite().all().item<bool>(), "Non-finite policy output");
	for (const auto& parameter : model.parameters())
		TORCH_CHECK(parameter.grad().defined() && parameter.grad().isfinite().all().item<bool>(), "Invalid policy gradient");
	std::cout << name << ": " << config.encoder->layers.steps.size() << " token operations, " << config.layerSizes.size()
			  << " dense hidden layers, " << model.GetParamCount() << " parameters, logits " << logits.sizes() << '\n';
}
