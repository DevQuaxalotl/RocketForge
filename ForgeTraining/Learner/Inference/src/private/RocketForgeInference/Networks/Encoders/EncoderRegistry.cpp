#include <RocketForgeInference/Networks/Encoders/EncoderRegistry.h>

#include <c10/util/StringUtil.h>
#include <torch/utils.h>

using namespace RocketForge;
using nlohmann::json;

EncoderShape RocketForge::EncoderRegistry::Describe(const std::string& name, const json& settings) {
	const EncoderFactory& factory = Require(name);
	EncoderShape shape;

	// A setting that is missing or of the wrong type is a rejected setting, however the encoder read it.
	try {
		shape = factory.describe(settings);
	} catch (const json::exception& error) {
		throw std::invalid_argument("Encoder \"" + name + "\" can't read its settings: " + error.what());
	}

	if (shape.outputWidth <= 0 || shape.normalizedPrefix <= 0)
		throw std::invalid_argument("Encoder \"" + name + "\" must describe a positive output width and normalized prefix");

	return shape;
}

torch::nn::AnyModule RocketForge::EncoderRegistry::Build(const std::string& name, const EncoderBuild& build) {
	const EncoderShape shape = Describe(name, build.settings);
	if (shape.normalizedPrefix > build.obsWidth)
		throw std::invalid_argument("Encoder \"" + name + "\" standardizes more features than the observation holds");

	torch::nn::AnyModule module = Require(name).build(build);
	if (!dynamic_cast<Encoder*>(module.ptr().get()))
		throw std::invalid_argument("Encoder \"" + name + "\" must derive from RocketForge::Encoder");

	// One row through the new module names a wrong width here, instead of as a shape error in the layer that reads the features.
	torch::NoGradGuard noGrad;
	const torch::Tensor features = module.forward(torch::zeros({1, build.obsWidth}));
	if (features.dim() != 2 || features.size(0) != 1 || features.size(1) != shape.outputWidth)
		throw std::invalid_argument(
			"Encoder \"" + name + "\" described " + std::to_string(shape.outputWidth) +
			" features for each row but returned a tensor of sizes " + c10::str(features.sizes())
		);

	return module;
}
