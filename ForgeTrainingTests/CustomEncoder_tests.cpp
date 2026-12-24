#include "TestSupport.h"
#include "CustomEncoder/GatedRowEncoder.h"

#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentModelConfig.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Core/FrameworkTorch.h>
#include <RocketForgeInference/EntityObs/EntityObs.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RocketForgeInference/Networks/Encoders/EncoderRegistry.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Learner.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>

#include <ATen/Parallel.h>
#include <gtest/gtest.h>
#include <torch/autograd.h>
#include <torch/cuda.h>

using namespace RocketForge;
using ForgeTests::GatedRowEncoderImpl;
using nlohmann::json;
using torch::Tensor;

namespace {
	constexpr int OBS_WIDTH = 7, ACTIONS = 3;
	const std::optional<at::Generator> NO_GENERATOR;

	json GateSettings(int width, int prefix) {
		return {{"width", width}, {"prefix", prefix}};
	}

	CustomEncoderConfig GatedEncoder(int width = 4, int prefix = 2) {
		return {GatedRowEncoderImpl::NAME, GateSettings(width, prefix)};
	}

	ModelConfig EncoderModel(CustomEncoderConfig encoder, std::vector<int> layers = {5}) {
		PartialModelConfig partial;
		partial.customEncoder = std::move(encoder);
		partial.layerSizes = std::move(layers);
		ModelConfig config(partial);
		config.numInputs = OBS_WIDTH;
		config.numOutputs = ACTIONS;
		return config;
	}

	// A network that is its encoder alone, so its output is the encoder's features.
	ModelConfig EncoderOnly(CustomEncoderConfig encoder) {
		ModelConfig config = EncoderModel(std::move(encoder), {});
		config.addOutputLayer = false;
		return config;
	}

	// The gated encoder's features for `rows`, from LibTorch operators on the model's own weights.
	Tensor GatedFeatures(const Model& model, const Tensor& rows) {
		const auto params = model.named_parameters();
		const Tensor projected =
			torch::linear(rows, params["seq.custom_encoder.projection.weight"], params["seq.custom_encoder.projection.bias"]);
		const std::vector<Tensor> halves = projected.chunk(2, -1);
		return torch::silu(halves[0]) * halves[1];
	}

	std::string LoadError(Model& model, const std::filesystem::path& folder) {
		try {
			constexpr bool ALLOW_NOT_EXIST = false;
			model.Load(folder, ALLOW_NOT_EXIST);
		} catch (const std::exception& error) {
			return error.what();
		}

		return "";
	}

	// An encoder with only the required hook: the leading `width` observation features, scaled by one learned weight.
	// It needs no settings, and reads them as a bot might, with calls that throw nlohmann's own errors.
	class ScaledLeadImpl : public torch::nn::Module, public Encoder {
	public:
		static constexpr const char* NAME = "TestScaledLead";
		static constexpr int DEFAULT_WIDTH = 4;

		static EncoderShape Describe(const json& settings) {
			return {.outputWidth = settings.value("width", DEFAULT_WIDTH), .normalizedPrefix = 1};
		}

		explicit ScaledLeadImpl(const EncoderBuild& build) : _width(Describe(build.settings).outputWidth) {
			scale = register_parameter("scale", torch::ones({1}));
		}

		Tensor forward(Tensor rows) { return rows.narrow(1, 0, _width) * scale; }

		Tensor ForwardWithActivations(Tensor rows, std::vector<Tensor>&) override { return forward(std::move(rows)); }

		Tensor scale;

	protected:
		int _width;
	};

	TORCH_MODULE(ScaledLead);

	// ScaledLead with its weight offered for reduced passes, recording how those passes read it.
	class ReducedLeadImpl : public ScaledLeadImpl {
	public:
		static constexpr const char* NAME = "TestReducedLead";

		using ScaledLeadImpl::ScaledLeadImpl;

		std::vector<ReducibleWeight> ReducibleWeights() const override { return {{scale}}; }

		Tensor ForwardReduced(Tensor rows, at::TensorList weights) override {
			++reducedPasses;
			lastCopy = weights[0].detach().clone();
			return rows.narrow(1, 0, _width).to(weights[0].scalar_type()) * weights[0];
		}

		inline static int reducedPasses = 0;
		inline static Tensor lastCopy;
	};

	TORCH_MODULE(ReducedLead);

	// A module that a factory wrongly offers as an encoder.
	struct NotAnEncoderImpl : torch::nn::Module {
		Tensor forward(Tensor rows) { return rows; }
	};

	TORCH_MODULE(NotAnEncoder);

	CustomEncoderConfig LeadEncoder(const char* name, int width = 4) {
		return {name, {{"width", width}}};
	}

	struct TorchThreadRestorer {
		int previous = at::get_num_threads();

		~TorchThreadRestorer() { at::set_num_threads(previous); }
	};
}

REGISTER_ENCODER(ScaledLeadImpl::NAME, ScaledLead)
REGISTER_ENCODER(ReducedLeadImpl::NAME, ReducedLead)

TEST(EncoderRegistry, DescribeReturnsTheShapeTheSettingsBuild) {
	const EncoderShape shape = EncoderRegistry::Describe(GatedRowEncoderImpl::NAME, GateSettings(6, 4));

	EXPECT_EQ(shape.outputWidth, 6);
	EXPECT_EQ(shape.normalizedPrefix, 4);
}

TEST(EncoderRegistry, AnUnknownNameIsRefusedWithTheNamesThisProgramHolds) {
	try {
		EncoderRegistry::Describe("NoSuchEncoder", json::object());
		FAIL() << "Describe returned for an unregistered name";
	} catch (const std::invalid_argument& error) {
		const std::string message = error.what();
		EXPECT_NE(message.find("\"NoSuchEncoder\""), std::string::npos) << message;
		EXPECT_NE(message.find(GatedRowEncoderImpl::NAME), std::string::npos) << message;
	}
}

TEST(EncoderRegistry, SettingsTheEncoderRejectsAreRefused) {
	EXPECT_THROW(EncoderRegistry::Describe(GatedRowEncoderImpl::NAME, {{"width", 6}}), std::invalid_argument);
	EXPECT_THROW(EncoderRegistry::Describe(GatedRowEncoderImpl::NAME, GateSettings(0, 2)), std::invalid_argument);
}

TEST(EncoderRegistry, ASettingOfTheWrongTypeIsRefusedLikeAnyOtherRejectedSetting) {
	EXPECT_THROW(EncoderRegistry::Describe(ScaledLeadImpl::NAME, {{"width", "wide"}}), std::invalid_argument);
}

TEST(EncoderRegistry, BuildRefusesAPrefixWiderThanTheObservation) {
	const json settings = GateSettings(4, OBS_WIDTH + 1);

	EXPECT_THROW(EncoderRegistry::Build(GatedRowEncoderImpl::NAME, {OBS_WIDTH, settings, NO_GENERATOR}), std::invalid_argument);
}

TEST(EncoderRegistry, BuildRefusesAModuleThatIsNotAnEncoder) {
	EncoderRegistry::RegisterOrReplace(
		"TestNotAnEncoder",
		{
			[](const json&) { return EncoderShape{.outputWidth = OBS_WIDTH, .normalizedPrefix = 1}; },
			[](const EncoderBuild&) { return torch::nn::AnyModule(NotAnEncoder()); },
		}
	);
	const json settings = json::object();

	EXPECT_THROW(EncoderRegistry::Build("TestNotAnEncoder", {OBS_WIDTH, settings, NO_GENERATOR}), std::invalid_argument);
}

TEST(EncoderRegistry, BuildRefusesFeaturesOfAnotherWidthThanDescribed) {
	EncoderRegistry::RegisterOrReplace(
		"TestMisdescribedEncoder",
		{
			[](const json&) { return EncoderShape{.outputWidth = 5, .normalizedPrefix = 1}; },
			[](const EncoderBuild& build) { return torch::nn::AnyModule(ScaledLead(build)); },
		}
	);
	const json settings = {{"width", 4}};

	try {
		EncoderRegistry::Build("TestMisdescribedEncoder", {OBS_WIDTH, settings, NO_GENERATOR});
		FAIL() << "Build returned an encoder whose features aren't as wide as it described";
	} catch (const std::invalid_argument& error) {
		EXPECT_NE(std::string(error.what()).find("described 5 features"), std::string::npos) << error.what();
	}
}

TEST(CustomEncoderConfig, RoundTripsThroughJson) {
	const CustomEncoderConfig saved = GatedEncoder(6, 4);
	json j;
	JsonSave(saved, j);
	EXPECT_EQ(j, (json{{"name", GatedRowEncoderImpl::NAME}, {"settings", {{"width", 6}, {"prefix", 4}}}}));

	CustomEncoderConfig loaded;
	EXPECT_TRUE(JsonLoad(j, loaded).empty());
	EXPECT_TRUE(loaded == saved);
}

TEST(CustomEncoderConfig, ANameIsRequiredAndSettingsMustBeAnObject) {
	CustomEncoderConfig unnamed;
	EXPECT_FALSE(JsonLoad(json{{"settings", json::object()}}, unnamed).empty());

	CustomEncoderConfig listed;
	EXPECT_FALSE(JsonLoad(json{{"name", GatedRowEncoderImpl::NAME}, {"settings", json::array({6, 4})}}, listed).empty());
}

TEST(CustomEncoderConfig, IdentityCoversTheNameAndEverySetting) {
	EXPECT_EQ(GatedEncoder(6, 4).Identity(), GatedEncoder(6, 4).Identity());
	EXPECT_NE(GatedEncoder(6, 4).Identity(), GatedEncoder(6, 3).Identity());
	EXPECT_NE(LeadEncoder(ScaledLeadImpl::NAME).Identity(), LeadEncoder(ReducedLeadImpl::NAME).Identity());
}

TEST(CustomEncoderModel, TheEncodersFeaturesFeedTheDenseLayers) {
	Model model(POLICY_MODEL_NAME, EncoderModel(GatedEncoder()), torch::kCPU);
	const Tensor rows = torch::randn({6, OBS_WIDTH});

	std::vector<Tensor> hidden;
	const Tensor logits = model.ForwardWithActivations(rows, hidden);

	// The encoder's own activation, then the one dense layer's.
	ASSERT_EQ(hidden.size(), 2u);
	EXPECT_TRUE(hidden[0].equal(GatedFeatures(model, rows)));
	EXPECT_EQ(hidden[1].size(1), 5);
	EXPECT_EQ(logits.size(1), ACTIONS);
	EXPECT_TRUE(torch::allclose(model.Forward(rows), logits));
}

TEST(CustomEncoderModel, AnEncoderThatOffersNoActivationsGivesItsFeaturesToAnOutputOnlyNetwork) {
	Model model(POLICY_MODEL_NAME, EncoderModel(LeadEncoder(ScaledLeadImpl::NAME), {}), torch::kCPU);
	const Tensor rows = torch::randn({6, OBS_WIDTH});

	std::vector<Tensor> hidden;
	model.ForwardWithActivations(rows, hidden);

	ASSERT_EQ(hidden.size(), 1u);
	EXPECT_TRUE(hidden[0].equal(rows.narrow(1, 0, 4)));
}

TEST(CustomEncoderModel, AGradientThroughTheEncoderCanBeDifferentiated) {
	Model model(POLICY_MODEL_NAME, EncoderModel(GatedEncoder()), torch::kCPU);
	const Tensor weight = model.named_parameters()["seq.custom_encoder.projection.weight"];
	std::vector<Tensor> hidden;
	const Tensor logits = model.ForwardWithActivations(torch::randn({6, OBS_WIDTH}), hidden);

	constexpr bool RETAIN_GRAPH = true, CREATE_GRAPH = true;
	const Tensor gradient = torch::autograd::grad({logits.square().sum()}, {weight}, {}, RETAIN_GRAPH, CREATE_GRAPH)[0];
	const Tensor second = torch::autograd::grad({gradient.square().sum()}, {weight})[0];

	EXPECT_GT(second.abs().sum().item<float>(), 0.f);
}

TEST(CustomEncoderModel, TheEncodersParametersAreInputParameters) {
	Model model(POLICY_MODEL_NAME, EncoderModel(GatedEncoder()), torch::kCPU);
	const std::vector<ModelParameter> parameters = model.Parameters();

	// The projection's weight and bias come first; the dense layer that reads the features is a hidden one.
	ASSERT_GE(parameters.size(), 3u);
	EXPECT_EQ(parameters[0].role, ParameterRole::Input);
	EXPECT_EQ(parameters[1].role, ParameterRole::Input);
	EXPECT_EQ(parameters[2].role, ParameterRole::Hidden);
}

TEST(CustomEncoderModel, ACheckpointRestoresTheEncoder) {
	const ModelConfig config = EncoderModel(GatedEncoder());
	Model saved(POLICY_MODEL_NAME, config, torch::kCPU), loaded(POLICY_MODEL_NAME, config, torch::kCPU);
	const Tensor rows = torch::randn({6, OBS_WIDTH});
	const std::filesystem::path folder = RocketForgeTests::TestTempDir();
	saved.Save(folder);

	EXPECT_EQ(LoadError(loaded, folder), "");
	EXPECT_TRUE(loaded.Forward(rows).equal(saved.Forward(rows)));
	EXPECT_TRUE(saved.MakeClone()->Forward(rows).equal(saved.Forward(rows)));
}

TEST(CustomEncoderModel, ACheckpointOfOtherSettingsOrAnotherNetworkIsRefused) {
	const std::filesystem::path folder = RocketForgeTests::TestTempDir("custom"), denseFolder = RocketForgeTests::TestTempDir("dense");
	Model(POLICY_MODEL_NAME, EncoderModel(GatedEncoder(4, 2)), torch::kCPU).Save(folder);
	ModelConfig denseConfig = EncoderModel(GatedEncoder());
	denseConfig.customEncoder.reset();
	Model(POLICY_MODEL_NAME, denseConfig, torch::kCPU).Save(denseFolder);

	// The prefix changes no tensor's shape, so only the recorded settings tell these two apart.
	Model otherSettings(POLICY_MODEL_NAME, EncoderModel(GatedEncoder(4, 3)), torch::kCPU);
	EXPECT_NE(LoadError(otherSettings, folder).find("Custom encoder checkpoint architecture mismatch"), std::string::npos);

	Model dense(POLICY_MODEL_NAME, denseConfig, torch::kCPU);
	EXPECT_NE(LoadError(dense, folder).find("unexpected layer custom_encoder"), std::string::npos);

	Model custom(POLICY_MODEL_NAME, EncoderModel(GatedEncoder(4, 2)), torch::kCPU);
	EXPECT_NE(LoadError(custom, denseFolder), "");
}

TEST(CustomEncoderModel, AnEncoderThisProgramLacksIsRefusedByName) {
	try {
		Model model(POLICY_MODEL_NAME, EncoderModel(LeadEncoder("NoSuchEncoder")), torch::kCPU);
		FAIL() << "A model was built with an unregistered encoder";
	} catch (const std::invalid_argument& error) {
		EXPECT_NE(std::string(error.what()).find("\"NoSuchEncoder\""), std::string::npos) << error.what();
	}
}

TEST(CustomEncoderModel, AReducedPassReadsCurrentCopiesOfTheWeightsTheEncoderNames) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device cuda("cuda");
	Model model(POLICY_MODEL_NAME, EncoderOnly(LeadEncoder(ReducedLeadImpl::NAME)), cuda);
	const Tensor rows = torch::randn({8, OBS_WIDTH}, cuda), scale = model.named_parameters()["seq.custom_encoder.scale"];
	const int before = ReducedLeadImpl::reducedPasses;
	constexpr bool ENABLE = true;
	AutocastGuard autocast(ENABLE, at::kHalf);
	torch::NoGradGuard noGrad;

	scale.fill_(2.f);
	const Tensor doubled = model.Forward(rows);
	scale.fill_(3.f);
	const Tensor tripled = model.Forward(rows);

	EXPECT_EQ(ReducedLeadImpl::reducedPasses, before + 2);
	EXPECT_EQ(ReducedLeadImpl::lastCopy.scalar_type(), at::kHalf);
	EXPECT_TRUE(doubled.equal(rows.narrow(1, 0, 4).to(at::kHalf) * 2));
	EXPECT_TRUE(tripled.equal(rows.narrow(1, 0, 4).to(at::kHalf) * 3));
}

TEST(CustomEncoderModel, AReducedPassRunsTheForwardOfAnEncoderThatNamesNoWeights) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device cuda("cuda");
	Model model(POLICY_MODEL_NAME, EncoderModel(LeadEncoder(ScaledLeadImpl::NAME)), cuda);
	const Tensor rows = torch::randn({8, OBS_WIDTH}, cuda);
	const Tensor expected = model.Forward(rows).detach();
	constexpr bool ENABLE = true;
	AutocastGuard autocast(ENABLE, at::kHalf);
	torch::NoGradGuard noGrad;

	const Tensor reduced = model.Forward(rows);

	constexpr double RELATIVE_TOLERANCE = 2e-2, ABSOLUTE_TOLERANCE = 2e-2;
	EXPECT_EQ(reduced.scalar_type(), at::kHalf);
	EXPECT_TRUE(torch::allclose(reduced.to(at::kFloat), expected, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE));
}

TEST(CustomEncoderModel, TheGatedEncodersReducedPassMatchesItsForwardUnderAutocast) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device cuda("cuda");
	Model model(POLICY_MODEL_NAME, EncoderOnly(GatedEncoder()), cuda);
	const Tensor rows = torch::randn({32, OBS_WIDTH}, cuda);
	constexpr bool ENABLE = true;
	AutocastGuard autocast(ENABLE, at::kHalf);
	torch::NoGradGuard noGrad;

	const Tensor reduced = model.Forward(rows);
	const Tensor forwarded = model.seq->begin()->forward(rows);

	EXPECT_EQ(reduced.scalar_type(), at::kHalf);
	EXPECT_TRUE(reduced.equal(forwarded));
}

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
TEST(CustomEncoderModel, TheEncodersOwnKernelGivesLibTorchsFeatures) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device cuda("cuda");
	Model model(POLICY_MODEL_NAME, EncoderOnly(GatedEncoder(6, 2)), cuda);
	const Tensor rows = torch::randn({1000, OBS_WIDTH}, cuda);
	const Tensor expected = GatedFeatures(model, rows).detach();
	const int before = GatedRowEncoderImpl::KernelGateCount();
	torch::NoGradGuard noGrad;

	const Tensor features = model.Forward(rows);

	ASSERT_EQ(GatedRowEncoderImpl::KernelGateCount(), before + 1) << "the pass didn't run the kernel";
	EXPECT_TRUE(features.equal(expected)) << "max difference " << (features - expected).abs().max().item<float>();
}

namespace {
	constexpr int KERNEL_ROWS = 1000, KERNEL_WIDTH = 6, KERNEL_PREFIX = 2;

	// What the backward-kernel tests share: an encoder-only network on CUDA, rows that take a gradient, and a weight for each feature.
	struct KernelGradientCase {
		const torch::Device cuda{"cuda"};
		Model model{POLICY_MODEL_NAME, EncoderOnly(GatedEncoder(KERNEL_WIDTH, KERNEL_PREFIX)), cuda};
		const Tensor rows = torch::randn({KERNEL_ROWS, OBS_WIDTH}, cuda).requires_grad_();
		const Tensor weighting = torch::randn({KERNEL_ROWS, KERNEL_WIDTH}, cuda);
		const Tensor weight = model.named_parameters()["seq.custom_encoder.projection.weight"];

		// The encoder's own forward, which runs its kernels.
		Tensor KernelFeatures() { return model.seq->begin()->forward(rows); }

		Tensor Loss(const Tensor& features) const { return (features.to(at::kFloat) * weighting).sum(); }
	};

	struct KernelGradients {
		// For the rows, then the weight.
		std::vector<Tensor> fromKernel, fromLibTorch;
		at::ScalarType featureType;
		int backwardKernelRuns;
	};

	// One backward pass through the encoder's kernels and one through LibTorch's operators, under autocast to `type` if set.
	KernelGradients ComputeKernelGradients(std::optional<at::ScalarType> type) {
		KernelGradientCase kernel;
		AutocastGuard autocast(type.has_value(), type.value_or(at::kHalf));
		const std::vector<Tensor> inputs = {kernel.rows, kernel.weight};
		const std::vector<Tensor> expected = torch::autograd::grad({kernel.Loss(GatedFeatures(kernel.model, kernel.rows))}, inputs);
		const int before = GatedRowEncoderImpl::KernelBackwardCount();

		const Tensor features = kernel.KernelFeatures();
		const std::vector<Tensor> gradients = torch::autograd::grad({kernel.Loss(features)}, inputs);

		return {gradients, expected, features.scalar_type(), GatedRowEncoderImpl::KernelBackwardCount() - before};
	}
}

TEST(CustomEncoderModel, TheEncodersBackwardKernelGivesLibTorchsGradients) {
	ROCKETFORGE_REQUIRE_CUDA();

	struct Case {
		const char* name;
		std::optional<at::ScalarType> autocast;
		double tolerance;
	};

	// The update runs under autocast when a stage trains in FP16 or BF16, and hands the kernel 16-bit tensors.
	const Case cases[] = {{"FP32", std::nullopt, 1e-4}, {"FP16", at::kHalf, 2e-2}, {"BF16", at::kBFloat16, 2e-2}};

	for (const Case& precision : cases) {
		SCOPED_TRACE(precision.name);
		const KernelGradients gradients = ComputeKernelGradients(precision.autocast);

		EXPECT_EQ(gradients.featureType, precision.autocast.value_or(at::kFloat));
		EXPECT_EQ(gradients.backwardKernelRuns, 1) << "the backward pass didn't run the kernel";

		for (size_t i = 0; i < gradients.fromKernel.size(); i++)
			EXPECT_TRUE(torch::allclose(gradients.fromKernel[i], gradients.fromLibTorch[i], precision.tolerance, precision.tolerance))
				<< "input " << i << ": max difference " << (gradients.fromKernel[i] - gradients.fromLibTorch[i]).abs().max().item<float>();
	}
}

TEST(CustomEncoderModel, AGradientThroughTheEncodersKernelCanBeDifferentiated) {
	ROCKETFORGE_REQUIRE_CUDA();
	KernelGradientCase kernel;

	const auto secondDerivative = [&](const Tensor& features) {
		constexpr bool RETAIN_GRAPH = true, CREATE_GRAPH = true;
		const Tensor gradient = torch::autograd::grad({kernel.Loss(features)}, {kernel.rows}, {}, RETAIN_GRAPH, CREATE_GRAPH)[0];
		return torch::autograd::grad({gradient.square().sum()}, {kernel.weight})[0];
	};

	const Tensor expected = secondDerivative(GatedFeatures(kernel.model, kernel.rows));
	const int before = GatedRowEncoderImpl::KernelBackwardCount();

	const Tensor second = secondDerivative(kernel.KernelFeatures());

	constexpr double RELATIVE_TOLERANCE = 1e-4, ABSOLUTE_TOLERANCE = 1e-5;
	EXPECT_EQ(GatedRowEncoderImpl::KernelBackwardCount(), before) << "a gradient that is differentiated can't come from the kernel";
	EXPECT_GT(expected.abs().sum().item<float>(), 0.f);
	EXPECT_TRUE(torch::allclose(second, expected, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE))
		<< "max difference " << (second - expected).abs().max().item<float>();
}
#endif

TEST(CustomEncoderAgent, TheEncoderGoesOnTheSharedHeadWhenThatHasLayers) {
	Agent agent;
	agent.ConfigureCustomEncoder(GatedRowEncoderImpl::NAME, GateSettings(8, 3), {16});

	ASSERT_TRUE(agent.sharedHead.customEncoder.has_value());
	EXPECT_TRUE(*agent.sharedHead.customEncoder == GatedEncoder(8, 3));
	EXPECT_FALSE(agent.policy.HasEncoder());
	EXPECT_FALSE(agent.critic.HasEncoder());

	agent.ConfigureCustomEncoder(GatedRowEncoderImpl::NAME, GateSettings(8, 3));

	EXPECT_FALSE(agent.sharedHead.IsValid());
	ASSERT_TRUE(agent.policy.customEncoder.has_value() && agent.critic.customEncoder.has_value());
	EXPECT_TRUE(*agent.policy.customEncoder == GatedEncoder(8, 3));
	EXPECT_TRUE(*agent.critic.customEncoder == GatedEncoder(8, 3));
}

TEST(CustomEncoderAgent, EachNetworkHelperReplacesTheLastOnesEncoder) {
	Agent agent;
	agent.ConfigureEntityEncoder({.width = 32, .readout = {Entity::SelfToken{}}});
	agent.ConfigureCustomEncoder(GatedRowEncoderImpl::NAME, GateSettings(8, 3));
	EXPECT_FALSE(agent.policy.encoder.has_value());
	EXPECT_FALSE(agent.critic.encoder.has_value());

	agent.ConfigureEntityEncoder({.width = 32, .readout = {Entity::SelfToken{}}});
	EXPECT_FALSE(agent.policy.customEncoder.has_value());
	EXPECT_FALSE(agent.critic.customEncoder.has_value());

	agent.ConfigureCustomEncoder(GatedRowEncoderImpl::NAME, GateSettings(8, 3));
	agent.ConfigureDenseNetwork();
	EXPECT_FALSE(agent.policy.HasEncoder());
	EXPECT_FALSE(agent.critic.HasEncoder());
}

TEST(CustomEncoderAgent, AnEncoderThatCannotBeBuiltIsRefusedWhenItIsConfigured) {
	Agent agent;

	EXPECT_THROW(agent.ConfigureCustomEncoder("NoSuchEncoder", json::object()), std::invalid_argument);
	EXPECT_THROW(agent.ConfigureCustomEncoder(GatedRowEncoderImpl::NAME, {{"width", 8}}), std::invalid_argument);
	EXPECT_THROW(agent.ConfigureCustomEncoder(ScaledLeadImpl::NAME, json::array({8})), std::invalid_argument);
}

TEST(CustomEncoderAgent, EmptyBracesConfigureAnEncoderWithNoSettingsThatASavedSetupRestores) {
	Agent agent;
	agent.ConfigureCustomEncoder(ScaledLeadImpl::NAME, {});

	ASSERT_TRUE(agent.policy.customEncoder.has_value());
	EXPECT_EQ(agent.policy.customEncoder->settings, json::object());
	EXPECT_EQ(agent.policy.customEncoder->Shape().outputWidth, ScaledLeadImpl::DEFAULT_WIDTH);

	const AgentSetupSnapshot saved = CaptureAgentSetupSnapshot(agent);
	const std::optional<AgentSetupSnapshot> restored = AgentSetupSnapshotFromJson(AgentSetupSnapshotToJson(saved));
	ASSERT_TRUE(restored.has_value());
	EXPECT_TRUE(SameAgentSetupSnapshot(saved, *restored));
}

TEST(CustomEncoderAgent, InferenceNetworksStandardizeTheEncodersPrefix) {
	Agent agent;
	agent.ConfigureCustomEncoder(GatedRowEncoderImpl::NAME, GateSettings(8, 3), {16});
	const auto networks = agent.MakeInferenceNetworks(OBS_WIDTH, ACTIONS, torch::kCPU);
	const Tensor rows = torch::randn({6, OBS_WIDTH});
	ASSERT_NE(networks->SharedHead(), nullptr);
	EXPECT_EQ(networks->SharedHead()->config.StandardizedWidth(), 3);

	// Doubling the prefix through the frozen statistics is the same as doubling it in the rows.
	const Tensor affine = torch::stack({torch::zeros({3}), torch::full({3}, 2.f)});
	Tensor doubledRows = rows.clone();
	doubledRows.narrow(1, 0, 3) *= 2;
	const Tensor expected = networks->SharedHead()->Forward(doubledRows);
	networks->SetInputAffine(affine);

	EXPECT_TRUE(torch::allclose(networks->SharedHead()->Forward(rows), expected));

	const std::filesystem::path folder = RocketForgeTests::TestTempDir();
	networks->Save(folder);
	const auto restored = agent.MakeInferenceNetworks(OBS_WIDTH, ACTIONS, torch::kCPU);
	restored->Load(folder);
	EXPECT_TRUE(restored->SharedHead()->Forward(rows).equal(networks->SharedHead()->Forward(rows)));
}

TEST(CustomEncoderAgent, PolicyAndCriticEncodersMustStandardizeTheSamePrefix) {
	NetworkSetConfig config;
	config.policy.customEncoder = GatedEncoder(8, 3);
	config.critic.customEncoder = GatedEncoder(8, 4);
	config.policy.layerSizes = config.critic.layerSizes = {8};
	const NetworkShape shape{.obsSize = OBS_WIDTH, .numActions = ACTIONS, .criticNetworks = 1};

	EXPECT_THROW(NetworkSet(config, shape, torch::kCPU), std::invalid_argument);

	config.critic.customEncoder = GatedEncoder(6, 3);
	EXPECT_NO_THROW(NetworkSet(config, shape, torch::kCPU));
}

TEST(CustomEncoderSnapshot, TheSetupSavesTheNameAndSettingsAndComparesByThem) {
	Agent agent;
	agent.ConfigureCustomEncoder(GatedRowEncoderImpl::NAME, GateSettings(8, 3), {16});
	const AgentSetupSnapshot saved = CaptureAgentSetupSnapshot(agent);
	const json setup = AgentSetupSnapshotToJson(saved);

	EXPECT_EQ(setup.at("shared_head").at("custom_encoder"), (json{{"name", GatedRowEncoderImpl::NAME}, {"settings", GateSettings(8, 3)}}));
	EXPECT_FALSE(setup.at("policy").contains("custom_encoder"));
	EXPECT_EQ(AgentSetupSnapshotToHashJson(saved).at("shared_head").at("custom_encoder"), setup.at("shared_head").at("custom_encoder"));

	const std::optional<AgentSetupSnapshot> restored = AgentSetupSnapshotFromJson(setup);
	ASSERT_TRUE(restored.has_value());
	EXPECT_TRUE(SameAgentSetupSnapshot(saved, *restored));

	Agent applied;
	ApplyAgentSetupSnapshot(applied, *restored);
	ASSERT_TRUE(applied.sharedHead.customEncoder.has_value());
	EXPECT_TRUE(*applied.sharedHead.customEncoder == GatedEncoder(8, 3));

	Agent changed;
	changed.ConfigureCustomEncoder(GatedRowEncoderImpl::NAME, GateSettings(8, 4), {16});
	const std::vector<AgentSetupDiff> diffs = DiffAgentSetupSnapshots(saved, CaptureAgentSetupSnapshot(changed));
	ASSERT_EQ(diffs.size(), 1u);
	EXPECT_NE(diffs[0].field.find("Encoder"), std::string::npos) << diffs[0].field;
}

TEST(CustomEncoderSnapshot, ASetupWithoutACustomEncoderSavesNoKeyForOne) {
	Agent dense, entity;
	entity.ConfigureEntityEncoder({.width = 32, .readout = {Entity::SelfToken{}}});

	for (const Agent* agent : {&dense, &entity}) {
		const json setup = AgentSetupSnapshotToJson(CaptureAgentSetupSnapshot(*agent));

		for (const char* network : {"shared_head", "policy", "critic"})
			EXPECT_FALSE(setup.at(network).contains("custom_encoder")) << network;
	}
}

TEST(CustomEncoderSnapshot, ASavedNetworkWithBothKindsOfEncoderIsRefused) {
	Agent custom, entity;
	custom.ConfigureCustomEncoder(GatedRowEncoderImpl::NAME, GateSettings(8, 3));
	entity.ConfigureEntityEncoder({.width = 32, .readout = {Entity::SelfToken{}}});
	json setup = AgentSetupSnapshotToJson(CaptureAgentSetupSnapshot(custom));
	ASSERT_TRUE(AgentSetupSnapshotFromJson(setup).has_value());

	setup["policy"]["encoder"] = AgentSetupSnapshotToJson(CaptureAgentSetupSnapshot(entity)).at("policy").at("encoder");

	EXPECT_FALSE(AgentSetupSnapshotFromJson(setup).has_value());
}

// The whole path a bot's encoder takes in training: collection, the update, and a checkpoint that a fresh network set loads.
static void TrainWithGatedEncoder(LearnerDeviceType deviceType) {
	constexpr int CAR_SLOTS = 1;
	auto makeEnv = [](int, const RLGC::EnvCreateConfig&) {
		RLGC::EnvCreateResult env{};
		env.arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
		env.arena->AddCar(RocketSim::Team::BLUE);
		env.arena->AddCar(RocketSim::Team::ORANGE);
		env.obsBuilder = new RocketForge::EntityObs(CAR_SLOTS);
		env.actionParser = new RLGC::DefaultAction;
		env.stateSetter = new RLGC::KickoffState;
		env.rewards = {{new RLGC::VelocityPlayerToBallReward, 1.f}};
		return env;
	};

	Agent agent;
	agent.ConfigureCustomEncoder(GatedRowEncoderImpl::NAME, GateSettings(24, EntityObsLayout::CARS_BEGIN), {16});
	agent.policy.layerSizes = agent.critic.layerSizes = {16};

	LearnerConfig config;
	config.compute.deviceType = deviceType;
	config.numGames = 2;
	config.networks.policy = ResolveModelConfig(agent, agent.policy);
	config.networks.critic = ResolveModelConfig(agent, agent.critic);
	config.networks.sharedHead = ResolveModelConfig(agent, agent.sharedHead);
	config.networks.addLayerNorm = agent.addLayerNorm;
	config.rollout.batchSize = config.rollout.timestepsPerIteration = 24;
	config.rollout.microBatchSize = 8;
	config.PPO().epochs = 1;
	config.PPO().useEntropyController.reset();
	config.PPO().useReachability.emplace();
	config.obsStandardization.enabled = true;
	config.sendMetrics = config.skillTracker.enabled = false;
	config.runtime.checkpointFolder = RocketForgeTests::TestTempDir();
	config.runtime.stopAfterIterations = 2;

	int reports = 0;
	config.runtime.onIterationReport = [&](const Report&) { ++reports; };

	// The learner's constructor sets torch's thread count; these tiny batches run on one worker after it.
	TorchThreadRestorer restoreThreads;
	Learner learner(makeEnv, config);
	at::set_num_threads(1);
	const Tensor before = learner.TrainingAlgorithm().Networks().SharedHead()->CopyParams().clone();
	learner.Start();
	ASSERT_EQ(reports, 2);

	NetworkSet& trained = learner.TrainingAlgorithm().Networks();
	EXPECT_FALSE(trained.SharedHead()->CopyParams().equal(before)) << "training left the encoder's weights as they started";
	ASSERT_TRUE(trained.SharedHead()->GetInputAffine().defined());
	EXPECT_EQ(trained.SharedHead()->GetInputAffine().size(1), EntityObsLayout::CARS_BEGIN);

	constexpr bool SAVE_VERSION_SNAPSHOT = false;
	learner.Save(SAVE_VERSION_SNAPSHOT);
	const std::filesystem::path checkpoint = config.runtime.checkpointFolder / std::to_string(learner.TotalTimesteps());
	const int obsWidth = EntityObsLayout::Width(CAR_SLOTS);
	const auto restored = agent.MakeInferenceNetworks(obsWidth, trained.Policy().config.numOutputs, torch::kCPU);
	constexpr bool INCLUDE_CRITIC = false;
	restored->Load(checkpoint, INCLUDE_CRITIC);

	const Tensor rows = torch::randn({4, obsWidth});
	torch::NoGradGuard noGrad;
	const Tensor trainedLogits = trained.Policy().Forward(trained.SharedHead()->Forward(rows.to(trained.Policy().device))).cpu();

	// The restored networks run on the CPU, which rounds differently from a learner on CUDA.
	constexpr double RELATIVE_TOLERANCE = 1e-4, ABSOLUTE_TOLERANCE = 1e-5;
	const Tensor restoredLogits = restored->Policy().Forward(restored->SharedHead()->Forward(rows));
	EXPECT_TRUE(torch::allclose(restoredLogits, trainedLogits, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE));
}

TEST(CustomEncoderLearner, TrainsCollectsAndRestoresACheckpoint) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	TrainWithGatedEncoder(LearnerDeviceType::CPU);
}

TEST(CustomEncoderLearner, CudaTrainingRunsTheEncodersOwnKernels) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	[[maybe_unused]] const int gatesBefore = GatedRowEncoderImpl::KernelGateCount();
	[[maybe_unused]] const int backwardsBefore = GatedRowEncoderImpl::KernelBackwardCount();

	TrainWithGatedEncoder(LearnerDeviceType::GPU_CUDA);

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	EXPECT_GT(GatedRowEncoderImpl::KernelGateCount(), gatesBefore);
	EXPECT_GT(GatedRowEncoderImpl::KernelBackwardCount(), backwardsBefore) << "the update's backward pass didn't run the kernel";
#endif
}
