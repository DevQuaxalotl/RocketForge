#include "TestSupport.h"
#include <RocketForgeInference/Networks/NetworkSet.h>

#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Networks/ModelNames.h>
#include <RocketForgeInference/Networks/Model.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <gtest/gtest.h>
#include <torch/autograd.h>
#include <torch/cuda.h>

using namespace RocketForge;
namespace Layout = RocketForge::EntityObsLayout;

namespace {
	ModelConfig Config(bool attention = false) {
		ModelConfig config(PartialModelConfig{});
		config.numInputs = attention ? Layout::Width(1) : 8;
		config.numOutputs = 3;
		config.layerSizes = {7, 5};
		config.activationType = ModelActivationType::SWIGLU;

		if (attention) {
			using namespace RocketForge::Entity;
			config.encoder =
				EncoderPlan{.width = 12, .layers = {CrossAttention{Tokens::Self, Tokens::Field, 2}, FeedForward{Tokens::Self, 9}}};
		}
		return config;
	}
}

TEST(ModelNames, RetainCheckpointStemsAndNumbering) {
	EXPECT_STREQ(POLICY_MODEL_NAME, "policy");
	EXPECT_STREQ(SHARED_HEAD_MODEL_NAME, "shared_head");
	EXPECT_STREQ(VALUE_TRUNK_MODEL_NAME, "critic_trunk");
	EXPECT_STREQ(GOAL_CRITIC_MODEL_NAME, "goal_critic");
	EXPECT_STREQ(AUX_CRITIC_MODEL_NAME, "aux_critic");
	EXPECT_STREQ(HISTOGRAM_MODEL_NAME, "hlg");
	EXPECT_STREQ(REACH_PHI_MODEL_NAME, "reach_phi");
	EXPECT_STREQ(REACH_PSI_BALL_MODEL_NAME, "reach_psi_ball");
	EXPECT_STREQ(REACH_PSI_CAR_MODEL_NAME, "reach_psi_car");
	EXPECT_STREQ(REACH_PSI_CARSTATE_MODEL_NAME, "reach_psi_carstate");

	EXPECT_STREQ(CRITIC_MODEL_NAME, "critic");
	EXPECT_EQ(CriticNetworkName(0), "critic");
	EXPECT_EQ(CriticNetworkName(1), "critic2");
	EXPECT_EQ(CriticNetworkName(2), "critic3");
}

TEST(ModelParameters, RolesFollowTheInputSourceAndRegisteredTensorOrder) {
	for (bool attention : {false, true}) {
		for (bool rawInput : {false, true}) {
			// An entity encoder always reads the raw observation.
			if (attention && !rawInput)
				continue;

			for (bool output : {false, true}) {
				ModelConfig config = Config(attention);
				config.readsObservation = rawInput;
				config.addOutputLayer = output;

				Model model(POLICY_MODEL_NAME, config, torch::kCPU);
				auto tagged = model.Parameters();
				auto registered = model.parameters();

				std::vector<ParameterRole> expected;
				if (attention)
					expected.resize(model.seq[0]->parameters().size(), ParameterRole::Input);

				// Each packed projection and its LayerNorm add a weight and a bias.
				expected.insert(expected.end(), 4, rawInput && !attention ? ParameterRole::Input : ParameterRole::Hidden);
				expected.insert(expected.end(), 4, ParameterRole::Hidden);
				if (output)
					expected.insert(expected.end(), 2, ParameterRole::Head);

				ASSERT_EQ(tagged.size(), registered.size());
				ASSERT_EQ(tagged.size(), expected.size());

				for (size_t i = 0; i < tagged.size(); ++i) {
					EXPECT_TRUE(tagged[i].tensor.is_same(registered[i])) << i;
					EXPECT_EQ(tagged[i].role, expected[i]) << i;
				}
			}
		}
	}
}

TEST(ModelHeadDepth, PackedSwiGLUSplitsMatchFullForwardExactly) {
	torch::NoGradGuard guard;

	for (bool attention : {false, true}) {
		for (bool layerNorm : {false, true}) {
			for (bool output : {false, true}) {
				SCOPED_TRACE(testing::Message() << "attention=" << attention << " layerNorm=" << layerNorm << " output=" << output);
				ModelConfig config = Config(attention);
				config.addLayerNorm = layerNorm;
				config.addOutputLayer = output;

				Model model(POLICY_MODEL_NAME, config, torch::kCPU);
				torch::Tensor rows = torch::randn({4, config.numInputs});
				if (attention)
					model.SetInputAffine(torch::stack({torch::ones({Layout::CARS_BEGIN}), torch::full({Layout::CARS_BEGIN}, 2.f)}));

				torch::Tensor logits = model.Forward(rows);
				std::vector<torch::Tensor> activations;
				torch::Tensor tapped = model.ForwardWithActivations(rows, activations);
				ASSERT_EQ(activations.size(), attention ? 3 : 2);

				// Fisher's attention tap uses an unfused attention kernel for second derivatives.
				EXPECT_TRUE(torch::allclose(tapped, logits, 1e-5, 1e-6));

				for (int depth : {1, 2}) {
					SCOPED_TRACE(depth);
					const int densePrefix = 2 + int(output) - depth;
					const int width =
						densePrefix == 0 ? (attention ? config.encoder->width : config.numInputs) : config.layerSizes[densePrefix - 1];

					torch::Tensor trunk = model.ForwardTrunk(rows, depth);
					EXPECT_EQ(model.TrunkWidth(depth), width);
					ASSERT_EQ(trunk.size(1), width);
					EXPECT_TRUE(model.ForwardHead(trunk, depth).equal(logits));

					if (densePrefix > 0)
						EXPECT_TRUE(torch::allclose(trunk, activations[int(attention) + densePrefix - 1], 1e-5, 1e-6));

					const size_t first = int(attention) + densePrefix * (layerNorm ? 3 : 2);
					auto head = model.HeadParameters(depth);
					size_t count = 0;

					for (size_t i = first; i < model.seq->size(); ++i) {
						for (const torch::Tensor& parameter : model.seq[i]->parameters()) {
							ASSERT_LT(count, head.size());
							EXPECT_TRUE(parameter.is_same(head[count++]));
						}
					}

					EXPECT_EQ(head.size(), count);
				}
			}
		}
	}
}

TEST(ModelHeadDepth, PackedSwiGLUSplitsMatchFullForwardExactlyOnCuda) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard guard;

	for (bool attention : {false, true}) {
		ModelConfig config = Config(attention);
		torch::Tensor rows = torch::randn({4, config.numInputs}).cuda();
		Model model(POLICY_MODEL_NAME, config, rows.device());
		torch::Tensor expected = model.Forward(rows);
		for (int depth : {1, 2})
			EXPECT_TRUE(model.ForwardHead(model.ForwardTrunk(rows, depth), depth).equal(expected)) << depth;
	}
}

TEST(ModelHeadDepth, OutputOnlyUsesTheWholeEncoderAndRejectsDeeperHeads) {
	for (bool attention : {false, true}) {
		ModelConfig config = Config(attention);
		config.layerSizes.clear();
		Model model("output_only", config, torch::kCPU);
		torch::Tensor rows = torch::randn({3, config.numInputs});
		EXPECT_EQ(model.TrunkWidth(), attention ? config.encoder->width : config.numInputs);
		EXPECT_TRUE(model.ForwardHead(model.ForwardTrunk(rows)).equal(model.Forward(rows)));
		ASSERT_EQ(model.HeadParameters().size(), 2);
		EXPECT_EQ(model.Parameters().back().role, ParameterRole::Head);

		for (int badDepth : {0, 2}) {
			EXPECT_THROW(model.ForwardTrunk(rows, badDepth), std::exception);
			EXPECT_THROW(model.ForwardHead(rows, badDepth), std::exception);
			EXPECT_THROW(model.HeadParameters(badDepth), std::exception);

			try {
				model.TrunkWidth(badDepth);
				FAIL() << "Accepted head depth " << badDepth;
			} catch (const std::exception& error) {
				EXPECT_NE(std::string(error.what()).find("output_only"), std::string::npos);
			}
		}
	}
}

TEST(ModelHeadDepth, PackedSwiGLUSplitsPreserveInputAndParameterGradients) {
	for (bool attention : {false, true}) {
		ModelConfig config = Config(attention);
		Model model(POLICY_MODEL_NAME, config, torch::kCPU);
		torch::Tensor rows = torch::randn({3, config.numInputs}).requires_grad_(true);
		auto inputs = model.parameters();
		inputs.push_back(rows);
		const auto expected = torch::autograd::grad({model.Forward(rows).square().sum()}, inputs);

		for (int depth : {1, 2}) {
			torch::Tensor logits = model.ForwardHead(model.ForwardTrunk(rows, depth), depth);
			const auto gradients = torch::autograd::grad({logits.square().sum()}, inputs);
			ASSERT_EQ(gradients.size(), expected.size());
			for (size_t i = 0; i < expected.size(); ++i)
				EXPECT_TRUE(gradients[i].equal(expected[i])) << "depth=" << depth << " parameter=" << i;
		}
	}
}

TEST(ModelParameters, FactoryDistinguishesRawObservationsFromSharedAndValueFeatures) {
	for (bool shared : {false, true}) {
		for (bool valueTrunk : {false, true}) {
			PartialModelConfig sharedConfig;
			sharedConfig.addOutputLayer = false;
			if (shared)
				sharedConfig.layerSizes = {9};

			PartialModelConfig critic;
			if (valueTrunk)
				critic.layerSizes = {7, 5};

			std::unique_ptr<Model> goalHead;
			RocketForge::NetworkSet models(
				{.policy = Config(), .critic = critic, .sharedHead = sharedConfig},
				{8, 3, 1, 2, /*valueTrunk=*/true, 5},
				torch::kCPU,
				&goalHead
			);

			EXPECT_EQ(models.Policy().Parameters().front().role, shared ? ParameterRole::Hidden : ParameterRole::Input);
			if (shared)
				EXPECT_EQ(models.SharedHead()->Parameters().front().role, ParameterRole::Input);
			if (valueTrunk)
				EXPECT_EQ(models.ValueTrunk()->Parameters().front().role, shared ? ParameterRole::Hidden : ParameterRole::Input);

			for (const auto& name : {CriticNetworkName(0), CriticNetworkName(1), std::string(HISTOGRAM_MODEL_NAME)}) {
				EXPECT_EQ(models.Find(name)->config.readsObservation, !valueTrunk && !shared);
				EXPECT_EQ(models.Find(name)->Parameters().front().role, valueTrunk ? ParameterRole::Hidden : ParameterRole::Head);
			}

			EXPECT_EQ(goalHead->config.readsObservation, !valueTrunk);
		}
	}
}
