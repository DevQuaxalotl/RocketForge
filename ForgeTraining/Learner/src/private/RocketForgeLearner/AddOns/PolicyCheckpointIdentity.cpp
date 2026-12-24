#include "PolicyCheckpointIdentity.h"

#include <RocketForgeInference/Networks/ModelNames.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <nlohmann/json.hpp>

namespace RocketForge {
	std::string PolicyCheckpointIdentity(const PPOLearner& ppo) {
		nlohmann::json identity = nlohmann::json::array();

		for (const char* name : {SHARED_HEAD_MODEL_NAME, POLICY_MODEL_NAME}) {
			const Model* model = ppo.FindModel(name);
			if (!model)
				continue;

			const ModelConfig& net = model->config;
			identity.push_back({name, net.numInputs, net.numOutputs, net.Activation(), net.layerSizes, net.addLayerNorm});
			if (!net.denseNormAffine)
				identity.back().push_back("fixed_dense_norm");
			if (net.HasEncoder())
				identity.back().push_back(net.EncoderIdentity());
		}

		return identity.dump();
	}
}
