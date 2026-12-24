#pragma once
#include <optional>
#include <RLGymCPP/BasicTypes/Lists.h>
#include <RocketForgeInference/Core/FrameworkTorch.h>

namespace RocketForge {
	// https://github.com/AechPro/rlgym-ppo/blob/main/rlgym_ppo/util/torch_functions.py
	namespace GAE {
		/**
		 * Generalized advantage estimation over one rollout, scanned backward on the CPU.
		 * Inputs are CPU tensors shaped [rows] or [rows, 1].
		 * rews, terminals (int8 RLGC::TerminalType) and valPreds hold one entry per row,
		 * each trajectory's rows together and in time order;
		 * tTruncValPreds holds the values of the observations that follow truncated rows, in row order,
		 * or is undefined when there are none.
		 * Writes the advantages and the discounted returns as float [rows].
		 * outValues receives the critic's targets: valPreds plus the advantages,
		 * or the targets of criticLambda's own scan when it is set and differs from lambda.
		 * A returnStd other than 0 divides each reward by it and clips the result to clipRange,
		 * and outRewClipPortion is the share of reward that the clip removed.
		 * Throws for incompatible lengths, shapes or devices.
		 */
		void Compute(
			torch::Tensor rews,
			torch::Tensor terminals,
			torch::Tensor valPreds,
			torch::Tensor tTruncValPreds,
			torch::Tensor& outAdvantages,
			torch::Tensor& outValues,
			torch::Tensor& outReturns,
			float& outRewClipPortion,
			float gamma = 0.99f,
			float lambda = 0.95f,
			float returnStd = 0,
			float clipRange = 10,
			std::optional<float> criticLambda = {}
		);
	}
}
