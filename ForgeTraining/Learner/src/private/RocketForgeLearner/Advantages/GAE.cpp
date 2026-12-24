#include <RocketForgeLearner/Advantages/GAE.h>

#include <RLGymCPP/TerminalConditions/TerminalCondition.h>

void RocketForge::GAE::Compute(
	torch::Tensor rews,
	torch::Tensor terminals,
	torch::Tensor valPreds,
	torch::Tensor truncValPreds,
	torch::Tensor& outAdvantages,
	torch::Tensor& outTargetValues,
	torch::Tensor& outReturns,
	float& outRewClipPortion,
	float gamma,
	float lambda,
	float returnStd,
	float clipRange,
	std::optional<float> criticLambda
) {
	// A scalar head can return [rows, 1]. Adding it to [rows] directly would broadcast to [rows, rows].
	const auto scalarRows = [](const torch::Tensor& tensor) {
		return tensor.device().is_cpu() && (tensor.dim() == 1 || (tensor.dim() == 2 && tensor.size(1) == 1));
	};
	const bool hasTruncValPreds = truncValPreds.defined();

	TORCH_CHECK(
		scalarRows(rews) && scalarRows(terminals) && scalarRows(valPreds) && (!hasTruncValPreds || scalarRows(truncValPreds)),
		"GAE needs CPU tensors with one scalar per row, shaped [rows] or [rows, 1]"
	);
	valPreds = valPreds.flatten();

	float prevLambda = 0;
	float valueAdvantage = 0;
	const bool separateTarget = criticLambda && *criticLambda != lambda;
	int numReturns = rews.size(0);
	int numValPreds = valPreds.size(0);
	if (terminals.size(0) != numReturns)
		RG_ERR_CLOSE("GAE expected rewards and terminals to have the same length");
	if (numValPreds < numReturns)
		RG_ERR_CLOSE("GAE expected at least one value prediction per reward");

	outAdvantages = torch::empty({numReturns}, rews.options().dtype(torch::kFloat32));
	outReturns = torch::empty_like(outAdvantages);
	float prevRet = 0;

	if (separateTarget)
		outTargetValues = torch::empty_like(outAdvantages);
	float* valueTargets = separateTarget ? outTargetValues.data_ptr<float>() : nullptr;
	float totalRew = 0, totalClippedRew = 0;

	// Make sure all tensors are contiguous first
	rews = rews.contiguous();
	terminals = terminals.contiguous();
	valPreds = valPreds.contiguous();
	if (hasTruncValPreds)
		truncValPreds = truncValPreds.contiguous();

	// Write both GAE recurrences directly into their CPU output tensors during the backward scan.
	auto _terminals = terminals.const_data_ptr<int8_t>();
	auto _rews = rews.const_data_ptr<float>();
	auto _valPreds = valPreds.const_data_ptr<float>();

	const float* _truncValPreds;
	int numTruncs;
	if (hasTruncValPreds) {
		_truncValPreds = truncValPreds.const_data_ptr<float>();
		numTruncs = truncValPreds.size(0);
	} else {
		_truncValPreds = NULL;
		numTruncs = 0;
	}
	int truncCount = numTruncs;

	float* returns = outReturns.data_ptr<float>();
	float* advantages = outAdvantages.data_ptr<float>();

	for (int step = numReturns - 1; step >= 0; step--) {
		uint8_t terminal = _terminals[step];
		float done = terminal == RLGC::TerminalType::NORMAL;
		float trunc = terminal == RLGC::TerminalType::TRUNCATED;

		float curReward;
		if (returnStd != 0) {
			curReward = _rews[step] / returnStd;

			totalRew += abs(curReward);

			// We only clip if returns are standardized
			if (clipRange > 0)
				curReward = RS_CLAMP(curReward, -clipRange, clipRange);

			totalClippedRew += abs(curReward);
		} else {
			curReward = _rews[step];
			totalRew += abs(curReward);
			totalClippedRew += abs(curReward);
		}

		float nextValPred = 0;
		if (terminal == RLGC::TerminalType::TRUNCATED) {
			// We've encountered a truncation
			// GAE walks backward, so consume truncation values from the back of the forward-collected list

			if (!hasTruncValPreds)
				RG_ERR_CLOSE("GAE encountered a truncated terminal, but has no truncated val pred");

			if (truncCount <= 0)
				RG_ERR_CLOSE("GAE encountered too many truncated terminals, not enough val preds (max: " << numTruncs << ")")

			nextValPred = _truncValPreds[--truncCount];
		} else if (terminal != RLGC::TerminalType::NORMAL) {
			if (step + 1 >= numValPreds)
				RG_ERR_CLOSE("GAE encountered a non-terminal final step without a next value pred");

			nextValPred = _valPreds[step + 1];
		}

		float predReturn = curReward + gamma * nextValPred * (1 - done);
		float delta = predReturn - _valPreds[step];
		float curReturn = _rews[step] + prevRet * gamma * (1 - done) * (1 - trunc);
		returns[step] = curReturn;

		prevLambda = delta + gamma * lambda * (1 - done) * (1 - trunc) * prevLambda;
		advantages[step] = prevLambda;

		if (separateTarget) {
			valueAdvantage = delta + gamma * *criticLambda * (1 - done) * (1 - trunc) * valueAdvantage;
			valueTargets[step] = _valPreds[step] + valueAdvantage;
		}

		prevRet = curReturn;
	}
	
	if (hasTruncValPreds)
		if (truncCount != 0)
			RG_ERR_CLOSE("GAE didn't receive expected truncation count (" << truncCount << "/" << truncValPreds.size(0) << " remaining)");

	if (!separateTarget)
		outTargetValues = valPreds.slice(0, 0, numReturns) + outAdvantages;
	outRewClipPortion = (totalRew - totalClippedRew) / RS_MAX(totalRew, 1e-7f);
}
