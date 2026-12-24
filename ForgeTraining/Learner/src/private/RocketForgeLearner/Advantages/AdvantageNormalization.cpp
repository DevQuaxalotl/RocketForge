#include "AdvantageNormalization.h"

torch::Tensor RocketForge::NormalizeAdvantages(const torch::Tensor& advantages, float epsilon, const torch::Tensor& valid) {
	if (valid.defined()) {
		// The count stays on the device, so choosing the unnormalized input for a short batch needs no sync.
		const torch::Tensor count = valid.sum();
		const torch::Tensor divisor = count.clamp_min(1);
		const torch::Tensor mean = (advantages * valid).sum() / divisor;
		const torch::Tensor centered = advantages - mean;
		const torch::Tensor std = ((centered * centered * valid).sum() / divisor).sqrt();
		return torch::where(count >= 2, centered / (std + epsilon), advantages);
	}

	if (advantages.numel() < 2)
		return advantages;

	const torch::Tensor centered = advantages - advantages.mean();

	return centered / (advantages.std(/*unbiased*/ false) + epsilon);
}
