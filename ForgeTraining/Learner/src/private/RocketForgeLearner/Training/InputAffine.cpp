#include <RocketForgeLearner/Training/InputAffine.h>

#include <RocketForgeLearner/Util/WelfordStat.h>

#include <torch/torch.h>

#include <algorithm>

torch::Tensor RocketForge::MakeInputAffine(
	const std::vector<double>& means,
	const std::vector<double>& deviations,
	int width,
	const ObsStandardizerConfig& settings
) {
	TORCH_CHECK(means.size() >= width && deviations.size() >= width, "Observation statistics are narrower than the standardized features");
	const double maxMean = settings.maxMeanRange;
	torch::Tensor affine = torch::empty({2, width}, torch::kFloat32);
	auto values = affine.accessor<float, 2>();

	for (int i = 0; i < width; ++i) {
		const double scale = 1.0 / std::max(deviations[i], double(settings.minStd));
		values[0][i] = float(-std::clamp(means[i], -maxMean, maxMean) * scale);
		values[1][i] = float(scale);
	}

	return affine;
}

torch::Tensor RocketForge::InputAffineFromSavedStats(const nlohmann::json& obsStat, const ObsStandardizerConfig& settings) {
	const auto means = obsStat.find("means");
	if (means == obsStat.end() || !means->is_array() || means->empty())
		return {};

	const int width = static_cast<int>(means->size());
	BatchedWelfordStat stats(width);
	if (!JsonLoad(obsStat, stats).empty())
		return {};

	const torch::Tensor affine = MakeInputAffine(stats.GetMean(), stats.GetSTD(), width, settings);
	return affine.isfinite().all().item<bool>() ? affine : torch::Tensor();
}
