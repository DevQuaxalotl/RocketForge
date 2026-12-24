#include "PerModeEntropy.h"

#include <RocketForgeLearner/LearnerIteration.h>
#include <RocketForgeLearner/Training/PolicyObjective.h>

#include <map>
#include <utility>
#include <vector>

namespace {
	constexpr int64_t PLAYERS_1V1 = 2;
	constexpr int64_t PLAYERS_2V2 = 4;
	constexpr int64_t PLAYERS_3V3 = 6;
}

int RocketForge::EntropyModePlayers(int players) {
	return players + players % 2;
}

torch::Tensor RocketForge::EntropyModePlayerCounts(const torch::Tensor& playerCounts) {
	const torch::Tensor counts = playerCounts.to(torch::kInt64);

	return counts + counts.remainder(2);
}

torch::Tensor RocketForge::TeamEntropyCoefficients(const torch::Tensor& playerCounts, const PolicyUpdateConfig& config) {
	if (!config.HasTeamEntropyScales() || !playerCounts.defined())
		return {};

	const torch::Tensor counts = EntropyModePlayerCounts(playerCounts.reshape({-1}).to(torch::kCPU));
	torch::Tensor coefficients = torch::full({counts.numel()}, config.entropyScale.Get(), torch::kFloat32);

	const std::pair<int64_t, std::optional<float>> teamScales[] = {
		{PLAYERS_1V1, config.entropyScale1v1},
		{PLAYERS_2V2, config.entropyScale2v2},
		{PLAYERS_3V3, config.entropyScale3v3},
	};

	for (const auto& [players, scale] : teamScales) {
		if (scale)
			coefficients.masked_fill_(counts == players, *scale);
	}

	return coefficients;
}

void RocketForge::ReportEntropyCoefficients(const torch::Tensor& playerCounts, const PolicyUpdateConfig& config, Report& report) {
	if (!playerCounts.defined() || playerCounts.numel() == 0)
		return;

	const torch::Tensor modes = std::get<0>(torch::_unique(EntropyModePlayerCounts(playerCounts.reshape({-1}).to(torch::kCPU))));
	const std::map<int64_t, std::optional<float>> teamScales = {
		{PLAYERS_1V1, config.entropyScale1v1},
		{PLAYERS_2V2, config.entropyScale2v2},
		{PLAYERS_3V3, config.entropyScale3v3},
	};

	for (const int64_t players : TENSOR_TO_VEC<int64_t>(modes)) {
		const auto team = teamScales.find(players);
		const bool ownScale = team != teamScales.end() && team->second.has_value();
		report["Policy/Entropy Coefficient " + TeamSizeLabel(static_cast<int>(players))] =
			ownScale ? *team->second : config.entropyScale.Get();
	}
}

RocketForge::RowEntropy RocketForge::RowEntropies(const torch::Tensor& entropy, const torch::Tensor& masks, bool maskEntropy) {
	// Masked training entropy is already each row's share of its maximum, so the gate scale reuses that normalization.
	const bool shareOfMax = true;
	const torch::Tensor gate = NormalizedEntropy(entropy, masks, shareOfMax);

	return {maskEntropy ? gate : NormalizedEntropy(entropy, masks, maskEntropy), gate};
}

void RocketForge::ReportPerModeEntropy(const RolloutTensors& tensors, bool maskEntropy, Report& report) {
	if (!tensors.entropies.defined() || !tensors.playerCounts.defined() || tensors.playerCounts.numel() == 0)
		return;

	// Player counts hold the training rows, in row order.
	const torch::Tensor counts = tensors.playerCounts.reshape({-1}).to(torch::kCPU, torch::kInt64);
	const std::vector<int64_t> rowsPerCount = TENSOR_TO_VEC<int64_t>(counts.bincount());
	std::vector<int64_t> modes;

	for (int64_t count = 0; count < static_cast<int64_t>(rowsPerCount.size()); ++count)
		if (rowsPerCount[count] > 0)
			modes.push_back(count);

	if (modes.size() < 2)
		return;

	// The entropies and masks hold every physical row; the training rows are the valid ones.
	torch::Tensor entropy = tensors.entropies;
	torch::Tensor masks = tensors.actionMasks.to(entropy.device());
	const torch::Tensor& validRows = tensors.trainingIndices.defined() ? tensors.trainingIndices : tensors.validIndices;

	if (validRows.defined()) {
		const torch::Tensor rows = validRows.to(entropy.device());
		entropy = entropy.index_select(0, rows);
		masks = masks.index_select(0, rows);
	}

	const RowEntropy scales = RowEntropies(entropy, masks, maskEntropy);

	// Each mode's sums as one double-precision matrix product, which adds in a fixed order and never rounds through TF32.
	const torch::Tensor modeOfRow = counts.to(entropy.device()).unsqueeze(1);
	const torch::Tensor modeColumns = torch::tensor(modes, torch::kInt64).to(entropy.device()).unsqueeze(0);
	const torch::Tensor membership = modeOfRow.eq(modeColumns).to(torch::kFloat64);
	const torch::Tensor sums = membership.t().mm(torch::stack({scales.training, scales.gate}, 1).to(torch::kFloat64));

	// One transfer for every mode, so the consumption thread waits for the GPU once.
	const std::vector<double> values = TENSOR_TO_VEC<double>(sums.to(torch::kCPU).flatten());

	for (size_t mode = 0; mode < modes.size(); ++mode) {
		const std::string label = TeamSizeLabel(static_cast<int>(modes[mode]));
		const double modeRows = static_cast<double>(rowsPerCount[modes[mode]]);
		report["Policy/Entropy " + label] = values[2 * mode] / modeRows;
		report["Policy/Gate Entropy " + label] = values[2 * mode + 1] / modeRows;
	}
}
