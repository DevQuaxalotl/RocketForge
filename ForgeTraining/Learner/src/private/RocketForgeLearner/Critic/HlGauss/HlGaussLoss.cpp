#include "HlGaussLoss.h"
#include <RocketForgeInference/Inference/ModelManager.h>
#include <limits>

using namespace RocketForge;
using torch::Tensor;

namespace {
	// The order of the pass's sums: cross-entropy over every epoch, then the first epoch's handoff comparison.
	enum Total : int64_t {
		CROSS_ENTROPY,
		LOSS_ROWS,
		TARGET_SUM,
		TARGET_SQUARES,
		HISTOGRAM_ERROR,
		SCALAR_ERROR,
		CLIPPED,
		TARGET_ROWS,
		TOTAL_COUNT
	};
}

Tensor RocketForge::HlGaussTargetMass(const Tensor& targets, const Tensor& edges, const HlGaussConfig& config) {
	const Tensor target = targets.detach().to(torch::kFloat32).reshape({-1, 1}).clamp(-config.support, config.support);
	const double sigma = config.sigmaRatio * (2.0 * config.support / config.bins);
	const double scale = 1.0 / (std::sqrt(2.0) * sigma);

	// The constant and factor of one half in the Gaussian CDF cancel during normalization.
	// Extreme widths can flush the scale or bin mass to zero in FP32 before normalization.
	const bool wide = !std::isnormal(static_cast<float>(scale)) || !std::isnormal(1.f / config.sigmaRatio);
	const Tensor offsets = edges - target;
	const Tensor erf = torch::erf((wide ? offsets.to(torch::kFloat64) : offsets) * scale);
	const Tensor mass = erf.slice(1, 1) - erf.slice(1, 0, -1);
	return (mass / (erf.select(1, config.bins) - erf.select(1, 0)).unsqueeze(1)).to(torch::kFloat32);
}

void HlGaussPass::Begin(const torch::Device& device) {
	if (_totals.defined() && _totals.device() == device)
		_totals.zero_();
	else
		_totals = torch::zeros({TOTAL_COUNT}, torch::TensorOptions().dtype(torch::kFloat64).device(device));
}

Tensor HlGaussPass::Loss(
	Model& head,
	const Tensor& features,
	const Tensor& targets,
	const Tensor& valid,
	const Tensor& validCount,
	const Tensor& edges,
	const Tensor& centers,
	const HlGaussConfig& config,
	const Tensor& gateBaseline
) {
	const Tensor logits = head.Forward(features);
	const Tensor mass = HlGaussTargetMass(targets, edges, config);
	const Tensor ce = -(mass * logits.log_softmax(-1, torch::kFloat32)).sum(-1);
	const Tensor weight = valid.flatten();
	{
		torch::NoGradGuard noGrad;
		const Tensor rowWeight = weight.to(torch::kFloat64);
		const Tensor lossRows = rowWeight.sum();
		const Tensor crossEntropy = (ce.to(torch::kFloat64) * rowWeight).sum();
		if (gateBaseline.defined()) {
			const Tensor target = targets.flatten().to(torch::kFloat64);
			const Tensor histogram = ModelManager::HistogramReadout(logits, centers).flatten().to(torch::kFloat64);
			auto sum = [&](const Tensor& terms) { return (terms * rowWeight).sum(); };
			_totals.add_(torch::stack({
				crossEntropy,
				lossRows,
				sum(target),
				sum(target.square()),
				sum((histogram - target).square()),
				sum((gateBaseline - target).square()),
				sum(target.abs().gt(config.support).to(torch::kFloat64)),
				lossRows,
			}));
		} else {
			_totals.narrow(0, CROSS_ENTROPY, 2).add_(torch::stack({crossEntropy, lossRows}));
		}
	}

	return (ce * weight).sum() / validCount;
}

void HlGaussPass::Finish(const HlGaussConfig& config, int64_t& passes, bool& live, Report& report) const {
	if (!_totals.defined())
		return;

	const Tensor totals = _totals.cpu();
	const double* values = totals.data_ptr<double>();
	const double targetRows = values[TARGET_ROWS];
	if (targetRows == 0)
		return;

	const double mean = values[TARGET_SUM] / targetRows;

	// Uncentered squared error keeps a constant prediction bias in the handoff score.
	const double variance = std::max(values[TARGET_SQUARES] / targetRows - mean * mean, 1e-8);
	const double histogramScore = 1.0 - values[HISTOGRAM_ERROR] / targetRows / variance;
	const double scalarScore = 1.0 - values[SCALAR_ERROR] / targetRows / variance;
	if (passes < std::numeric_limits<int64_t>::max())
		++passes;
	const bool switched = !live && passes >= config.warmPasses && std::isfinite(histogramScore) && std::isfinite(scalarScore) &&
		histogramScore >= scalarScore - config.tolerance;

	if (switched) {
		live = true;
		RG_LOG("HL-Gauss took over the main value after " << passes << " trained passes");
	}

	report["Critic/HL-Gauss Cross Entropy"] = values[CROSS_ENTROPY] / values[LOSS_ROWS];
	report["Debug/Critic HL-Gauss Clipped"] = values[CLIPPED] / targetRows;
	report["Debug/Critic HL-Gauss Explained Variance"] = histogramScore;
	report["Debug/Critic HL-Gauss Scalar Explained Variance"] = scalarScore;
	report["Debug/Critic HL-Gauss Live"] = live;
	report["Debug/Critic HL-Gauss Passes"] = passes;
	report["Debug/Critic HL-Gauss Switched"] = switched;
}
