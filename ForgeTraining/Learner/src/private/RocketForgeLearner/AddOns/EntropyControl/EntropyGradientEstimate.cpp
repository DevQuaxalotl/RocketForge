#include "EntropyGradientEstimate.h"

#include <RocketForgeLearner/AddOns/EntropyControl/EntropyControllerConfig.h>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace RocketForge {
	namespace {
		constexpr int ALL_GROUPS = -1;

		// Estimates over every group except omitted (ALL_GROUPS keeps them all).
		// Notation, over the kept groups: eₖ and pₖ are group k's mean unit-entropy and policy-loss gradients,
		// total = Σₖₗ ⟨eₖ, eₗ⟩ = |Σₖ eₖ|², and trace = Σₖ |eₖ|².
		EntropyGradientEstimate EstimateSubset(const EntropyGradientGram& gram, int omitted) {
			const int groups = gram.groups;
			const int count = groups - (omitted >= 0);
			std::vector<double> entropyRows(groups), crossRows(groups);
			double total = 0, trace = 0;

			for (int i = 0; i < groups; ++i) {
				if (i == omitted)
					continue;

				for (int j = 0; j < groups; ++j) {
					if (j == omitted)
						continue;

					entropyRows[i] += gram.entropy[i * groups + j];
					crossRows[i] += gram.cross[i * groups + j];
				}

				total += entropyRows[i];
				trace += gram.entropy[i * groups + i];
			}

			// Each pair (i, j) projects on d = Σ eₖ over the other groups.
			// Excluding both members keeps their correlated sampling noise out of the projection direction.
			// pi = ⟨pᵢ, d⟩ and pj = ⟨pⱼ, d⟩.
			EntropyGradientEstimate estimate;
			int pairs = 0;
			for (int i = 0; i < groups; ++i) {
				if (i == omitted)
					continue;

				for (int j = i + 1; j < groups; ++j) {
					if (j == omitted)
						continue;

					const double normSquared = total - 2 * (entropyRows[i] + entropyRows[j]) + gram.entropy[i * groups + i] +
						gram.entropy[j * groups + j] + 2 * gram.entropy[i * groups + j];
					if (normSquared <= 0)
						continue;

					const double pi = crossRows[i] - gram.cross[i * groups + i] - gram.cross[i * groups + j];
					const double pj = crossRows[j] - gram.cross[j * groups + j] - gram.cross[j * groups + i];
					estimate.refinement += (pi + pj) / (2 * std::sqrt(normSquared));
					estimate.perpendicularSquared += gram.policy[i * groups + j] - pi * pj / normSquared;
					++pairs;
				}
			}

			if (!pairs)
				return {};

			estimate.refinement /= pairs;
			estimate.perpendicularSquared /= pairs;
			estimate.rawPerpendicularSquared = estimate.perpendicularSquared;

			// Noise in d tilts it, which moves part of the refinement into the perpendicular estimate; remove that share.
			// signal estimates |E[e]|² from the off-diagonal products,
			// scatter is the per-group noise variance and along its part in the mean direction,
			// so (scatter - along) / ((count - 2) · signal) is the variance of d's angle.
			const double signal = (total - trace) / (double(count) * (count - 1));
			estimate.entropyGradientNorm = std::sqrt(std::max(0.0, signal));

			if (signal > 0 && total > 0) {
				double along = 0;
				for (int i = 0; i < groups; ++i) {
					if (i == omitted)
						continue;

					const double residual = entropyRows[i] / count - total / (double(count) * count);
					along += residual * residual;
				}

				along /= (count - 1) * (total / (double(count) * count));
				const double scatter = (trace - total / count) / (count - 1);
				const double angleVariance = std::max(scatter - along, 0.0) / ((count - 2) * signal);
				estimate.directionCorrection = estimate.refinement * estimate.refinement * angleVariance;
				estimate.perpendicularSquared -= estimate.directionCorrection;
			}

			estimate.valid = std::isfinite(estimate.refinement) && std::isfinite(estimate.perpendicularSquared);
			return estimate;
		}

		double JackknifeSE(const std::vector<double>& values) {
			const double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
			double squares = 0;
			for (double value : values)
				squares += (value - mean) * (value - mean);

			return std::sqrt(squares * (values.size() - 1) / values.size());
		}
	}

	EntropyGradientEstimate EstimateEntropyGradients(const EntropyGradientGram& gram) {
		if (gram.groups < EntropyControllerConfig::MIN_ARENA_GROUPS)
			return {};

		const size_t size = size_t(gram.groups) * gram.groups;

		for (const std::vector<double>* matrix : {&gram.policy, &gram.entropy, &gram.cross}) {
			if (matrix->size() != size || !std::all_of(matrix->begin(), matrix->end(), [](double x) { return std::isfinite(x); }))
				return {};
		}

		EntropyGradientEstimate estimate = EstimateSubset(gram, ALL_GROUPS);
		if (!estimate.valid)
			return {};

		std::vector<double> refinement, perpendicular;
		for (int i = 0; i < gram.groups; ++i) {
			const EntropyGradientEstimate sample = EstimateSubset(gram, i);
			if (!sample.valid)
				return {};

			refinement.push_back(sample.refinement);
			perpendicular.push_back(sample.perpendicularSquared);
		}

		estimate.refinementSE = JackknifeSE(refinement);
		estimate.perpendicularSE = JackknifeSE(perpendicular);
		estimate.valid = std::isfinite(estimate.refinementSE) && std::isfinite(estimate.perpendicularSE);
		return estimate;
	}

	EntropyGradientEstimate EstimateEntropyWindow(const std::deque<EntropyWindowSample>& samples) {
		double total = 0;

		for (const auto& sample : samples) {
			if (!(sample.timesteps > 0))
				return {};

			total += sample.timesteps;
		}

		const double count = static_cast<double>(samples.size());

		if (count < 2)
			return {};

		// Keep signed squared estimates throughout.
		// Clipping noisy updates at zero biases the mean upward.
		EntropyGradientEstimate mean;

		for (const auto& sample : samples) {
			const double weight = sample.timesteps / total;
			mean.refinement += weight * sample.refinement;
			mean.perpendicularSquared += weight * sample.perpendicularSquared;
			mean.rawPerpendicularSquared += weight * sample.rawPerpendicularSquared;
			mean.directionCorrection += weight * sample.directionCorrection;
			mean.entropyGradientNorm += weight * sample.entropyGradientNorm;
		}

		// Each update measures its own policy, so its sampling noise is independent of the others'.
		// Their spread gives the uncertainty directly; the per-update jackknife overstates it.
		for (const auto& sample : samples) {
			const double weight = sample.timesteps / total;
			const double refinementDelta = sample.refinement - mean.refinement;
			const double perpendicularDelta = sample.perpendicularSquared - mean.perpendicularSquared;
			mean.refinementSE += weight * weight * refinementDelta * refinementDelta;
			mean.perpendicularSE += weight * weight * perpendicularDelta * perpendicularDelta;
		}

		const double correction = count / (count - 1);
		mean.refinementSE = std::sqrt(mean.refinementSE * correction);
		mean.perpendicularSE = std::sqrt(mean.perpendicularSE * correction);
		mean.valid = std::isfinite(mean.refinement) && std::isfinite(mean.perpendicularSquared) && std::isfinite(mean.refinementSE) &&
			std::isfinite(mean.perpendicularSE);

		return mean;
	}
}
