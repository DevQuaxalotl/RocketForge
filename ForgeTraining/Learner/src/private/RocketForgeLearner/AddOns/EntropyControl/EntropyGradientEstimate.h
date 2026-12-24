#pragma once

#include <RocketForgeInference/Core/Framework.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include <deque>
#include <vector>

namespace RocketForge {
	/**
	 * Pairwise inner products of the arena groups' mean policy-loss gradients p and unit-entropy gradients e.
	 * Each matrix is row-major groups × groups: policy[i·groups + j] = ⟨pᵢ, pⱼ⟩, entropy = ⟨eᵢ, eⱼ⟩ and cross = ⟨pᵢ, eⱼ⟩.
	 */
	struct EntropyGradientGram {
		int groups = 0;
		std::vector<double> policy, entropy, cross;
	};

	struct EntropyGradientEstimate {
		/** The policy-loss gradient's projection on the unit entropy direction. */
		double refinement = 0;

		/** The squared norm of the policy-loss gradient's part orthogonal to the entropy direction. */
		double perpendicularSquared = 0;

		/** Standard errors of the two estimates: jackknife ones for one update, the spread between updates for a window. */
		double refinementSE = 0;
		double perpendicularSE = 0;

		bool valid = false;
		double entropyGradientNorm = 0;
		double rawPerpendicularSquared = 0;
		double directionCorrection = 0;
	};

	/** Leave-two-groups-out entropy direction with noise correction and delete-one-group jackknife. */
	EntropyGradientEstimate EstimateEntropyGradients(const EntropyGradientGram& gram);

	/** One update's estimate, kept in the controller's window and saved with its checkpoint. */
	struct EntropyWindowSample {
		double refinement = 0;
		double perpendicularSquared = 0;
		double rawPerpendicularSquared = 0;
		double directionCorrection = 0;
		double entropyGradientNorm = 0;
		double timesteps = 0;

		void Serialize(JsonArchive& ar) {
			ar.Field("refinement", refinement);
			ar.Field("perpendicular_squared", perpendicularSquared);
			ar.Field("raw_perpendicular_squared", rawPerpendicularSquared);
			ar.Field("direction_correction", directionCorrection);
			ar.Field("entropy_gradient_norm", entropyGradientNorm);
			ar.Field("timesteps", timesteps);
		}
	};

	/**
	 * Averages per-update estimates, weighting each by its timesteps.
	 * The standard errors come from the spread between updates, which needs at least two samples.
	 */
	EntropyGradientEstimate EstimateEntropyWindow(const std::deque<EntropyWindowSample>& samples);
}
