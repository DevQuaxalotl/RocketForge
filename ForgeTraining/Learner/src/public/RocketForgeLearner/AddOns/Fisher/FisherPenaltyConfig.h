#pragma once
#include <RocketForgeInference/Core/JsonArchive.h>
#include <cmath>
#include <cstdint>

namespace RocketForge {
	enum class FisherControlMode { Fixed, Adaptive };

	/**
	 * How each row's expectation over actions is estimated.
	 * SampledAction uses one action drawn from the policy.
	 * ActionProjection weights every legal action's log probability by its fixed square-root probability and a random sign,
	 * which has the same expectation and gradient without depending on rare draws.
	 */
	enum class FisherEstimator { SampledAction, ActionProjection };

	inline const EnumNames<FisherEstimator> FISHER_ESTIMATOR_NAMES = {{
		{FisherEstimator::SampledAction, "sampled-action"},
		{FisherEstimator::ActionProjection, "action-projection"},
	}};

	inline const EnumNames<FisherControlMode> FISHER_CONTROL_MODE_NAMES = {{
		{FisherControlMode::Fixed, "fixed"},
		{FisherControlMode::Adaptive, "adaptive"},
	}};

	/** Regularizes the current actor's sensitivity to hidden channel ablations in PPO and student transfer. */
	struct FisherPenaltyConfig {
		/**
		 * The coefficient for fixed control, or the starting coefficient for adaptive control.
		 * Must be above zero; to turn Fisher off, clear the optional that holds this config.
		 */
		float coefficient = 0.0001f;

		/** Number of distinct shuffled rows sampled per optimizer batch, capped by the available rows. */
		int64_t rowsPerBatch = 1024;

		/** The most rows in one penalty forward pass. It bounds memory without changing the result. */
		int64_t rowsPerChunk = 1024;
		bool gradientProbe = true;
		FisherEstimator estimator = FisherEstimator::ActionProjection;

		FisherControlMode control = FisherControlMode::Adaptive;

		/** Adaptive control holds the KL divergence from zeroing the most sensitive channel near this many nats. */
		float targetChannelKL = 0.1f;

		/** Adaptive control keeps the penalty's gradient norm at or below this fraction of the primary gradient norm. */
		float maxGradShare = 0.15f;

		/**
		 * Adaptive control keeps at least this share once it has been measured, so a healthy policy stays under steady pressure.
		 * Zero lets the coefficient fall to the minimum coefficient whenever the target is met.
		 */
		float minGradShare = 0.02f;

		/** The largest change in the log coefficient per update. */
		float adaptRate = 0.05f;

		/**
		 * Adaptive control averages each channel's score, and the gradient share, over about this many updates.
		 * Averaging per channel before taking the maximum removes the upward bias of a maximum over a small sample.
		 */
		int64_t smoothingUpdates = 16;

		float minCoefficient = 0.00001f;
		float maxCoefficient = 0.01f;

		bool Adaptive() const {
			return coefficient > 0 && control == FisherControlMode::Adaptive;
		}

		/** A single override can be parsed before the other bounds are known. */
		const char* FieldValidationError() const {
			if (!std::isfinite(coefficient) || coefficient <= 0)
				return "Fisher coefficient must be finite and positive; set \"Fisher Penalty\" to false to turn the penalty off";
			if (rowsPerBatch <= 0 || rowsPerChunk <= 0)
				return "Fisher row counts must be positive";
			if (smoothingUpdates < 1)
				return "Fisher smoothing updates must be at least one";
			for (float positive : {targetChannelKL, maxGradShare, adaptRate, minCoefficient, maxCoefficient}) {
				if (!std::isfinite(positive) || positive <= 0)
					return "Fisher controller settings must be finite and positive";
			}
			if (!std::isfinite(minGradShare) || minGradShare < 0)
				return "Fisher minimum gradient share must be finite and nonnegative";
			return nullptr;
		}

		const char* ValidationError() const {
			if (const char* error = FieldValidationError())
				return error;

			if (Adaptive()) {
				if (!gradientProbe)
					return "Adaptive Fisher control requires the Fisher gradient probe for its gradient share bounds";
				if (minCoefficient > maxCoefficient)
					return "The Fisher minimum coefficient must not exceed the maximum coefficient";
				if (minGradShare >= maxGradShare)
					return "The Fisher minimum gradient share must be below the maximum";
			}

			return nullptr;
		}

		void Serialize(JsonArchive& ar) {
			ar.Field("coefficient", coefficient);
			ar.Field("rows_per_batch", rowsPerBatch);
			ar.Field("rows_per_chunk", rowsPerChunk);
			ar.Field("gradient_probe", gradientProbe);
			ar.EnumField("estimator", estimator, FISHER_ESTIMATOR_NAMES);
			ar.EnumField("control", control, FISHER_CONTROL_MODE_NAMES);
			ar.Field("target_channel_kl", targetChannelKL);
			ar.Field("max_grad_share", maxGradShare);
			ar.Field("min_grad_share", minGradShare);
			ar.Field("adapt_rate", adaptRate);
			ar.Field("smoothing_updates", smoothingUpdates);
			ar.Field("min_coefficient", minCoefficient);
			ar.Field("max_coefficient", maxCoefficient);
		}
	};
}
