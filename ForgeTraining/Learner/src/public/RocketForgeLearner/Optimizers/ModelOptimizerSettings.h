#pragma once
#include <RocketForgeInference/Core/JsonArchive.h>

#include <cmath>
#include <cstdint>

namespace RocketForge {
	enum class ModelOptimType {
		/** Adam: per-parameter steps scaled by running averages of the gradient and its square. */
		ADAM,

		/** Adam with decoupled weight decay, at libtorch's default of 1e-2. */
		ADAMW,

		/** Per-parameter steps that shrink as squared gradients accumulate over the whole run. */
		ADAGRAD,

		/** Per-parameter steps scaled by a running average of the squared gradient. */
		RMSPROP,

		/** SGD on the gradient normalized across all of the model's parameters, so each step's length equals the learning rate. */
		MAGSGD,

		/** Muon on the hidden weight matrices, AdamW on every other parameter. */
		MUON,

		/** Adam with WienerConfig's temporal filter on its update; PPO's policy group only. */
		WIENER_ADAM
	};

	inline const EnumNames<ModelOptimType> MODEL_OPTIM_TYPE_NAMES = { {
		{ ModelOptimType::ADAM, "ADAM" },
		{ ModelOptimType::ADAMW, "ADAMW" },
		{ ModelOptimType::ADAGRAD, "ADAGRAD" },
		{ ModelOptimType::RMSPROP, "RMSPROP" },
		{ ModelOptimType::MAGSGD, "MAGSGD" },
		{ ModelOptimType::MUON, "MUON" },
		{ ModelOptimType::WIENER_ADAM, "WIENER_ADAM" },
	} };

	/** Settings of ModelOptimType::MUON. */
	struct MuonConfig {
		float momentum = 0.95f;
		bool nesterov = true;
		int newtonSchulzSteps = 5;

		/** Decoupled weight decay, applied to the Muon matrices and to the AdamW half. */
		float weightDecay = 0.f;
	};

	/** Temporal filter of ModelOptimType::WIENER_ADAM. Durations are measured in fresh optimizer batches. */
	struct WienerConfig {
		double floor = 0.3;
		double horizon = 50;
		int64_t lag = 10;
		int64_t warmup = 10;

		/** Correlated Adam steps per fresh gradient. Zero inherits PPO's epochs, also when an add-on replaces the update. */
		int64_t stepsPerMeasurement = 0;

		int64_t EffectiveStepsPerMeasurement(int epochs) const {
			return stepsPerMeasurement == 0 ? epochs : stepsPerMeasurement;
		}

		const char* ValidationError() const {
			if (!std::isfinite(floor) || floor < 0 || floor > 1)
				return "Wiener floor must be in [0, 1]";
			if (!std::isfinite(horizon) || horizon < 2)
				return "Wiener horizon must be finite and at least 2";
			if ((horizon - 1) / (horizon + 1) >= 1)
				return "Wiener horizon exceeds the precision of the moving average";
			if (lag < 0)
				return "Wiener lag must be nonnegative";
			if (warmup < 1)
				return "Wiener warmup must be positive";
			if (stepsPerMeasurement < 0)
				return "Wiener steps per measurement must be nonnegative";

			return nullptr;
		}
	};

	/** Optimizer settings shared by every network group a learner trains, held by TrainableGroupConfigs::optimizer. */
	struct ModelOptimizerSettings {

		/** Added to the denominator of Adam and AdamW updates (including Muon's AdamW half); ignored by the other optimizer types. */
		float adamEpsilon = 1e-8f;

		MuonConfig muon = {};
		WienerConfig wiener = {};
	};
}
