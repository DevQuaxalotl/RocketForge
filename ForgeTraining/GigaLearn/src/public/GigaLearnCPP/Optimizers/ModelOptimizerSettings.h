#pragma once

namespace GGL {

	/** Settings of ModelOptimType::MUON. */
	struct MuonConfig {
		float momentum = 0.95f;
		bool nesterov = true;
		int newtonSchulzSteps = 5;

		/** Decoupled weight decay, applied to the Muon matrices and to the AdamW half. */
		float weightDecay = 0.f;
	};

	/** Optimizer settings shared by every model a learner trains, held by PPOLearnerConfig::optimizer. */
	struct ModelOptimizerSettings {

		/** Added to the denominator of Adam and AdamW updates (including Muon's AdamW half); ignored by the other optimizer types. */
		float adamEpsilon = 1e-8f;

		MuonConfig muon = {};
	};
}
