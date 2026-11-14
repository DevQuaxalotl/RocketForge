#pragma once

namespace GGL {

	/** Optimizer settings shared by every model a learner trains, held by PPOLearnerConfig::optimizer. */
	struct ModelOptimizerSettings {

		/** Added to the denominator of Adam and AdamW updates; ignored by the other optimizer types. */
		float adamEpsilon = 1e-8f;
	};
}
