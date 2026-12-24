#pragma once

#include "EncoderPlan.h"

namespace EncoderExamples {
	/** Exercises the same model constructor and gradient path used by the learner. */
	void RunPolicy(const char* name, const RocketForge::PartialModelConfig& policy, int observationWidth, int carCount);
}
