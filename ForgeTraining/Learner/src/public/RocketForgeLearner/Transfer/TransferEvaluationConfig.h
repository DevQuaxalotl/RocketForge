#pragma once

#include <RLGymCPP/CommonValues.h>

#include <climits>
#include <cstdint>

namespace RocketForge {
	/** Teacher match schedule shared by the learner and saved transfer stages. */
	struct TransferEvaluationConfig {
		/** Fresh transfer player decisions between evaluations, measured across checkpoint resumes. */
		int64_t evaluationIntervalSteps = 50'000'000;

		/** Consecutive games use the same kickoff with the sides swapped in pairs. */
		int evaluationGamesPerMode = 50;

		/** Simulated seconds per game before a scoreless draw. */
		int evaluationSeconds = 60;

		/** Returns nullptr when the schedule is valid; a game's length in ticks must fit an int. */
		const char* ValidationError() const {
			if (evaluationIntervalSteps <= 0 || evaluationGamesPerMode <= 0 || evaluationSeconds <= 0 ||
				evaluationSeconds >= INT_MAX / RLGC::CommonValues::TICKS_PER_SECOND)
				return "Transfer evaluation needs a positive interval, game count and duration";

			return nullptr;
		}
	};
}
