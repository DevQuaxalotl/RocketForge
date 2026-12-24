#pragma once
#include "TerminalCondition.h"

namespace RLGC {
	/** Truncates an episode once it has run maxTime seconds of game time. */
	class TimeoutCondition : public TerminalCondition {
	public:
		explicit TimeoutCondition(float maxTime) : maxTime(maxTime) {}

		void Reset(const GameState& initialState) override { elapsed = 0; }

		bool IsTerminal(const GameState& currentState) override {
			elapsed += currentState.deltaTime;
			return elapsed >= maxTime;
		}

		bool IsTruncation() override { return true; }

		std::string DescribeSettings() const override { return SettingsText({{"seconds", maxTime}}); }

		float maxTime;
		float elapsed = 0;
	};
}
