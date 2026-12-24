#pragma once
#include "../Gamestates/GameState.h"
#include "../SettingsText.h"

namespace RLGC {

	enum TerminalType {
		NOT_TERMINAL,

		NORMAL,
		TRUNCATED
	};

	class TerminalCondition {
	public:
		virtual ~TerminalCondition() = default;

		virtual void Reset(const GameState& initialState) {};
		virtual bool IsTerminal(const GameState& currentState) = 0;

		// If this terminal condition truncates episode
		// You should use truncation if the terminal condition is not part of the game (such as timeout conditions)
		virtual bool IsTruncation() = 0;

		/**
		 * The settings that change when this condition ends an episode, as text for people (see SettingsText); empty when there are none.
		 * Training records it with each segment, so changing a setting, or the wording here, counts as a changed setup.
		 */
		virtual std::string DescribeSettings() const { return {}; }
	};
}