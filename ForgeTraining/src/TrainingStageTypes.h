#pragma once

#include <RocketForgeLearner/Metrics/Report.h>

#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/StateSetters/StateSetter.h>

#include <functional>
#include <string>
#include <vector>

namespace RocketForge {
	class Learner;
}

namespace RocketForge
{
	/** One matchup a stage trains (teamSizeA vs teamSizeB) and its relative chance of being picked for an arena. */
	struct WeightedTeamSize {
		int teamSizeA;
		int teamSizeB;
		float weight;

		WeightedTeamSize(int teamSize, float weight)
			: teamSizeA(teamSize), teamSizeB(teamSize), weight(weight) {}

		WeightedTeamSize(int teamSizeA, int teamSizeB, float weight)
			: teamSizeA(teamSizeA), teamSizeB(teamSizeB), weight(weight) {}
	};

	/** Pairs a state setter with selection metadata before it is wrapped in CombinedState. */
	struct WeightedStateSetter {
		RLGC::StateSetter* stateSetter = nullptr;
		float weight = 0.f;

		WeightedStateSetter(RLGC::StateSetter* stateSetter, float weight)
			: stateSetter(stateSetter), weight(weight) {}
	};

	/** Which of a stage's state setters an arena mixes. */
	enum class ScenarioRole {
		/** Every setter: envs built outside training (debug render, reward analysis), or a stage without focus-arena splitting. */
		FULL_MIX,

		/** Only setters that declare a focus car. */
		FOCUS,

		/** Only setters that don't. */
		NORMAL
	};

	/** How one team-size matchup's arenas split between focus scenarios and the rest. */
	struct FocusArenaGroup {
		int teamSizeA = 0;
		int teamSizeB = 0;
		int arenas = 0;
		int focusArenas = 0;

		/** The focus setters' share of the matchup's setter weight. */
		double configuredShare = 0;
		double realizedShare = 0;

		/** Whether rounding to whole arenas at least doubled the focus share. */
		bool oversized = false;

		/** Whether a one-arena matchup with a mixed setter list lost its focus setters. */
		bool droppedFocus = false;
	};

	/** Every training arena's scenario role, by arena index, and the matchups they were split by. */
	struct FocusArenaPlan {
		std::vector<ScenarioRole> roles;
		std::vector<FocusArenaGroup> groups;
	};

	/** User-facing state setter option shown by the debug render force-setter dropdown. */
	struct DebugStateSetterOption {
		int index = 0;

		/** The setter's class name, without namespace. */
		std::string name;
		std::string label;
		float weight = 0.f;
	};

	typedef std::function<void(class RocketForge::Learner*, const std::vector<RLGC::GameState>& states, RocketForge::Report& report)>
		StepCallbackFn;
}
