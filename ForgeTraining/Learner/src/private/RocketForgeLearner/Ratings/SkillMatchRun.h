#pragma once

#include <RocketForgeLearner/Matches/PolicyMatchRunner.h>
#include <RocketForgeLearner/Ratings/SkillTrackerConfig.h>
#include <RocketForgeLearner/Versions/PolicyVersionManager.h>

#include <RLGymCPP/EnvSet/EnvSet.h>

#include <vector>

namespace RocketForge {

	/** Skill games that belong together, such as one mode's rating games. A SkillMatchRun plays several sets at once. */
	class SkillGameSet {
	public:
		virtual ~SkillGameSet() = default;

		/**
		 * Appends games while fewer than target of this set's are in flight; inFlight of them already are.
		 * A task's models are SkillMatchRun::AddPlayer indices, and its last user value belongs to the run.
		 */
		virtual void AddGames(std::vector<PolicyMatchTask>& tasks, int inFlight, int target) = 0;

		/** Whether AddGames can add more now or as slots free up. It may turn true again when one of the set's games finishes. */
		virtual bool HasMoreGames() const = 0;

		/** Counts one of the set's finished games. */
		virtual void OnFinished(const PolicyMatchFinish& finish) = 0;

		/** Whether the set needs no more results. The run ends once every set is complete, dropping the games still in flight. */
		virtual bool IsComplete() const = 0;
	};

	/**
	 * Plays sets of skill games in one match run, whatever their modes, so a few long games don't leave the arenas idle.
	 * It borrows its config, players' networks and sets, which must outlive Play.
	 */
	class SkillMatchRun {
	public:
		/** Its games play in envSetConfig's environment, under config's arena count and no-score limit. */
		SkillMatchRun(const RLGC::EnvSetConfig& envSetConfig, const SkillTrackerConfig& config, const torch::Device& device);

		/**
		 * Returns the model index that the player's games use in their tasks.
		 * A network that plays through the learner's components keeps one index across modes, so its cars are inferred together.
		 */
		int AddPlayer(const FixedSeriesOpponent& player);

		/** Adds a set for Play. Its games' models must be players of this run. */
		void AddGameSet(SkillGameSet& games);

		/**
		 * Whether a player acts on the learner's ticks.
		 * A run with any that doesn't is slower, since it steps to each player's decisions.
		 */
		static bool SharesLearnerTiming(const FixedSeriesOpponent& player, const RLGC::EnvSetConfig& envSetConfig);

		/** Plays every set to completion and returns where the time went. */
		PolicyMatchTiming Play();

	private:
		const RLGC::EnvSetConfig& _envSetConfig;
		const SkillTrackerConfig& _config;
		torch::Device _device;
		std::vector<PolicyMatchRuntime> _runtimes;
		std::vector<SkillGameSet*> _gameSets;
		bool _needsIndependentTiming = false;
	};
}
