#pragma once

#include "EntropyGradientEstimate.h"
#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <vector>

namespace RocketForge {
	struct PolicyUpdateState;

	struct EntropyDecision {
		/** +1 raises the coefficient, -1 lowers it, 0 holds it because the ratio range straddles the target. */
		int direction = 0;

		/** True when an entropy gate blocked the move in direction, so the coefficient holds. */
		bool gated = false;

		/** True when the window's estimate can't bound the ratio, so the coefficient holds. */
		bool invalidWindow = false;

		/** Bounds of the refinement / √perpendicular² ratio, two standard errors either side of the estimate. */
		double lowerRatio = 0;
		double upperRatio = 0;

		double proposedCoefficient = 0;
	};

	/**
	 * Proposes the next coefficient, moving only when the whole estimated ratio range lies on one side of the target.
	 * Returns used unchanged when the estimate is invalid, entropy is non-finite, the range straddles the target, or a gate blocks the move.
	 * The step scales with the update's timesteps, so the rate per timestep doesn't depend on batch size,
	 * until the cap of 5% per update binds.
	 * At the default gain and full error that happens above about eight million timesteps per update,
	 * and larger updates then move the coefficient more slowly per timestep.
	 * entropy is the share-of-maximum entropy the gates compare, as EntropyControllerConfig::maxEntropy describes.
	 */
	EntropyDecision DecideEntropyCoefficient(
		const EntropyControllerConfig& config,
		double used,
		double entropy,
		const EntropyGradientEstimate& estimate,
		double timesteps
	);

	/**
	 * Steers the entropy coefficient of each team size on its own, from that team size's rows alone,
	 * because one policy that trains several team sizes settles each at its own entropy under a shared coefficient.
	 * Each team size has its own window, decisions and gates.
	 * A rollout of one team size, or one without team sizes, is controlled as one group of every row.
	 */
	class EntropyController {
	public:
		/** Decisions start once the window holds this share of its timesteps, and at least MIN_WINDOW_UPDATES estimates. */
		static constexpr double MIN_WINDOW_FILL = 0.25;
		static constexpr int MIN_WINDOW_UPDATES = EntropyControllerConfig::MIN_WINDOW_UPDATES;

		/**
		 * Starts each team size from its own Entropy Scale when the stage sets one, otherwise from Entropy Scale,
		 * clamped to the bounds; the settings must pass AlgorithmValidationError.
		 */
		explicit EntropyController(const LearnerConfig& config);

		/** The coefficient of the only team size in control, or the mean over several, which then each use their own. */
		double Coefficient() const;

		/** The coefficient of the team size with this many players, which is 0 for rows without team sizes. */
		double CoefficientFor(int players) const;

		/**
		 * Takes the team sizes this rollout's rows hold, from their player counts, as the ones it controls.
		 * An uneven matchup belongs to its larger team's size (see EntropyModePlayers).
		 * Returns each row's coefficient when there are several team sizes,
		 * and undefined for one, whose coefficient Coefficient() gives to every row.
		 */
		torch::Tensor RowCoefficients(const torch::Tensor& playerCounts);

		/** Measures the first epoch's batches before PPO changes any policy weights; recordings replay its chunks when given. */
		void Observe(
			const ExperienceTensors& rollout,
			const std::vector<ExperienceTensors>& batches,
			NetworkSet& models,
			const LearnerConfig& config,
			Report& report,
			PolicyUpdateState* recordings = nullptr
		);

		/**
		 * Saves each team size's coefficient and window of per-update estimates, or loads them.
		 * In adaptive mode, coefficients an adaptive run calibrated for the same policy (see PolicyCheckpointIdentity) are restored,
		 * clamped to the current bounds, whatever the stage, segment or settings;
		 * a saved block or coefficient that is not restored is logged with the reason.
		 * The windows are restored only from a checkpoint of the same training segment,
		 * because a new segment can train toward different rewards; they are trimmed to the current window size.
		 * A learner without a segment, such as in a test, matches only checkpoints saved without one.
		 * Each coefficient goes to the team size it was saved for; the others start as in a new run.
		 * A checkpoint that doesn't say which team size it controlled gives its coefficient to every team size,
		 * and its window only to a rollout of one team size.
		 */
		void SerializeCheckpoint(JsonArchive& ar, const std::string& identity);

		/** Empties every window and puts the coefficients back to their configured starting values. */
		void Reset();

	private:
		struct TeamControl {
			double coefficient = 0;
			std::deque<EntropyWindowSample> window;
			double windowTimesteps = 0;
			uint64_t invalidWindows = 0;

			/** Whether the coefficient came from a checkpoint, so team sizes that replace this group start from it. */
			bool restored = false;
		};

		/** The coefficient a team size starts from: its own Entropy Scale when the stage sets one, otherwise Entropy Scale. */
		double StartingCoefficient(int players) const;

		/** Adds one update's estimate and drops the oldest ones beyond the window's timesteps, keeping at least MIN_WINDOW_UPDATES. */
		void AddToWindow(TeamControl& team, const EntropyWindowSample& sample) const;

		/** Measures one team size's rows, or every row when players is 0, then decides that team size's next coefficient. */
		void ObserveTeam(
			TeamControl& team,
			int players,
			const std::string& suffix,
			const ExperienceTensors& rollout,
			const std::vector<ExperienceTensors>& batches,
			NetworkSet& models,
			const LearnerConfig& config,
			Report& report,
			PolicyUpdateState* recordings
		);

		/** Decides from the window's estimate and reports the estimate and decision; suffix names the team size, or is empty for one group. */
		EntropyDecision Evaluate(
			TeamControl& team,
			const EntropyGradientEstimate& estimate,
			double entropy,
			double timesteps,
			const std::string& suffix,
			Report& report
		);

		EntropyControllerConfig _settings;
		std::string _segmentId;
		double _initialCoefficient;
		std::map<int, double> _teamStarts;

		/** Keyed by the player count of each mode; 0 holds every row before team sizes are known, or when rows have none. */
		std::map<int, TeamControl> _teams;

		/** The team sizes the latest rollout held; each reports under its own label when there are several. */
		std::vector<int> _active;
	};
}
