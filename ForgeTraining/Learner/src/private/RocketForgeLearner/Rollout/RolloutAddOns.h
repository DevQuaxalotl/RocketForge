#pragma once

#include "RolloutGrid.h"

#include <optional>
#include <span>

namespace RocketForge {
	class ExperienceBuffer;
	class ReachRewardMass;
	class Learner;
	class PPOLearner;
	struct Report;
	struct RolloutAdvantages;
	struct RolloutValues;
}

namespace RLGC {
	struct EnvSet;
}

namespace RocketForge {
	struct LearnerConfig;
	class OpponentSlots;
	class RolloutConsumer;

	/**
	 * Per-collector hooks for optional rollout fields.
	 * Segments finish in player order because reach targets use a shared RNG.
	 */
	class RolloutAddOns {
	public:
		/** Writes optional fields into grid, which the step job owns and which outlives the add-ons. */
		RolloutAddOns(RocketForge::Learner& learner, OpponentSlots& opponents, RolloutGrid& grid);
		~RolloutAddOns();

		/** Declares the goal critic's label, and those of a bot's add-ons, on the grid. */
		void DeclareLabels();

		/** Chooses the optional columns for the coming rollout, and decides whether reach rows are scored. */
		RolloutGrid::Fields Fields(bool recordRowKeys);
		bool NeedsArenaIndices() const;
		bool NeedsSegments() const;

		/** True when a consumer reads RolloutAdvantages::scaledRewards. */
		bool NeedsScaledRewards() const;

		/** Valid once Fields() has run for the coming rollout. */
		bool WritesRows() const;

		/** Appends the player's current achieved goals to its open reach segment. */
		void ObservePlayer(int player, RolloutTrajectory& column) const;

		/** Records this step's reach touches and label values at the grid row. */
		void WriteRow(
			int arena,
			int player,
			size_t row,
			int64_t stepsPerColumn,
			std::optional<RocketSim::Team> concedingTeam,
			RolloutTrajectory& trajectory
		) const;

		/**
		 * Closes the player's reach segment and takes its target seed.
		 * CutSegments builds its targets, or invalid markers when no step in it is valid.
		 */
		void FinishSegment(int player, RolloutTrajectory& column);

		/**
		 * FinishSegment without the seed, for the player's row in the grid's row-major layout.
		 * Safe on workers for different players; true when SeedClosedSegment must then take the segment's seed.
		 */
		bool CloseSegment(int player, RolloutTrajectory& column, int64_t row);

		/** Takes the target seed of the column's last closed segment, in the order FinishSegment would. */
		void SeedClosedSegment(RolloutTrajectory& column);

		/**
		 * Closes each player's final segment and writes its column of targets directly into staged.
		 * columns holds one column per player.
		 */
		void CutSegments(std::span<RolloutTrajectory> columns, RolloutTrajectory& staged);

		/**
		 * Scores the reach gate for the finished rollout and stores its factors when the gate is enabled.
		 * Does nothing without recorded touches.
		 */
		void FinishRollout(RolloutTrajectory& rollout, RocketForge::Report& report);

		/**
		 * Copies the reach targets into tensors, and applies the reach gate to whichever reward form the critic trains on:
		 * the gated share of positive reward leaves tensors.rewards, or the gated heads of tensors.headRewards are scaled.
		 */
		void ReadFields(RolloutTrajectory& steps, RocketForge::RolloutTensors& tensors, RocketForge::Report& report) const;

		/** Adds the rewards of a bot's add-ons to tensors.rewards. Runs before the advantages, which train on the sum. */
		void AddRewards(
			const CollectedRollout& rollout,
			RocketForge::RolloutTensors& tensors,
			const RocketForge::RolloutValues& values,
			RocketForge::Report& report
		) const;

		void StoreExperienceRows(
			const RocketForge::RolloutTensors& tensors,
			const RocketForge::RolloutAdvantages& advantages,
			RocketForge::ExperienceBuffer& experience
		) const;

		void Prepare(
			const RocketForge::RolloutTensors& tensors,
			const RocketForge::RolloutAdvantages& advantages,
			RocketForge::ExperienceBuffer& experience,
			RocketForge::Report& report
		) const;

		/** The main critic observes its own targets before a goal advantage changes the policy signal. */
		void AdjustAdvantages(
			const CollectedRollout& rollout,
			const RocketForge::RolloutTensors& tensors,
			const RocketForge::RolloutValues& values,
			RocketForge::RolloutAdvantages& advantages,
			RocketForge::Report& report
		) const;

	private:
		RocketForge::Learner& _learner;
		RocketForge::PPOLearner& _ppo;
		const LearnerConfig& _config;
		RLGC::EnvSet& _envSet;
		OpponentSlots& _opponents;
		RolloutGrid& _grid;
		std::optional<RolloutLabel> _goalLabel;
		std::vector<RolloutLabel> _addOnLabels;
		std::vector<std::unique_ptr<RolloutConsumer>> _consumers;

		/** Registered with the EnvSet while the scalar gate can remove reward; null otherwise. */
		std::unique_ptr<RocketForge::ReachRewardMass> _reachMass;
		bool _scoreReach = false;
	};
}
