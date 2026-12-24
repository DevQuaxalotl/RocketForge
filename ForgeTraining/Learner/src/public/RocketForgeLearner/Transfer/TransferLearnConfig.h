#pragma once

#include <RocketForgeLearner/Transfer/TransferEvaluationConfig.h>

#include <RocketForgeInference/Core/Framework.h>
#include <RocketForgeInference/Networks/ModelConfig.h>
#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>

class Agent;

namespace RocketForge {

	typedef std::function<RLGC::ObsBuilder*()> MakeObsFn;
	typedef std::function<RLGC::ActionParser*()> MakeActFn;

	typedef std::function<std::vector<int>(const RLGC::Player&, const RLGC::GameState&)> MapActionsFn;

	struct TransferLearnConfig : TransferEvaluationConfig {
		/** Constructs one teacher observation builder per arena. Arenas run theirs at the same time, so builders must not share mutable state. */
		MakeObsFn makeOldObsFn;

		/** Constructs one teacher action parser per arena. Arenas run theirs at the same time, so parsers must not share mutable state. */
		MakeActFn makeOldActFn;

		/**
		 * One teacher index per student action, or -1 for an unmapped student action.
		 * Indices may vary by state; nonnegative indices must be unique within a row.
		 * Transfer compares distributions conditional on actions legal for both parsers.
		 * Unmapped actions receive no direct loss gradient.
		 * Omit for identical action order.
		 * Only one thread calls it.
		 */
		MapActionsFn mapActsFn = nullptr;

		/** The teacher's networks, used only when teacherAgent is null. */
		PartialModelConfig oldPolicyConfig;

		/** Leave unset when the teacher has no shared head. */
		PartialModelConfig oldSharedHeadConfig;

		/** The folder holding the teacher's model files and its RUNNING_STATS.json. */
		std::filesystem::path oldModelsPath;

		std::shared_ptr<const Agent> teacherAgent;
		const Agent* studentAgent = nullptr;
		std::vector<int> evaluationTeamSizes;

		/**
		 * Names the teacher checkpoint, so a resumed transfer can check that it continues with the same teacher.
		 * Empty uses oldModelsPath.
		 */
		std::string teacherIdentity;

		/**
		 * The teacher's saved observation statistics are applied
		 * with each mean clamped to ±teacherMaxObsMean and each standard deviation floored at teacherMinObsStd.
		 */
		float teacherMaxObsMean = 3.f;
		float teacherMinObsStd = .1f;

		/** The sampling temperature and per-action probability floor of the teacher's policy. */
		float teacherTemperature = 1.f;
		float teacherProbabilityFloor = 0.f;

		/** Number of fresh transfer player decisions over which student episode control rises linearly from 0% to 100%. */
		static constexpr uint64_t FADE_TIMESTEPS = 1'000'000'000;
		static_assert(FADE_TIMESTEPS > 0);

		static double StudentShare(uint64_t collected) {
			return static_cast<double>(std::min(collected, FADE_TIMESTEPS)) / FADE_TIMESTEPS;
		}

		/** The transfer optimizer's learning rate, which replaces the stage's policy learning rate while transfer runs. */
		float lr = 3e-4f;

		/** Number of paired observation rows collected per update (whole environment steps). */
		int batchSize = 50'000;

		/**
		 * The most rows evaluated at once; zero uses as many as fit in the device's memory.
		 * It only changes speed and floating-point rounding, because an optimizer step accumulates all its microbatches.
		 */
		int microBatchSize = 0;

		int epochs = 3;

		/** Optimizer steps per epoch, each on an equal share of the batch's labeled rows; fewer when there are fewer labeled rows. */
		int stepsPerEpoch = 8;

		/** The share of reverse KL in the KL loss; applies only with useKLDiv. */
		float reverseKlFraction = 0.15f;

		/** Learn the teacher's top shared legal action with cross-entropy; takes priority over useKLDiv. */
		bool useHardActionLabels = false;

		/** Bidirectional categorical KL over the shared legal actions. */
		bool useKLDiv = true;

		float lossScale = 1.f;

		/** Positive exponent applied per row (KL/cross-entropy), or per action (absolute error). */
		float lossExponent = 1.f;
	};
}
