#pragma once

#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/BasicTypes/Action.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

class Agent; // global namespace; see RocketForgeInference/Agents/Agent.h

namespace RocketForge {
	class NetworkSet;

	/**
	 * Plays one policy outside training, from built observations to actions.
	 * Every Infer function samples from the policy's softmax at the given temperature,
	 * or with deterministic set picks the most likely action, which temperature doesn't change.
	 */
	struct InferUnit {
		int obsSize;

		/** Not owned; the owner keeps it alive and resets it before the first inference of each episode. */
		RLGC::ObsBuilder* obsBuilder;

		/** Not owned; the owner keeps it alive. */
		RLGC::ActionParser* actionParser;

		std::unique_ptr<RocketForge::NetworkSet> models;
		bool useGPU;

		/** NetworkInferenceSettings::minActionProbability to sample with. Deterministic picks don't depend on it. */
		float minActionProbability = 0;

		/** Stores obs, masks, and policy probabilities for optional RLBot analysis. */
		bool captureDiagnostics = false;
		std::vector<float> lastObs;
		std::vector<uint8_t> lastActionMasks;
		std::vector<float> lastActionProbs;
		int lastBatchSize = 0;

		/**
		 * Builds models via the agent's own MakeInferenceNetworks override so scripted imported inference policies load correctly,
		 * then loads them from modelsFolder. Stops the program when either step fails.
		 */
		InferUnit(
			RLGC::ObsBuilder* obsBuilder,
			int obsSize,
			RLGC::ActionParser* actionParser,
			const Agent& agent,
			std::filesystem::path modelsFolder,
			bool useGPU
		);

		~InferUnit();

		std::vector<RLGC::Action> BatchInferActions(
			const std::vector<RLGC::Player>& players,
			const std::vector<RLGC::GameState>& states,
			bool deterministic,
			float temperature = 1
		);

		int InferActionIndex(const RLGC::Player& player, const RLGC::GameState& state, bool deterministic, float temperature = 1);

		/** Throws std::invalid_argument when players and states differ in length. */
		std::vector<int> BatchInferActionIndices(
			const std::vector<RLGC::Player>& players,
			const std::vector<RLGC::GameState>& states,
			bool deterministic,
			float temperature = 1
		);

		/**
		 * Batches player indices against one shared state, preserving the supplied order.
		 * Throws std::out_of_range for an index outside state.players.
		 */
		std::vector<int> BatchInferActionIndices(
			const std::vector<unsigned>& indices,
			const RLGC::GameState& state,
			bool deterministic,
			float temperature = 1
		);

		/**
		 * Infers from already-built rows: obs is [batchSize x obsSize], actionMasks is [batchSize x action amount].
		 * Bypasses this unit's obsBuilder, so callers that keep their own per-arena builders (e.g. an EnvSet) can batch directly.
		 */
		std::vector<int> BatchInferActionIndicesFromObs(
			const std::vector<float>& obs,
			const std::vector<uint8_t>& actionMasks,
			int batchSize,
			bool deterministic,
			float temperature = 1
		);

	private:
		std::vector<int> InferRows(
			const std::vector<const RLGC::Player*>& players,
			const std::vector<const RLGC::GameState*>& states,
			bool deterministic,
			float temperature
		);
	};
}
