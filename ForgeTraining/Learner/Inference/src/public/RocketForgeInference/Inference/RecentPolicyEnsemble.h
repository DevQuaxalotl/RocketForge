#pragma once

#include <RocketForgeInference/Core/Framework.h>

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <optional>

namespace RocketForge {
	class NetworkSet;
}

namespace RocketForge {

	/** Runtime counters for fixed-slot recent-policy ensemble inference. */
	struct RecentPolicyEnsembleStats {
		uint64_t captures = 0;
		uint64_t replays = 0;
		uint64_t fallbacks = 0;
		uint64_t captureFailures = 0;
		uint64_t weightCopies = 0;
		uint64_t graphEntries = 0;
		uint64_t graphEvictions = 0;
		uint64_t actualRows = 0;
		uint64_t evaluatedRows = 0;
	};

	/**
	 * Runs several architecture-compatible frozen policies as one fixed-slot batched
	 * network. Slot parameter storage never moves, so CUDA graphs remain valid when
	 * a new policy is copied into a draining slot.
	 */
	class RecentPolicyEnsemble {
	public:
		/**
		 * An unset perSlotInference enables per-slot inference exactly when the policy uses attention.
		 * The choice is made at the first SetSlot.
		 */
		explicit RecentPolicyEnsemble(int slotCount, std::optional<bool> perSlotInference = std::nullopt);

		/** Fixed by the first SetSlot, so false before it. */
		bool UsesPerSlotInference() const;

		/** Total fixed policy slots in this ensemble. */
		int SlotCount() const;

		~RecentPolicyEnsemble();

		RecentPolicyEnsemble(const RecentPolicyEnsemble&) = delete;
		RecentPolicyEnsemble& operator=(const RecentPolicyEnsemble&) = delete;

		/** Changes when a slot gains, loses or replaces the normalization buffer captured by an external graph. */
		uint64_t InputLayoutGeneration() const;

		bool IsInitialized() const;

		/** Whether models match the architecture that the first SetSlot fixed. False before that call. */
		bool IsCompatible(const RocketForge::NetworkSet& models) const;

		/** Copies the policy into slot. The first call fixes the architecture. Throws on a bad slot or an architecture mismatch. */
		void SetSlot(int slot, const RocketForge::NetworkSet& models);

		/** Inputs are [active-slot, rows-per-slot, feature/action]. */
		torch::Tensor InferPolicyProbs(
			torch::Tensor obs,
			torch::Tensor actionMasks,
			float temperature,
			float minActionProbability = 0,
			bool useCudaGraph = false);

		void InferActions(
			torch::Tensor obs,
			torch::Tensor actionMasks,
			bool deterministic,
			float temperature,
			torch::Tensor* outActions,
			float minActionProbability = 0,
			bool useCudaGraph = false);

		/**
		 * Returns the [slot, row, action] policy logits of obs, which is [row, feature], for each slot whose bit is set in slots.
		 * Every other slot shares the first set slot's logits, so a caller reads only rows that a set slot controls.
		 * Under CUDA graph capture the set slots of a per-slot ensemble run side by side on separate streams.
		 * Throws when slots names no slot, a slot past the last, or an empty slot.
		 */
		torch::Tensor SlotLogits(const torch::Tensor& obs, uint32_t slots);

		/**
		 * Returns the [activeSlot, row, action] policy logits of obs, which is [activeSlot, row, feature],
		 * running each slot whose bit is set in slots only on its own slice of obs in ascending slot bit order.
		 * Under CUDA graph capture the set slots of a per-slot ensemble run side by side on separate streams.
		 * Throws when slots names no slot, a slot past the last, an empty slot, or when obs.size(0) mismatches popcount(slots).
		 */
		torch::Tensor PackedSlotLogits(const torch::Tensor& obs, uint32_t slots);

		RecentPolicyEnsembleStats GetStats() const;
		void ResetStats();

	private:
		enum class Output { Probabilities, Greedy, Sampled };
		torch::Tensor Infer(torch::Tensor obs, torch::Tensor masks, float temperature, float minProbability, bool useGraph, Output output);
		struct Impl;
		std::unique_ptr<Impl> impl;
	};
}
