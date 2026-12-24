#pragma once

#include <optional>

#include <torch/torch.h>
#include <RocketForgeInference/Networks/NetworkSet.h>

#include <cstdint>
#include <string>
#include <vector>

namespace RocketForge {
	class Model;

	/** Selects exact graph shapes or reusable power-of-two graph capacities. */
	enum class CudaGraphBatchPolicy {
		Exact,
		PowerOfTwo
	};

	struct CudaGraphStats {
		uint64_t captures = 0;
		uint64_t replays = 0;
		uint64_t persistentInputReplays = 0;
		uint64_t fallbacks = 0;
		uint64_t captureFailures = 0;
		uint64_t variantLimitFallbacks = 0;
		uint64_t cacheEntries = 0;
	};

	class ModelManager {
	public:
		/** Splits the value encoder and first half of the hidden layers from a critic, leaving the private tail in head. */
		static std::optional<ModelConfig> SplitValueTrunk(ModelConfig& head);

		/**
		 * The critic's predictions [samples × value heads], read as readout names: the critic networks' mean, or the histogram head.
		 * Optionally sums their disagreement over all output cells: (2/N) Σ_k |v_k − mean| per cell, |v_1 − v_2| for two networks.
		 */
		static torch::Tensor InferCriticHeads(
			torch::Tensor obs,
			const RocketForge::NetworkSet& models,
			torch::Tensor* disagreementSum = nullptr,
			const RocketForge::CriticReadout& readout = {}
		);

		/**
		 * The expected value of the softmax over the last dimension of logits, taken at centers.
		 * The last dimension is kept with size 1.
		 */
		static torch::Tensor HistogramReadout(const torch::Tensor& logits, const torch::Tensor& centers);

		/** The bins + 1 evenly spaced bin edges from -support to support, as float32 on the device. */
		static torch::Tensor HistogramEdges(int bins, float support, torch::Device device);

		/** The midpoint of each pair of neighboring edges, so one fewer value than edges. */
		static torch::Tensor HistogramCenters(const torch::Tensor& edges);

		/** Creates a uniform-output head without consuming the training initialization sequence. */
		static std::unique_ptr<Model> MakeHistogramHead(ModelConfig config, int bins, torch::Device device);

		/**
		 * Replays sharing a graph serialize access to its buffers and return owning results.
		 * Keep model weights stable during inference and retire cached graphs before destroying their models.
		 * inputsHavePersistentStorage requires live CUDA allocations at the recorded addresses for every replay.
		 * The caller can refresh their contents in place.
		 */
		static torch::Tensor InferPolicyProbsFromModels(
			const RocketForge::NetworkSet& models,
			torch::Tensor obs,
			torch::Tensor actionMasks,
			float temperature,
			float minActionProbability = 0,
			bool useCudaGraph = false,
			CudaGraphBatchPolicy cudaGraphBatchPolicy = CudaGraphBatchPolicy::PowerOfTwo,
			bool inputsHavePersistentStorage = false
		);

		/**
		 * Returns the chosen actions and, when requested, their log probabilities under the policy,
		 * and each row's entropy in nats (see PolicyEntropy), all from the same forward.
		 */
		static void InferActionsFromModels(
			const RocketForge::NetworkSet& models,
			torch::Tensor obs,
			torch::Tensor actionMasks,
			bool deterministic,
			float temperature,
			torch::Tensor* outActions,
			torch::Tensor* outLogProbs,
			float minActionProbability = 0,
			bool useCudaGraph = false,
			CudaGraphBatchPolicy cudaGraphBatchPolicy = CudaGraphBatchPolicy::PowerOfTwo,
			bool inputsHavePersistentStorage = false,
			std::optional<at::Generator> actionGenerator = std::nullopt,
			torch::Tensor* outEntropies = nullptr
		);

		/** Evaluation inference with padded rows excluded from decisions and a bounded cache of shrinking batch shapes. */
		static void InferActionsFromModelsValidRows(
			const RocketForge::NetworkSet& models,
			torch::Tensor obs,
			torch::Tensor actionMasks,
			bool deterministic,
			float temperature,
			torch::Tensor* outActions,
			torch::Tensor* outLogProbs,
			float minActionProbability,
			bool useCudaGraph,
			CudaGraphBatchPolicy batchPolicy,
			bool persistentStorage,
			int64_t validRows,
			std::optional<at::Generator> actionGenerator = std::nullopt
		);

		/** Returns the tensor row capacity used by the requested CUDA-graph batch policy. */
		static int64_t GetCudaGraphBatchCapacity(
			int64_t batchSize,
			CudaGraphBatchPolicy cudaGraphBatchPolicy);

		/** Frees any cached CUDA graphs captured from this model. Called automatically when a Model is destroyed. */
		static void ReleaseCudaGraphs(const Model* model);

		/** Changes whenever cached graphs are released, so a caller's own graph over a model's weights must be captured again. */
		static uint64_t CudaGraphGeneration();

		/** Reserves one fused sampler launch per row of a contiguous CPU int64 [launches, 2] seed/offset buffer. */
		static void ReserveActionSampleRng(const torch::Device& device, const torch::Tensor& hostRng);

		/**
		 * True when SampleActionsInto can pick actions for rows with these masks.
		 * wide also takes action spaces up to MaxWideSampleActions, wider than InferActionsFromModels samples in one kernel,
		 * so a caller that must match InferActionsFromModels' draws leaves it off.
		 */
		static bool CanSampleActionsInto(const torch::Tensor& actionMasks, bool wide = false);

		/** The most actions CanSampleActionsInto takes with wide; 0 without the fused sampler. */
		static int MaxWideSampleActions();

		/**
		 * Samples actions and their log probabilities with the same forward shape and random draws as InferActionsFromModels.
		 * Never synchronizes, so a caller can capture it inside its own CUDA graph.
		 * Requires CanSampleActionsInto. An optional device seed/offset pair supplies draws reserved by the caller.
		 * When entropies is non-null, it also receives each row's entropy in nats (see PolicyEntropy).
		 */
		static void SampleActionsInto(
			const RocketForge::NetworkSet& models,
			const torch::Tensor& obs,
			const torch::Tensor& actionMasks,
			bool deterministic,
			float temperature,
			float minActionProbability,
			torch::Tensor& actions,
			torch::Tensor& logProbs,
			const torch::Tensor& sampleRng = {},
			torch::Tensor* entropies = nullptr
		);

		/**
		 * Picks one action per row of logits from the distribution InferActionsFromModels builds, in one fused kernel.
		 * Never synchronizes, so a caller can capture it inside its own CUDA graph.
		 * Requires CanSampleActionsInto. An optional device seed/offset pair supplies draws reserved by the caller.
		 */
		static void SampleLogitsInto(
			const torch::Tensor& logits,
			const torch::Tensor& actionMasks,
			bool deterministic,
			float temperature,
			float minActionProbability,
			torch::Tensor& actions,
			const torch::Tensor& sampleRng = {}
		);

		static CudaGraphStats GetCudaGraphStats();
		static void ResetCudaGraphStats();
		static void ClearCudaGraphCache();

		/**
		 * Frees the memory pools of destroyed CUDA graphs, and every other cached block,
		 * in LibTorch's device allocator and its pinned-host allocator.
		 * A graph's pools outlive it in both allocators until this runs.
		 * Does nothing without CUDA.
		 */
		static void FreeDestroyedCudaGraphPools();
	};
} // namespace RocketForge
