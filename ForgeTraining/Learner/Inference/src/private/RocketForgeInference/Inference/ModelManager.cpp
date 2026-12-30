#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Core/FrameworkTorch.h>
#include <ATen/CPUGeneratorImpl.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <RocketForgeInference/Networks/Model.h>

#include <algorithm>
#include <array>
#include <compare>
#include <atomic>
#include <cstdint>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <optional>

#ifdef RG_CUDA_SUPPORT
#include <RocketForgeInference/Inference/CudaCapture.h>
#include <RocketForgeInference/Inference/ExclusiveCudaStream.h>
#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <cuda_runtime_api.h>
#endif

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
#include <RocketForgeInference/Inference/PolicySampleKernel.cuh>
#include <RocketForgeInference/Kernels/CudaModelKernelSupport.h>
#include <ATen/cuda/CUDADataType.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <climits>
#endif

using namespace RocketForge;

namespace {
	struct AtomicCudaGraphStats {
		std::atomic<uint64_t> captures = 0;
		std::atomic<uint64_t> replays = 0;
		std::atomic<uint64_t> persistentInputReplays = 0;
		std::atomic<uint64_t> fallbacks = 0;
		std::atomic<uint64_t> captureFailures = 0;
		std::atomic<uint64_t> variantLimitFallbacks = 0;
		std::atomic<uint64_t> cacheEntries = 0;

		RocketForge::CudaGraphStats Snapshot() const {
			return {
				captures.load(std::memory_order_relaxed),
				replays.load(std::memory_order_relaxed),
				persistentInputReplays.load(std::memory_order_relaxed),
				fallbacks.load(std::memory_order_relaxed),
				captureFailures.load(std::memory_order_relaxed),
				variantLimitFallbacks.load(std::memory_order_relaxed),
				cacheEntries.load(std::memory_order_relaxed)
			};
		}

		void ResetCounters() {
			captures.store(0, std::memory_order_relaxed);
			replays.store(0, std::memory_order_relaxed);
			persistentInputReplays.store(0, std::memory_order_relaxed);
			fallbacks.store(0, std::memory_order_relaxed);
			captureFailures.store(0, std::memory_order_relaxed);
			variantLimitFallbacks.store(0, std::memory_order_relaxed);
		}
	};

	AtomicCudaGraphStats g_graphStats = {};
	std::atomic<uint64_t> g_graphGeneration = 0;
	// Power-of-two buckets start at 16 rows. A per-policy variant cap bounds cache
	// growth without forcing large training-inference batches back to eager mode.
	constexpr int64_t MIN_CUDA_GRAPH_BATCH_BUCKET = 16;
	constexpr size_t MAX_CUDA_GRAPH_VARIANTS_PER_POLICY = 8;
	constexpr bool LOW_PRIORITY = false;

	int64_t ResolveCudaGraphBatchCapacity(int64_t batchSize, RocketForge::CudaGraphBatchPolicy batchPolicy) {
		if (batchSize <= 0)
			return 0;
		if (batchPolicy == RocketForge::CudaGraphBatchPolicy::Exact)
			return batchSize;

		int64_t bucketSize = MIN_CUDA_GRAPH_BATCH_BUCKET;
		while (bucketSize < batchSize && bucketSize <= INT64_MAX / 2)
			bucketSize *= 2;

		return bucketSize >= batchSize ? bucketSize : batchSize;
	}

	enum class GraphOutput { Probabilities, Greedy, CompactGreedy, Sampled };

	// Versions move as the registry grows. Heap-stable model addresses keep captured graphs tied to their weights.
	struct GraphKey {
		const RocketForge::Model* sharedHeadModel = nullptr;
		const RocketForge::Model* policyModel = nullptr;
		int64_t batchBucketSize = 0;
		int obsSize = 0;
		int numActions = 0;
		int deviceIndex = 0;
		GraphOutput output = GraphOutput::Probabilities;
		bool logProbs = false, entropies = false;
		bool fp16 = false;
		float temperature = 1;
		float minActionProbability = 0;
		c10::ScalarType obsType = torch::kFloat;
		c10::ScalarType maskType = torch::kUInt8;
		uintptr_t persistentObsStorage = 0;
		uintptr_t persistentMaskStorage = 0;

		// Views can start at the same address and expose different rows to the captured kernels.
		std::array<int64_t, 4> persistentStrides = {};

		auto operator<=>(const GraphKey&) const = default;
	};

	torch::Tensor PolicyLogits(const NetworkSet& models, torch::Tensor obs) {
		RocketForge::AutocastGuard autocast(models.Inference().fp16 && obs.is_cuda(), at::kHalf);
		return models.Policy().Forward(models.SharedFeatures(std::move(obs)));
	}

	torch::Tensor InferPolicyProbsFromModelsEager(
		const NetworkSet& models,
		torch::Tensor obs,
		torch::Tensor actionMasks,
		float temperature,
		float minActionProbability
	) {
		const torch::Tensor logits = PolicyLogits(models, std::move(obs)).to(torch::kFloat);
		return RocketForge::PolicyProbsFromLogits(logits, actionMasks, temperature, minActionProbability);
	}

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	constexpr uint64_t PHILOX_VALUES_PER_LAUNCH = 4;

	at::PhiloxCudaState ReserveSamplerDraws(const torch::Device& device, int launches) {
		// Each sampler draws one Philox block per row, using the row as the independent subsequence.
		auto generator = at::cuda::detail::getDefaultCUDAGenerator(device.index());
		const std::lock_guard lock(generator.mutex());
		return at::check_generator<at::CUDAGeneratorImpl>(generator)->philox_cuda_state(PHILOX_VALUES_PER_LAUNCH * launches);
	}
#endif

	/** Whether SampleFused can pick actions for rows with these masks. */
	bool CanSampleFused(const torch::Tensor& actionMasks, bool wide = false) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
		const int64_t maxActions = wide ? RocketForge::POLICY_SAMPLE_MAX_WIDE_ACTIONS : RocketForge::POLICY_SAMPLE_MAX_ACTIONS;
		return actionMasks.is_cuda() && actionMasks.dim() == 2 && actionMasks.size(1) > 0 && actionMasks.size(1) <= maxActions &&
			actionMasks.size(0) <= INT_MAX && (actionMasks.scalar_type() == torch::kUInt8 || actionMasks.scalar_type() == torch::kBool) &&
			RocketForge::CudaModelKernelAvailable<RocketForge::PolicySampleKernelStatus>(actionMasks.device(), "policy sampler");
#else
		return false;
#endif
	}

	/**
	 * Picks one action per row from the distribution PolicyProbsFromLogits builds, in one kernel instead of a LibTorch operator per step.
	 * Draws come from the device's default generator, so a captured graph draws fresh actions on every replay.
	 * When entropies is non-null, it also receives each row's entropy in nats (see PolicyEntropy).
	 * Requires CanSampleFused.
	 */
	void SampleFused(
		torch::Tensor logits,
		torch::Tensor actionMasks,
		float temperature,
		float minActionProbability,
		bool greedy,
		bool compact,
		torch::Tensor& actions,
		torch::Tensor* logProbs,
		torch::Tensor* entropies,
		const torch::Tensor& sampleRng = {}
	) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
		TORCH_CHECK(
			logits.dim() == 2 && logits.sizes() == actionMasks.sizes() && logits.device() == actionMasks.device(),
			"Policy logits ",
			logits.sizes(),
			" on ",
			logits.device(),
			" don't match action masks ",
			actionMasks.sizes(),
			" on ",
			actionMasks.device()
		);

		c10::cuda::CUDAGuard guard(logits.device());
		const auto type = logits.scalar_type();
		if (logits.stride(1) != 1 || (type != at::kFloat && type != at::kHalf && type != at::kBFloat16))
			logits = logits.to(torch::kFloat).contiguous();
		if (actionMasks.stride(1) != 1)
			actionMasks = actionMasks.contiguous();

		const int rows = static_cast<int>(logits.size(0));
		const int numActions = static_cast<int>(logits.size(1));
		TORCH_CHECK(numActions <= RocketForge::POLICY_SAMPLE_MAX_WIDE_ACTIONS, "Too many actions for the fused policy sampler");
		const auto options = logits.options();
		actions = torch::empty({rows}, options.dtype(compact ? torch::kInt32 : torch::kLong));
		const torch::Tensor chosenLogProbs = logProbs ? torch::empty({rows}, options.dtype(torch::kFloat)) : torch::Tensor();
		if (logProbs)
			*logProbs = chosenLogProbs;
		const torch::Tensor rowEntropies = entropies ? torch::empty({rows}, options.dtype(torch::kFloat)) : torch::Tensor();
		if (entropies)
			*entropies = rowEntropies;

		// A launch needs at least one block.
		if (rows == 0)
			return;

		const RocketForge::PolicySampleBatch batch = {
			logits.data_ptr(),
			at::cuda::ScalarTypeToCudaDataType(logits.scalar_type()),
			logits.stride(0),
			static_cast<const uint8_t*>(actionMasks.data_ptr()),
			actionMasks.stride(0),
			rows,
			numActions
		};

		RocketForge::PolicySampleRng rng;

		if (!greedy && sampleRng.defined()) {
			TORCH_CHECK(
				sampleRng.device() == logits.device() && sampleRng.scalar_type() == torch::kLong && sampleRng.is_contiguous() &&
					sampleRng.numel() == 2,
				"Expected a device seed and offset for action sampling"
			);
			const int64_t* words = sampleRng.data_ptr<int64_t>();
			rng = {0, 0, words, words + 1, 0, true};
		} else if (!greedy) {
			const auto state = ReserveSamplerDraws(logits.device(), 1);

			if (state.captured_)
				rng = {0, 0, state.seed_.ptr, state.offset_.ptr, state.offset_intragraph_, true};
			else
				rng = {state.seed_.val, state.offset_.val};
		}

		const float actionFloor = minActionProbability > 0 ? std::min(minActionProbability, 1.f / numActions) : 0.f;

		RocketForge::LaunchPolicySample(
			batch,
			temperature,
			actionFloor,
			greedy,
			rng,
			compact ? nullptr : actions.data_ptr<int64_t>(),
			compact ? actions.data_ptr<int32_t>() : nullptr,
			logProbs ? chosenLogProbs.data_ptr<float>() : nullptr,
			entropies ? rowEntropies.data_ptr<float>() : nullptr,
			c10::cuda::getCurrentCUDAStream()
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
		TORCH_CHECK(false, "The fused policy sampler was not built");
#endif
	}

#ifdef RG_CUDA_SUPPORT
	struct PolicyProbsGraph {
		torch::Tensor staticObs;
		torch::Tensor staticMasks;
		torch::Tensor staticOutput, staticLogProbs, staticEntropies;
		std::mutex replayMutex;
		std::optional<ExclusiveCudaStream> captureStream;
		at::cuda::CUDAEvent inputsReady;
		at::cuda::CUDAEvent graphDone;
		at::cuda::CUDAGraph graph;
		bool captured = false;

		/** Set by a failed run; a caller that waited for that run gives up too instead of capturing again. */
		bool failed = false;

		/** Undefined when the graph can't run this network, which then has to run without one. Throws when the device failed. */
		torch::Tensor Run(
			const NetworkSet& models,
			torch::Tensor obs,
			torch::Tensor actionMasks,
			int64_t batchBucketSize,
			float temperature,
			float minActionProbability,
			bool inputsHavePersistentStorage,
			GraphOutput output,
			torch::Tensor* logProbs,
			torch::Tensor* entropies
		) {
			std::lock_guard lock(replayMutex);
			if (failed)
				return {};

			if (!captureStream)
				captureStream.emplace(obs.device().index(), LOW_PRIORITY);
			const c10::cuda::CUDAStream stream = captureStream->Stream();
			c10::cuda::CUDAStream callerStream = c10::cuda::getCurrentCUDAStream(obs.device().index());

			// NOTE: Events preserve caller-stream ordering without forcing a host-side sync.
			inputsReady.record(callerStream);
			inputsReady.block(stream);

			c10::cuda::CUDAStreamGuard streamGuard(stream.unwrap());

			bool captureStarted = false;
			auto EndFailedCapture = [&]() {
				if (!captureStarted)
					return;

				try {
					EndCudaCapture(graph);
				} catch (...) {
				}
				captureStarted = false;
			};
			try {
				const int64_t actualBatchSize = obs.size(0);
				if (!captured) {
					if (inputsHavePersistentStorage) {
						staticObs = obs;
						staticMasks = actionMasks;
					} else {
						staticObs = torch::zeros({ batchBucketSize, obs.size(1) }, obs.options());
						staticMasks = torch::ones({ batchBucketSize, actionMasks.size(1) }, actionMasks.options());
					}

					// Models contain row-independent Linear and LayerNorm operations. Padding lets nearby
					// batch sizes reuse one graph without changing any returned player's result.
					if (!inputsHavePersistentStorage) {
						staticObs.narrow(0, 0, actualBatchSize).copy_(obs, true);
						staticMasks.narrow(0, 0, actualBatchSize).copy_(actionMasks, true);
					}

					auto forward = [&]() {
						return InferPolicyProbsFromModelsEager(models, staticObs, staticMasks, temperature, minActionProbability);
					};

					// Warm the network without consuming the first decisions from the caller's random stream.
					for (int i = 0; i < 3; ++i)
						staticOutput = forward();

					const bool fused = output != GraphOutput::Probabilities && CanSampleFused(staticMasks);
					graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
					captureStarted = true;

					if (fused) {
						SampleFused(
							PolicyLogits(models, staticObs),
							staticMasks,
							temperature,
							minActionProbability,
							output != GraphOutput::Sampled,
							output == GraphOutput::CompactGreedy,
							staticOutput,
							logProbs ? &staticLogProbs : nullptr,
							entropies ? &staticEntropies : nullptr
						);
					} else if (output == GraphOutput::Probabilities) {
						staticOutput = forward();
					} else {
						const torch::Tensor probs = forward();
						staticOutput = output == GraphOutput::Sampled ? torch::multinomial(probs, 1, true).flatten() : probs.argmax(1);
						if (logProbs)
							staticLogProbs = PolicyLogProbs(probs.gather(1, staticOutput.unsqueeze(1)).flatten());
						if (entropies)
							staticEntropies = PolicyEntropy(probs);
						if (output == GraphOutput::CompactGreedy)
							staticOutput = staticOutput.to(torch::kInt32);
					}
					captureStarted = false;
					TORCH_CHECK(EndCudaCapture(graph), "CUDA invalidated the capture");
					captured = true;
					g_graphStats.captures.fetch_add(1, std::memory_order_relaxed);
				} else if (!inputsHavePersistentStorage) {
					staticObs.narrow(0, 0, actualBatchSize).copy_(obs, true);
					staticMasks.narrow(0, 0, actualBatchSize).copy_(actionMasks, true);
				}

				graph.replay();

				// A later replay can reuse the static buffers before the caller has finished consuming these rows.
				torch::Tensor result = staticOutput.narrow(0, 0, actualBatchSize).clone();
				result.record_stream(callerStream.unwrap());

				if (logProbs) {
					*logProbs = staticLogProbs.narrow(0, 0, actualBatchSize).clone();
					logProbs->record_stream(callerStream.unwrap());
				}

				if (entropies) {
					*entropies = staticEntropies.narrow(0, 0, actualBatchSize).clone();
					entropies->record_stream(callerStream.unwrap());
				}

				graphDone.record(stream);
				graphDone.block(callerStream);
				g_graphStats.replays.fetch_add(1, std::memory_order_relaxed);
				if (inputsHavePersistentStorage)
					g_graphStats.persistentInputReplays.fetch_add(1, std::memory_order_relaxed);
				return result;
			} catch (const std::exception& error) {
				EndFailedCapture();
				g_graphStats.captureFailures.fetch_add(1, std::memory_order_relaxed);
				if (IsCudaDeviceError(error) || IsCudaOutOfMemory(error))
					throw;

				failed = true;
				RG_LOG("Warning: a policy network can't run as a CUDA graph, so it runs without one, which is slower: " << error.what());
				return {};
			}
		}
	};

	struct PolicyGraphCache {
		std::mutex mutex;

		std::map<GraphKey, std::shared_ptr<PolicyProbsGraph>> entries;

		/** Shared head and policy of each network whose capture failed, so its other variants aren't captured only to fail again. */
		std::set<std::pair<const Model*, const Model*>> uncapturable;
	};

	// NOTE: Intentionally leaked so Model destructors can safely evict entries during static teardown.
	PolicyGraphCache& GetPolicyGraphCache() {
		static PolicyGraphCache* cache = new PolicyGraphCache();
		return *cache;
	}

	void IncrementCudaGraphFallbacks() {
		g_graphStats.fallbacks.fetch_add(1, std::memory_order_relaxed);
	}

	bool CanUseGraph(torch::Tensor obs) {
		return obs.defined()
			&& obs.is_cuda()
			&& obs.dim() == 2
			&& obs.size(0) > 0
			&& !torch::GradMode::is_enabled();
	}

	torch::Tensor TryInferPolicyProbsGraph(
		const NetworkSet& models,
		torch::Tensor obs,
		torch::Tensor actionMasks,
		float temperature,
		float minActionProbability,
		RocketForge::CudaGraphBatchPolicy batchPolicy,
		bool inputsHavePersistentStorage,
		size_t maxVariants = MAX_CUDA_GRAPH_VARIANTS_PER_POLICY,
		GraphOutput output = GraphOutput::Probabilities,
		torch::Tensor* logProbs = nullptr,
		torch::Tensor* entropies = nullptr
	) {
		if (!CanUseGraph(obs)
			|| !actionMasks.defined()
			|| !actionMasks.is_cuda()
			|| actionMasks.dim() != 2
			|| actionMasks.size(0) != obs.size(0)) {
			return {};
		}

		if (inputsHavePersistentStorage && batchPolicy != RocketForge::CudaGraphBatchPolicy::Exact)
			return {};

		GraphKey key = {};
		key.sharedHeadModel = models.SharedHead();
		key.policyModel = &models.Policy();
		key.batchBucketSize = ResolveCudaGraphBatchCapacity(obs.size(0), batchPolicy);
		key.obsSize = (int)obs.size(1);
		key.numActions = (int)actionMasks.size(1);
		key.deviceIndex = obs.device().index();
		key.obsType = obs.scalar_type();
		key.maskType = actionMasks.scalar_type();
		key.output = output;
		key.logProbs = logProbs != nullptr;
		key.entropies = entropies != nullptr;
		key.fp16 = models.Inference().fp16;
		key.temperature = temperature;
		key.minActionProbability = minActionProbability;
		if (inputsHavePersistentStorage) {
			key.persistentObsStorage = reinterpret_cast<uintptr_t>(obs.data_ptr());
			key.persistentMaskStorage = reinterpret_cast<uintptr_t>(actionMasks.data_ptr());
			key.persistentStrides = {obs.stride(0), obs.stride(1), actionMasks.stride(0), actionMasks.stride(1)};
		}

		PolicyGraphCache& cache = GetPolicyGraphCache();
		std::shared_ptr<PolicyProbsGraph> graphEntry;
		{
			std::lock_guard<std::mutex> lock(cache.mutex);
			auto existing = cache.entries.find(key);
			if (existing == cache.entries.end()) {
				if (cache.uncapturable.contains({key.sharedHeadModel, key.policyModel}))
					return {};

				const size_t policyVariantCount = std::count_if(
					cache.entries.begin(), cache.entries.end(), [&key](const auto& entry) {
						return entry.first.policyModel == key.policyModel;
					});
				if (policyVariantCount >= maxVariants) {
					g_graphStats.variantLimitFallbacks.fetch_add(1, std::memory_order_relaxed);
					return {};
				}

				graphEntry = std::make_shared<PolicyProbsGraph>();
				cache.entries.emplace(key, graphEntry);
			} else {
				graphEntry = existing->second;
			}
			g_graphStats.cacheEntries.store(cache.entries.size(), std::memory_order_relaxed);
		}

		auto eraseGraphEntry = [&]() {
			std::lock_guard<std::mutex> lock(cache.mutex);
			auto existing = cache.entries.find(key);
			if (existing != cache.entries.end() && existing->second == graphEntry)
				cache.entries.erase(existing);
			g_graphStats.cacheEntries.store(cache.entries.size(), std::memory_order_relaxed);
		};

		torch::Tensor result;
		try {
			result = graphEntry->Run(
				models,
				obs,
				actionMasks,
				key.batchBucketSize,
				temperature,
				minActionProbability,
				inputsHavePersistentStorage,
				output,
				logProbs,
				entropies
			);
		} catch (...) {
			eraseGraphEntry();
			throw;
		}

		if (!result.defined()) {
			eraseGraphEntry();
			std::lock_guard<std::mutex> lock(cache.mutex);
			cache.uncapturable.insert({key.sharedHeadModel, key.policyModel});
		}

		return result;
	}
#endif
}

int64_t RocketForge::ModelManager::GetCudaGraphBatchCapacity(int64_t batchSize, CudaGraphBatchPolicy cudaGraphBatchPolicy) {
	return ResolveCudaGraphBatchCapacity(batchSize, cudaGraphBatchPolicy);
}

std::optional<RocketForge::ModelConfig> RocketForge::ModelManager::SplitValueTrunk(ModelConfig& head) {
	if (head.layerSizes.empty() && !head.HasEncoder())
		return std::nullopt;

	const size_t sharedLayers = (head.layerSizes.size() + 1) / 2;
	ModelConfig trunk = head;
	trunk.layerSizes.resize(sharedLayers);
	trunk.addOutputLayer = false;
	trunk.numOutputs = 0;
	head.numInputs = trunk.FeatureWidth();
	head.readsObservation = false;
	head.encoder.reset();
	head.customEncoder.reset();
	head.layerSizes.erase(head.layerSizes.begin(), head.layerSizes.begin() + sharedLayers);
	return trunk;
}

torch::Tensor RocketForge::ModelManager::InferPolicyProbsFromModels(
	const NetworkSet& models,
	torch::Tensor obs,
	torch::Tensor actionMasks,
	float temperature,
	float minActionProbability,
	bool useCudaGraph,
	CudaGraphBatchPolicy cudaGraphBatchPolicy,
	bool inputsHavePersistentStorage
) {
#ifdef RG_CUDA_SUPPORT
	if (useCudaGraph) {
		torch::Tensor graphResult = TryInferPolicyProbsGraph(
			models, obs, actionMasks, temperature, minActionProbability,
			cudaGraphBatchPolicy, inputsHavePersistentStorage);
		if (graphResult.defined())
			return graphResult;
		IncrementCudaGraphFallbacks();
	}
#else
	if (useCudaGraph)
		g_graphStats.fallbacks.fetch_add(1, std::memory_order_relaxed);
#endif

	return InferPolicyProbsFromModelsEager(models, obs, actionMasks, temperature, minActionProbability);
}

void RocketForge::ModelManager::InferActionsFromModels(
	const NetworkSet& models,
	torch::Tensor obs,
	torch::Tensor actionMasks,
	bool deterministic,
	float temperature,
	torch::Tensor* outActions,
	torch::Tensor* outLogProbs,
	float minActionProbability,
	bool useCudaGraph,
	CudaGraphBatchPolicy cudaGraphBatchPolicy,
	bool inputsHavePersistentStorage,
	std::optional<at::Generator> actionGenerator,
	torch::Tensor* outEntropies
) {
#ifdef RG_CUDA_SUPPORT
	if (useCudaGraph && !actionGenerator && CanUseGraph(obs)) {
		torch::Tensor actions = TryInferPolicyProbsGraph(
			models,
			obs,
			actionMasks,
			temperature,
			minActionProbability,
			cudaGraphBatchPolicy,
			inputsHavePersistentStorage,
			MAX_CUDA_GRAPH_VARIANTS_PER_POLICY,
			deterministic ? GraphOutput::Greedy : GraphOutput::Sampled,
			outLogProbs,
			outEntropies
		);

		if (actions.defined()) {
			if (outActions)
				*outActions = std::move(actions);
			return;
		}

		IncrementCudaGraphFallbacks();
		useCudaGraph = false;
	}
#endif

	if (!actionGenerator && obs.device() == actionMasks.device() && CanSampleFused(actionMasks)) {
		torch::Tensor actions;
		const bool compact = false;
		SampleFused(
			PolicyLogits(models, obs),
			actionMasks,
			temperature,
			minActionProbability,
			deterministic,
			compact,
			actions,
			outLogProbs,
			outEntropies
		);
		if (outActions)
			*outActions = std::move(actions);
		return;
	}

	torch::Tensor probs = InferPolicyProbsFromModels(
		models, obs, actionMasks, temperature,
		minActionProbability, useCudaGraph, cudaGraphBatchPolicy, inputsHavePersistentStorage);

	// PPO needs the policy likelihood of the chosen action for either selection rule.
	const torch::Tensor action = deterministic ? probs.argmax(1, true) : torch::multinomial(probs, 1, true, actionGenerator);
	if (outActions)
		*outActions = action.flatten();
	if (outLogProbs)
		*outLogProbs = PolicyLogProbs(probs.gather(1, action).flatten());
	if (outEntropies)
		*outEntropies = PolicyEntropy(probs);
}

void RocketForge::ModelManager::InferActionsFromModelsValidRows(
	const NetworkSet& models,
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
	std::optional<at::Generator> actionGenerator
) {
	TORCH_CHECK(validRows >= 0 && validRows <= obs.size(0), "Invalid inference row count");

#ifdef RG_CUDA_SUPPORT
	// The graph also captures the argmax, so only compact action indices are read back.
	// Evaluation batches shrink as games finish, so this path allows more cached shapes.
	if (deterministic && useCudaGraph && outActions && !outLogProbs) {
		const size_t maxShrinkingBatchVariants = 16;
		torch::Tensor actions = TryInferPolicyProbsGraph(
			models,
			obs,
			actionMasks,
			temperature,
			minActionProbability,
			batchPolicy,
			persistentStorage,
			maxShrinkingBatchVariants,
			GraphOutput::CompactGreedy
		);
		if (actions.defined()) {
			*outActions = actions.narrow(0, 0, validRows);
			return;
		}

		IncrementCudaGraphFallbacks();
		useCudaGraph = false;
	}
#endif

	// Restrict actual decisions to valid rows, including on the eager fallback.
	InferActionsFromModels(
		models, obs.narrow(0, 0, validRows), actionMasks.narrow(0, 0, validRows),
		deterministic, temperature, outActions, outLogProbs,
		minActionProbability, useCudaGraph, batchPolicy, persistentStorage && validRows == obs.size(0), actionGenerator);
}

std::unique_ptr<RocketForge::Model> RocketForge::ModelManager::MakeHistogramHead(ModelConfig config, int bins, torch::Device device) {
	TORCH_CHECK(bins >= 2 && bins <= 4096 && config.addOutputLayer, "Invalid HL-Gauss output layer");
	config.numOutputs = bins;

	// The clone leaves the shared generator where it was, so the histogram's draws don't shift any other stream.
	// The next model drawn from the shared generator repeats them.
	auto shared = at::detail::getDefaultCPUGenerator();
	at::Generator generator;
	{
		std::lock_guard lock(shared.mutex());
		generator = shared.clone();
	}

	auto head = std::make_unique<Model>(HISTOGRAM_MODEL_NAME, config, device, generator);
	torch::NoGradGuard noGrad;
	auto& output = head->seq->at<torch::nn::LinearImpl>(head->seq->size() - 1);
	output.weight.zero_();
	output.bias.zero_();
	return head;
}

torch::Tensor RocketForge::ModelManager::HistogramEdges(int bins, float support, torch::Device device) {
	return torch::linspace(-support, support, bins + 1, torch::TensorOptions().device(device).dtype(torch::kFloat32));
}

torch::Tensor RocketForge::ModelManager::HistogramCenters(const torch::Tensor& edges) {
	return (edges.slice(0, 1) + edges.slice(0, 0, -1)) * 0.5f;
}

torch::Tensor RocketForge::ModelManager::HistogramReadout(const torch::Tensor& logits, const torch::Tensor& centers) {
	return (logits.softmax(-1, torch::kFloat32) * centers).sum(-1, true);
}

torch::Tensor RocketForge::ModelManager::InferCriticHeads(
	torch::Tensor obs,
	const NetworkSet& networks,
	torch::Tensor* disagreementSum,
	const RocketForge::CriticReadout& readout
) {
	return networks.CriticHeadsFromFeatures(networks.ValueFeatures(networks.SharedFeatures(std::move(obs))), disagreementSum, readout);
}

void RocketForge::ModelManager::ReleaseCudaGraphs(const Model* model) {
	g_graphGeneration.fetch_add(1, std::memory_order_relaxed);

#ifdef RG_CUDA_SUPPORT
	PolicyGraphCache& cache = GetPolicyGraphCache();
	std::lock_guard<std::mutex> lock(cache.mutex);

	std::erase_if(cache.entries, [model](const auto& entry) {
		return entry.first.sharedHeadModel == model || entry.first.policyModel == model;
	});
	std::erase_if(cache.uncapturable, [model](const auto& network) { return network.first == model || network.second == model; });
	g_graphStats.cacheEntries.store(cache.entries.size(), std::memory_order_relaxed);
#endif
}

uint64_t RocketForge::ModelManager::CudaGraphGeneration() {
	return g_graphGeneration.load(std::memory_order_relaxed);
}

bool RocketForge::ModelManager::CanSampleActionsInto(const torch::Tensor& actionMasks, bool wide) {
	return CanSampleFused(actionMasks, wide);
}

int RocketForge::ModelManager::MaxWideSampleActions() {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	return RocketForge::POLICY_SAMPLE_MAX_WIDE_ACTIONS;
#else
	return 0;
#endif
}

void RocketForge::ModelManager::ReserveActionSampleRng(const torch::Device& device, const torch::Tensor& hostRng) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	TORCH_CHECK(
		device.is_cuda() && hostRng.device().is_cpu() && hostRng.scalar_type() == torch::kLong && hostRng.is_contiguous() &&
			hostRng.dim() == 2 && hostRng.size(1) == 2 && hostRng.size(0) > 0 && hostRng.size(0) <= INT_MAX,
		"Invalid sampler RNG staging"
	);
	const auto state = ReserveSamplerDraws(device, static_cast<int>(hostRng.size(0)));
	TORCH_CHECK(!state.captured_, "Reserve action samples outside CUDA graph capture");
	auto* words = hostRng.data_ptr<int64_t>();

	for (int64_t i = 0; i < hostRng.size(0); ++i) {
		words[2 * i] = static_cast<int64_t>(state.seed_.val);
		words[2 * i + 1] = static_cast<int64_t>(state.offset_.val + i * PHILOX_VALUES_PER_LAUNCH);
	}
#else
	TORCH_CHECK(false, "The fused policy sampler was not built");
#endif
}

void RocketForge::ModelManager::SampleActionsInto(
	const NetworkSet& models,
	const torch::Tensor& obs,
	const torch::Tensor& actionMasks,
	bool deterministic,
	float temperature,
	float minActionProbability,
	torch::Tensor& actions,
	torch::Tensor& logProbs,
	const torch::Tensor& sampleRng,
	torch::Tensor* entropies
) {
	const bool compact = false;
	SampleFused(
		PolicyLogits(models, obs),
		actionMasks,
		temperature,
		minActionProbability,
		deterministic,
		compact,
		actions,
		&logProbs,
		entropies,
		sampleRng
	);
}

void RocketForge::ModelManager::SampleLogitsInto(
	const torch::Tensor& logits,
	const torch::Tensor& actionMasks,
	bool deterministic,
	float temperature,
	float minActionProbability,
	torch::Tensor& actions,
	const torch::Tensor& sampleRng
) {
	const bool compact = false;
	SampleFused(logits, actionMasks, temperature, minActionProbability, deterministic, compact, actions, nullptr, nullptr, sampleRng);
}

RocketForge::CudaGraphStats RocketForge::ModelManager::GetCudaGraphStats() {
	return g_graphStats.Snapshot();
}

void RocketForge::ModelManager::ResetCudaGraphStats() {
	g_graphStats.ResetCounters();
}

void RocketForge::ModelManager::ClearCudaGraphCache() {
	g_graphGeneration.fetch_add(1, std::memory_order_relaxed);

#ifdef RG_CUDA_SUPPORT
	PolicyGraphCache& cache = GetPolicyGraphCache();
	std::lock_guard<std::mutex> lock(cache.mutex);
	cache.entries.clear();
	cache.uncapturable.clear();
#endif
	g_graphStats.cacheEntries.store(0, std::memory_order_relaxed);
}

void RocketForge::ModelManager::FreeDestroyedCudaGraphPools() {
#ifdef RG_CUDA_SUPPORT
	if (!torch::cuda::is_available())
		return;

	c10::cuda::CUDACachingAllocator::emptyCache();

	// The pinned-host allocator keeps a pool for every graph pool too, and the device allocator's flush leaves those in place.
	// Every non-blocking copy from unpinned host memory searches all of them,
	// so without this each capture would leave those uploads a little slower for the rest of the process.
	at::getHostAllocator(at::kCUDA)->empty_cache();
#endif
}
