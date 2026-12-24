#include "PolicyUpdateState.h"
#include <RocketForgeLearner/Critic/Critic.h>
#include <RocketForgeInference/Networks/Model.h>
#include <map>

#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/ops/_foreach_zero.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <RocketForgeInference/Inference/CudaCapture.h>
#include <RocketForgeInference/Inference/ExclusiveCudaStream.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#endif

using namespace RocketForge;
using torch::Tensor;

#ifdef RG_CUDA_SUPPORT
namespace {
	// Microbatch keys start with 0 or 1 and the optimizer key is empty.
	constexpr int64_t FISHER_STEP_KEY = -1;
	constexpr int64_t ENTROPY_STEP_KEY = -2;

	// A shuffle can split into two neighboring batch sizes, each with its own short final chunk.
	constexpr size_t FISHER_TAIL_SLOTS = 2;

	// A full chunk and the few padded tail sizes that the arena groups of one rollout layout produce.
	constexpr size_t ENTROPY_CHUNK_SLOTS = 4;

	constexpr bool LOW_PRIORITY = false;

	bool Record(at::cuda::CUDAGraph& graph, at::cuda::MempoolId_t pool, const std::function<void()>& run) {
		graph.capture_begin(pool, cudaStreamCaptureModeThreadLocal);

		try {
			run();
		} catch (const c10::Error&) {
			if (EndCudaCapture(graph))
				throw;
			return false;
		} catch (...) {
			EndCudaCapture(graph);
			throw;
		}

		return EndCudaCapture(graph);
	}
}
#endif

void TensorAvgTracker::Add(const Tensor& value, const Tensor& condition) {
	const Tensor detached = value.detach();
	Tensor valid = torch::logical_not(torch::isnan(detached));
	if (condition.defined())
		valid = valid.logical_and(condition);

	AddTotals(torch::where(valid, detached, torch::zeros_like(detached)), valid.to(detached.scalar_type()));
}

void TensorAvgTracker::AddTotals(const Tensor& sum, const Tensor& samples) {
	if (!total.defined()) {
		total = sum.clone();
		count = samples.clone();
	} else {
		total.add_(sum);
		count.add_(samples);
	}
}

void TensorAvgTracker::AddMean(const Tensor& mean, const Tensor& samples) {
	const Tensor detached = mean.detach();
	const Tensor valid = torch::logical_not(torch::isnan(detached));
	const Tensor weight = torch::where(valid, samples.to(detached.scalar_type()), torch::zeros_like(detached));
	AddTotals(torch::where(valid, detached, torch::zeros_like(detached)) * weight, weight);
}

void TensorAvgTracker::AddFiniteSum(const Tensor& sum, const Tensor& samples) {
	const Tensor detached = sum.detach();
	const Tensor finite = torch::isfinite(detached);
	const Tensor zero = torch::zeros_like(detached);
	AddTotals(torch::where(finite, detached, zero), torch::where(finite, samples.to(detached.scalar_type()), zero));
}

std::optional<double> TensorAvgTracker::ReadMean() const {
	if (!total.defined())
		return std::nullopt;

	const Tensor host = torch::stack({total, count}).to(torch::kCPU, torch::kDouble);
	const double* values = host.const_data_ptr<double>();
	const double sum = values[0], samples = values[1];
	return samples > 0 ? std::optional(sum / samples) : std::nullopt;
}

void PolicyUpdateState::ReadMetrics(double& metricSyncTime) {
	Timer timer;
	std::vector<Tensor> means;
	const auto trackers = metrics.All();

	for (const auto* metric : trackers) {
		if (metric->total.defined())
			means.push_back(metric->total / torch::clamp(metric->count, 1));
	}

	if (means.empty())
		return;

	const Tensor host = torch::stack(means).to(torch::kCPU, torch::kFloat);
	const float* next = host.data_ptr<float>();
	for (auto* metric : trackers)
		metric->mean = metric->total.defined() ? *next++ : 0.f;
	metricSyncTime += timer.Elapsed();
}

void PolicyUpdateState::ClearMetrics() {
	const auto clear = [](TensorAvgTracker& tracker) {
		if (tracker.total.defined()) {
			tracker.total.zero_();
			tracker.count.zero_();
		}
	};

	for (auto* metric : metrics.All())
		clear(*metric);
	clear(criticLoss);
}

void PolicyUpdateState::SetEntropyScale(float coefficient, const torch::Device& device) {
	if (!entropyScale.defined())
		entropyScale = torch::scalar_tensor(coefficient, torch::TensorOptions().dtype(torch::kFloat).device(device));
	else
		entropyScale.fill_(coefficient);
}

Tensor PolicyUpdateState::EntropyScaleRows(const ExperienceTensors& inputs, int64_t start, int64_t stop) const {
	return inputs.entropyCoefficients.defined() ? inputs.entropyCoefficients.slice(0, start, stop) : entropyScale.expand({stop - start});
}

struct PolicyUpdateState::Graphs {
#ifdef RG_CUDA_SUPPORT
	explicit Graphs(c10::DeviceIndex device) : exclusiveStream(device, LOW_PRIORITY), stream(exclusiveStream.Stream()) {}

	// Declared first so every recording is destroyed before the stream it was captured on.
	ExclusiveCudaStream exclusiveStream;
	c10::cuda::CUDAStream stream;
	at::cuda::CUDAEvent ready, done;
	PolicyGraphSettings settings{};

	// Persistent inputs, gradients, optimizer state and metrics live outside the pool.
	// The recordings execute serially and can reuse temporary allocations.
	at::cuda::MempoolId_t pool = at::cuda::graph_pool_handle();
	std::map<std::vector<int64_t>, std::unique_ptr<at::cuda::CUDAGraph>> recordings;
	std::map<int64_t, FisherChunkBuffers> fisherChunks;
	std::map<int64_t, EntropyChunkBuffers> entropyChunks;
	std::vector<Tensor> gradientParameters, gradientBuffers;
	std::vector<int64_t> criticSlices;
	int64_t firstValidRows = 0, replays = 0, recaptures = 0;
	bool warmed = false, failed = false, interrupted = false;

	void ResetLayout() {
		// Only a reset after the warm-up costs anything: the next batch warms up eagerly again and records afresh.
		if (warmed)
			++recaptures;

		const bool hadRecordings = !recordings.empty();
		recordings.clear();
		fisherChunks.clear();
		entropyChunks.clear();
		pool = at::cuda::graph_pool_handle();
		gradientParameters.clear();
		gradientBuffers.clear();
		warmed = failed = interrupted = false;

		// The allocator keeps a released pool's blocks cached until memory runs out.
		// Linux frees them on that retry, but Windows (WDDM) spills into shared system memory first and every update slows down.
		if (hadRecordings)
			ModelManager::FreeDestroyedCudaGraphPools();
	}

	void Run(const std::vector<int64_t>& key, const std::function<void()>& run) {
		if (!warmed || failed) {
			run();
			return;
		}

		auto& graph = recordings[key];

		if (!graph) {
			graph = std::make_unique<at::cuda::CUDAGraph>();

			if (!Record(*graph, pool, run)) {
				// The invalid recording executed none of this batch's kernels.
				recordings.clear();
				failed = true;
				RG_LOG("Training graph capture unavailable for this layout; continuing eagerly");
				run();
				return;
			}
		}

		graph->replay();
		++replays;
	}
#endif
};

PolicyUpdateState::PolicyUpdateState() = default;
PolicyUpdateState::~PolicyUpdateState() = default;

std::unique_ptr<PolicyUpdateState::StreamScope> PolicyUpdateState::EnterStream(
	const torch::Device& device,
	const PolicyGraphSettings& settings,
	const std::vector<RocketForge::TrainableGroup*>& groups
) {
#ifdef RG_CUDA_SUPPORT
	struct Scope final : StreamScope {
		Graphs& graphs;
		const std::vector<RocketForge::TrainableGroup*>& groups;
		c10::cuda::CUDAStream caller;
		c10::cuda::CUDAStreamGuard guard;
		bool finished = false;

		Scope(Graphs& graphs, const std::vector<RocketForge::TrainableGroup*>& groups, c10::cuda::CUDAStream caller) :
				graphs(graphs),
				groups(groups),
				caller(caller),
				guard(graphs.stream) {
			graphs.ready.record(caller);
			graphs.ready.block(graphs.stream);
		}

		void Finish() override {
			graphs.done.record(graphs.stream);
			graphs.done.block(caller);
			finished = true;
		}

		~Scope() override {
			if (!finished) {
				// A backward may have accumulated only part of an optimizer batch.
				graphs.interrupted = true;
				for (auto* group : groups)
					group->ZeroGradients();

				// Preserve the original failure if the device also rejects the return fence.
				try {
					Finish();
				} catch (const c10::Error&) {
				}
			}
		}
	};

	const auto caller = c10::cuda::getCurrentCUDAStream(device.index());
	if (!graphs)
		graphs = std::make_unique<Graphs>(caller.device_index());

	graphs->replays = 0;
	graphs->recaptures = 0;

	if (graphs->interrupted || !(graphs->settings == settings)) {
		graphs->ResetLayout();
		graphs->settings = settings;
	}

	return std::make_unique<Scope>(*graphs, groups, caller);
#else
	TORCH_CHECK(false, "Training CUDA graphs require a CUDA build");
#endif
}

void PolicyUpdateState::Stage(const ExperienceTensors& source, int64_t start, int criticCount) {
#ifdef RG_CUDA_SUPPORT
	// Record just the part of the ensemble partition inside this chunk.
	// Interior chunks assigned to the same critic can reuse a recording at different batch offsets.
	const int64_t rows = source.chunkRows;
	const RocketForge::CriticRowPartition partition{criticCount, source.validRows, source.paddedRows, start, rows};
	graphs->criticSlices.assign(1, partition.SharesRows());
	for (int i = 0; i < criticCount; ++i)
		graphs->criticSlices.push_back(partition.Slice(i).second);

	// Split points that move add recordings, so each move drops the old ones.
	// A split of the padded rows moves only with the layout.
	// A split of the valid rows moves with every rollout, but the batches of one shuffle differ by at most one valid row,
	// so both of their sizes share the recordings.
	const bool ensemble = criticCount > 1;
	const bool paddedSplit = partition.SplitsPaddedRows();
	bool changed = staged.chunkRows != source.chunkRows || (ensemble && paddedSplit && source.paddedRows != staged.paddedRows) ||
		(ensemble && !paddedSplit && std::abs(source.validRows - graphs->firstValidRows) > 1) ||
		(ensemble && source.validRows != staged.validRows && std::min(source.validRows, staged.validRows) < criticCount);
	auto stage = [&](Tensor& target, const Tensor& input) {
		if (!input.defined()) {
			changed |= target.defined();
			target = Tensor();
		} else if (!target.defined() || target.sizes() != input.sizes() || target.scalar_type() != input.scalar_type()) {
			changed = true;
			target = input.detach().clone();
		} else {
			target.copy_(input);
		}
	};
	auto stageRows = [&](Tensor ExperienceTensors::*field, bool used = true) {
		const Tensor& input = source.*field;
		stage(staged.*field, used && input.defined() ? input.narrow(0, start, rows) : Tensor());
	};

	if (start == 0)
		stage(staged.validCount, source.validCount);

	for (auto field :
		 {&ExperienceTensors::states,
		  &ExperienceTensors::actions,
		  &ExperienceTensors::logProbs,
		  &ExperienceTensors::actionMasks,
		  &ExperienceTensors::advantages,
		  &ExperienceTensors::valid,
		  &ExperienceTensors::goalTargets,
		  &ExperienceTensors::reachGoals,
		  &ExperienceTensors::reachBallMoved,
		  &ExperienceTensors::reachValid})
		stageRows(field);

	if (staged.addOnColumns.size() != source.addOnColumns.size()) {
		changed = true;
		staged.addOnColumns.assign(source.addOnColumns.size(), Tensor());
	}

	for (size_t i = 0; i < source.addOnColumns.size(); ++i)
		stage(staged.addOnColumns[i], source.addOnColumns[i].narrow(0, start, rows));

	stageRows(&ExperienceTensors::targetValues, graphs->settings.trainCritic || graphs->settings.stageValueTargets);
	stageRows(&ExperienceTensors::criticLossWeights, graphs->settings.trainCritic);
	stageRows(&ExperienceTensors::scoringReturns, graphs->settings.trainCritic);
	stageRows(&ExperienceTensors::silWeights, graphs->settings.trainPolicy && graphs->settings.silCoefficient.has_value());
	stageRows(&ExperienceTensors::entropyCoefficients, graphs->settings.trainPolicy || graphs->settings.stageEntropyCoefficients);

	staged.chunkRows = source.chunkRows;
	staged.validRows = source.validRows;
	staged.paddedRows = source.paddedRows;

	if (changed) {
		graphs->ResetLayout();
		graphs->firstValidRows = source.validRows;
	}
#endif
}

void PolicyUpdateState::BindGradients() {
#ifdef RG_CUDA_SUPPORT
	if (!graphs->gradientBuffers.empty())
		at::_foreach_zero_(graphs->gradientBuffers);
	for (size_t i = 0; i < graphs->gradientParameters.size(); ++i)
		graphs->gradientParameters[i].mutable_grad() = graphs->gradientBuffers[i];
#endif
}

void PolicyUpdateState::FinishBatch(const std::vector<RocketForge::TrainableGroup*>& groups) {
#ifdef RG_CUDA_SUPPORT
	// The first batch runs eagerly and steps once like any other batch; no throw-away warm-up step is added.
	// Running it eagerly discovers the parameters that get no gradient and warms cuBLAS before anything is recorded.
	if (!graphs->warmed) {
		for (auto* group : groups) {
			for (const auto& entry : group->Parameters()) {
				if (entry.tensor.grad().defined()) {
					graphs->gradientParameters.push_back(entry.tensor);
					graphs->gradientBuffers.push_back(entry.tensor.grad());
				}
			}
		}

		graphs->warmed = true;

		// NOTE: The eager warm-up leaves its activations in the allocator's cache,
		// and the recordings then allocate them again in their own pool.
		// Releasing the cache first keeps both from holding device memory at once, which on Windows spills into shared system memory.
		c10::cuda::CUDACachingAllocator::emptyCache();
	}

	// Other phases, including PPG's auxiliary optimizer, see the usual undefined gradient between batches.
	for (auto& parameter : graphs->gradientParameters)
		parameter.mutable_grad().reset();
#endif
}

void PolicyUpdateState::Microbatch(int64_t variant, const std::function<void()>& run) {
#ifdef RG_CUDA_SUPPORT
	std::vector<int64_t> key = graphs->criticSlices;
	key.push_back(variant);
	graphs->Run(key, run);
#endif
}

void PolicyUpdateState::OptimizerStep(const std::function<void()>& run) {
#ifdef RG_CUDA_SUPPORT
	graphs->Run({}, run);
#endif
}

FisherChunkBuffers* PolicyUpdateState::FisherChunkFor(int64_t rows) {
#ifdef RG_CUDA_SUPPORT
	if (graphs && !graphs->failed && graphs->settings.fisher) {
		auto& chunks = graphs->fisherChunks;
		const auto found = chunks.find(rows);

		if (found != chunks.end())
			return &found->second;

		// Even if training starts with short rollouts, leave room for the configured sample's full chunk and tail.
		const auto& layout = *graphs->settings.fisher;
		size_t slots = 1 + FISHER_TAIL_SLOTS;

		for (const int64_t reserved : {layout.fullRows, layout.tailRows}) {
			if (reserved && rows != reserved && !chunks.contains(reserved))
				--slots;
		}

		if (chunks.size() < slots)
			return &chunks.try_emplace(rows).first->second;
	}
#endif

	return nullptr;
}

void PolicyUpdateState::RunFisherChunk(int64_t rows, const std::function<void()>& run) {
#ifdef RG_CUDA_SUPPORT
	graphs->Run({FISHER_STEP_KEY, rows}, run);
#endif
}

EntropyChunkBuffers* PolicyUpdateState::EntropyChunkFor(int64_t rows) {
#ifdef RG_CUDA_SUPPORT
	if (graphs && !graphs->failed) {
		std::map<int64_t, EntropyChunkBuffers>& chunks = graphs->entropyChunks;
		const auto found = chunks.find(rows);

		if (found != chunks.end())
			return &found->second;
		if (chunks.size() < ENTROPY_CHUNK_SLOTS)
			return &chunks.try_emplace(rows).first->second;
	}
#endif

	return nullptr;
}

void PolicyUpdateState::RunEntropyChunk(int64_t rows, const std::function<void()>& run) {
#ifdef RG_CUDA_SUPPORT
	graphs->Run({ENTROPY_STEP_KEY, rows}, run);
#endif
}

int64_t PolicyUpdateState::Replays() const {
#ifdef RG_CUDA_SUPPORT
	return graphs ? graphs->replays : 0;
#else
	return 0;
#endif
}

int64_t PolicyUpdateState::Recaptures() const {
#ifdef RG_CUDA_SUPPORT
	return graphs ? graphs->recaptures : 0;
#else
	return 0;
#endif
}
