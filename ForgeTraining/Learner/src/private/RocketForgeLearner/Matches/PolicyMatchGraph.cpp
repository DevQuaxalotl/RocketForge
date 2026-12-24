#include "PolicyMatchGraph.h"

#include <RocketForgeInference/Inference/CudaCapture.h>
#include <RocketForgeInference/Inference/ExclusiveCudaStream.h>
#include <RocketForgeInference/Inference/ModelManager.h>

#include <algorithm>
#include <stdexcept>

#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/MemPool.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#endif

using namespace RocketForge;

#ifdef RG_CUDA_SUPPORT
namespace {
	// Streams the networks spread over. A skill test's 18 networks run no faster on 16.
	constexpr size_t MAX_STREAMS = 8;

	// Each network's rows are rounded up to this, so a few cars more or less don't change the recording.
	constexpr int64_t ROW_STEP = 8;

	// Headroom while more games may start: a quarter of the rows, plus one step for networks with only a few.
	constexpr int64_t HEADROOM_DIVISOR = 4;

	// Padded rows cost as much as real ones, so the graph is recorded again once this percentage of its rows is enough.
	constexpr int64_t SHRINK_PERCENT = 75;

	int64_t RowCapacity(int64_t rows, bool rowsMayGrow) {
		if (rows == 0)
			return 0;

		const int64_t wanted = rowsMayGrow ? rows + rows / HEADROOM_DIVISOR + ROW_STEP : rows;

		return (wanted + ROW_STEP - 1) / ROW_STEP * ROW_STEP;
	}
}
#endif

struct RocketForge::PolicyMatchGraph::State {
	/** A runtime's rows within the shared buffers. */
	struct Rows {
		int64_t capacity = 0;
		int64_t obsStart = 0;
		int64_t maskStart = 0;
		int64_t actionStart = 0;
	};

	torch::Device device;
	const std::vector<PolicyMatchRuntime>& runtimes;
	std::vector<Rows> rows;

	/** Pinned host buffers and their device copies, holding every runtime's rows one after another. */
	torch::Tensor hostObs, hostMasks, hostActions;
	torch::Tensor obs, masks, actions;

#ifdef RG_CUDA_SUPPORT
	/** Declared before the graph, which must be destroyed before its streams and pool. */
	std::vector<std::unique_ptr<ExclusiveCudaStream>> streams;
	std::unique_ptr<at::cuda::MemPool> pool;
	std::unique_ptr<at::cuda::CUDAGraph> graph;
	at::cuda::CUDAEvent finished;
#endif

	State(const torch::Device& device, const std::vector<PolicyMatchRuntime>& runtimes) :
			device(device),
			runtimes(runtimes),
			rows(runtimes.size()) {
#ifdef RG_CUDA_SUPPORT
		if (!this->device.has_index())
			this->device.set_index(c10::cuda::current_device());
#endif
	}

#ifdef RG_CUDA_SUPPORT
	c10::cuda::CUDAStream MainStream() const { return streams.front()->Stream(); }

	void Release();

	void AllocateRows(const std::vector<int64_t>& capacities);

	/** Chooses one runtime's actions on the current stream. */
	void Infer(size_t runtimeIdx);

	void Record();
#endif
};

#ifdef RG_CUDA_SUPPORT
void RocketForge::PolicyMatchGraph::State::Release() {
	if (!pool)
		return;

	MainStream().synchronize();
	graph.reset();

	// Dropping a pool alone keeps its blocks reserved until the whole cache is emptied.
	c10::cuda::CUDACachingAllocator::emptyCache(pool->id());
	pool.reset();
}

void RocketForge::PolicyMatchGraph::State::AllocateRows(const std::vector<int64_t>& capacities) {
	int64_t obsCount = 0;
	int64_t maskCount = 0;
	int64_t actionCount = 0;

	for (size_t i = 0; i < capacities.size(); i++) {
		rows[i] = {capacities[i], obsCount, maskCount, actionCount};
		obsCount += capacities[i] * runtimes[i].obsSize;
		maskCount += capacities[i] * runtimes[i].numActions;
		actionCount += capacities[i];
	}

	const auto allocate = [&](torch::Tensor& host, torch::Tensor& onDevice, int64_t count, torch::Dtype type) {
		const auto options = torch::TensorOptions().dtype(type);
		host = torch::zeros({count}, options.pinned_memory(true));
		onDevice = torch::zeros({count}, options.device(device));
	};
	allocate(hostObs, obs, obsCount, torch::kFloat32);
	allocate(hostMasks, masks, maskCount, torch::kUInt8);
	allocate(hostActions, actions, actionCount, torch::kInt32);
	hostMasks.fill_(1);
	masks.fill_(1);
}

void RocketForge::PolicyMatchGraph::State::Infer(size_t runtimeIdx) {
	const PolicyMatchRuntime& runtime = runtimes[runtimeIdx];
	const Rows& own = rows[runtimeIdx];
	const int64_t rowDim = 0;
	const torch::Tensor ownObs = obs.narrow(rowDim, own.obsStart, own.capacity * runtime.obsSize).view({own.capacity, runtime.obsSize});
	const torch::Tensor ownMasks =
		masks.narrow(rowDim, own.maskStart, own.capacity * runtime.numActions).view({own.capacity, runtime.numActions});

	torch::Tensor chosen, logProbs;
	ModelManager::SampleActionsInto(
		*runtime.models,
		ownObs,
		ownMasks,
		runtime.deterministic,
		runtime.policyTemperature,
		runtime.minActionProbability,
		chosen,
		logProbs
	);
	actions.narrow(rowDim, own.actionStart, own.capacity).copy_(chosen);
}

void RocketForge::PolicyMatchGraph::State::Record() {
	std::vector<size_t> active;
	for (size_t i = 0; i < rows.size(); i++)
		if (rows[i].capacity > 0)
			active.push_back(i);

	const bool highPriority = false;
	while (streams.size() < std::min(active.size(), MAX_STREAMS))
		streams.push_back(std::make_unique<ExclusiveCudaStream>(device.index(), highPriority));

	const c10::cuda::CUDAStream mainStream = MainStream();
	const c10::cuda::CUDAStreamGuard mainGuard(mainStream);

	// Sets up each network's kernels for these row counts, which can't happen during a capture.
	for (size_t runtimeIdx : active)
		Infer(runtimeIdx);

	pool = std::make_unique<at::cuda::MemPool>();
	auto recording = std::make_unique<at::cuda::CUDAGraph>();
	recording->capture_begin(pool->id(), cudaStreamCaptureModeThreadLocal);

	const auto copy = [&](const torch::Tensor& to, const torch::Tensor& from, cudaMemcpyKind kind) {
		C10_CUDA_CHECK(cudaMemcpyAsync(to.data_ptr(), from.data_ptr(), from.nbytes(), kind, mainStream));
	};

	try {
		copy(obs, hostObs, cudaMemcpyHostToDevice);
		copy(masks, hostMasks, cudaMemcpyHostToDevice);

		at::cuda::CUDAEvent uploaded;
		uploaded.record(mainStream);
		std::vector<at::cuda::CUDAEvent> inferred(streams.size());

		for (size_t streamIdx = 0; streamIdx < streams.size(); streamIdx++) {
			const c10::cuda::CUDAStream stream = streams[streamIdx]->Stream();
			const c10::cuda::CUDAStreamGuard streamGuard(stream);
			uploaded.block(stream);

			for (size_t i = streamIdx; i < active.size(); i += streams.size())
				Infer(active[i]);

			inferred[streamIdx].record(stream);
		}

		for (at::cuda::CUDAEvent& event : inferred)
			event.block(mainStream);
		copy(hostActions, actions, cudaMemcpyDeviceToHost);
	} catch (...) {
		// An unfinished capture would leave the streams unusable for whoever takes them next.
		try {
			EndCudaCapture(*recording);
		} catch (...) {
		}

		throw;
	}

	TORCH_CHECK(EndCudaCapture(*recording), "CUDA invalidated the capture");
	graph = std::move(recording);
}
#endif

RocketForge::PolicyMatchGraph::PolicyMatchGraph(const torch::Device& device, const std::vector<PolicyMatchRuntime>& runtimes) :
		_state(std::make_unique<State>(device, runtimes)) {
}

RocketForge::PolicyMatchGraph::~PolicyMatchGraph() {
#ifdef RG_CUDA_SUPPORT
	try {
		_state->Release();
	} catch (...) {
	}
#endif
}

bool RocketForge::PolicyMatchGraph::Supports(const torch::Device& device, const std::vector<PolicyMatchRuntime>& runtimes) {
	if (!device.is_cuda())
		return false;

	return std::all_of(runtimes.begin(), runtimes.end(), [&](const PolicyMatchRuntime& runtime) {
		const bool wide = true;
		const torch::Tensor masks = torch::empty({1, runtime.numActions}, torch::TensorOptions().dtype(torch::kUInt8).device(device));

		return runtime.useCudaGraph && !runtime.stochasticKickoff && !runtime.actionGenerator.has_value() &&
			ModelManager::CanSampleActionsInto(masks, wide);
	});
}

void RocketForge::PolicyMatchGraph::Prepare(const std::vector<int64_t>& rows, bool rowsMayGrow) {
#ifdef RG_CUDA_SUPPORT
	State& state = *_state;
	TORCH_CHECK(rows.size() == state.runtimes.size(), "Expected one row count per runtime");

	std::vector<int64_t> capacities;
	int64_t recordedRows = 0;
	int64_t neededRows = 0;
	bool fits = state.graph != nullptr;

	for (size_t i = 0; i < rows.size(); i++) {
		capacities.push_back(RowCapacity(rows[i], rowsMayGrow));
		neededRows += capacities[i];
		recordedRows += state.rows[i].capacity;
		fits = fits && rows[i] <= state.rows[i].capacity;
	}

	const int percent = 100;
	if (fits && neededRows * percent > recordedRows * SHRINK_PERCENT)
		return;

	state.Release();
	state.AllocateRows(capacities);
	state.Record();
#else
	(void)rows;
	(void)rowsMayGrow;
	throw std::runtime_error("PolicyMatchGraph needs CUDA.");
#endif
}

float* RocketForge::PolicyMatchGraph::Obs(size_t runtimeIdx) {
	return _state->hostObs.data_ptr<float>() + _state->rows[runtimeIdx].obsStart;
}

uint8_t* RocketForge::PolicyMatchGraph::ActionMasks(size_t runtimeIdx) {
	return _state->hostMasks.data_ptr<uint8_t>() + _state->rows[runtimeIdx].maskStart;
}

void RocketForge::PolicyMatchGraph::Run() {
#ifdef RG_CUDA_SUPPORT
	State& state = *_state;
	const c10::cuda::CUDAStreamGuard guard(state.MainStream());
	state.graph->replay();
	state.finished.record(state.MainStream());
	state.finished.synchronize();
#endif
}

const int32_t* RocketForge::PolicyMatchGraph::Actions(size_t runtimeIdx) const {
	return _state->hostActions.data_ptr<int32_t>() + _state->rows[runtimeIdx].actionStart;
}
