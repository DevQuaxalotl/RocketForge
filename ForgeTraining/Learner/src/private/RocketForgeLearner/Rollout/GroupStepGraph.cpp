#include "GroupStepGraph.h"

#include <RocketForgeInference/Core/FrameworkTorch.h>
#include <RocketForgeInference/Inference/CudaCapture.h>
#include <RocketForgeInference/Inference/ExclusiveCudaStream.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Inference/RecentPolicyEnsemble.h>
#include <RocketForgeInference/Networks/NetworkSet.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <functional>
#include <stdexcept>

#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/MemPool.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#endif

#ifdef RG_CUDA_MODEL_KERNELS
#include "DeviceByteCopy.cuh"
#include "StepGate.cuh"
#include <RocketForgeInference/Kernels/CudaModelKernelSupport.h>
#endif

using namespace RocketForge;

namespace {
	// Enough eager forwards to initialize cuBLAS workspaces and kernels before the capture, as the inference graphs do.
	constexpr int WARMUP_FORWARDS = 3;

	// A prelaunched step waits only for its group's physics, about a millisecond; a second means the host is stuck.
	// Ending the wait keeps the device from hanging, and under the two-second Windows display timeout.
	constexpr uint64_t GATE_TIMEOUT_NANOSECONDS = 1'000'000'000;

	// The longest wait between captures that keep failing, 2^6 rollouts.
	constexpr int MAX_RETRY_DOUBLINGS = 6;

	uint32_t* HostWord(const torch::Tensor& word) {
		return reinterpret_cast<uint32_t*>(word.data_ptr<int32_t>());
	}

#ifdef RG_CUDA_SUPPORT
	// Only mapped pinned buffers can be read directly by the gate.
	void* MappedDevicePointer(const torch::Tensor& host) {
		cudaPointerAttributes attributes = {};
		C10_CUDA_CHECK(cudaPointerGetAttributes(&attributes, host.data_ptr()));
		return attributes.type == cudaMemoryTypeHost ? attributes.devicePointer : nullptr;
	}

#endif

#ifdef RG_CUDA_SUPPORT
	void CopyStepRows(const torch::Tensor& destination, const torch::Tensor& source, cudaMemcpyKind kind, bool hasCopyKernel) {
		const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
#ifdef RG_CUDA_MODEL_KERNELS
		if (hasCopyKernel) {
			const bool toDevice = kind == cudaMemcpyHostToDevice;
			cudaPointerAttributes attributes = {};
			C10_CUDA_CHECK(cudaPointerGetAttributes(&attributes, (toDevice ? source : destination).data_ptr()));

			// A mapped host buffer can be copied on the compute engine alongside the rest of the graph.
			if (attributes.type == cudaMemoryTypeHost && attributes.devicePointer) {
				LaunchDeviceByteCopy(
					toDevice ? destination.data_ptr() : attributes.devicePointer,
					toDevice ? attributes.devicePointer : source.data_ptr(),
					source.nbytes(),
					stream
				);
				C10_CUDA_KERNEL_LAUNCH_CHECK();
				return;
			}
		}
#endif

		C10_CUDA_CHECK(cudaMemcpyAsync(destination.data_ptr(), source.data_ptr(), source.nbytes(), kind, stream));
	}
#endif
}

torch::Tensor RocketForge::SampleRecentOpponentActions(
	const GroupOpponentInputs& opponents,
	const torch::Tensor& states,
	const torch::Tensor& masks,
	bool deterministic,
	float temperature,
	const torch::Tensor& sampleRng
) {
	const torch::Tensor& rows = opponents.rows;
	const torch::Tensor rowMasks = masks.index_select(0, rows);
	const float noActionFloor = 0;
	torch::Tensor chosen;

	// Gather the observations as [slot, row, feature], so each policy runs only on the rows it controls.
	const int64_t activeSlots = opponents.packedRows.size(0);
	const int64_t rowsPerSlot = opponents.packedRows.size(1);
	const torch::Tensor flatRows = opponents.packedRows.reshape({-1});
	const torch::Tensor packedObs = states.index_select(0, flatRows).view({activeSlots, rowsPerSlot, -1});

	// Flatten the slots and rows, so packedPos can index the logits directly.
	const torch::Tensor packedLogits = opponents.ensemble.PackedSlotLogits(packedObs, opponents.slots);
	const torch::Tensor flatLogits = packedLogits.reshape({-1, packedLogits.size(-1)});

	// Clamping keeps a cancelled prelaunch in bounds if a subsequent step grew the packed capacity or active slots.
	const torch::Tensor safePos = opponents.packedPos.clamp(0, flatLogits.size(0) - 1);

	// Put the logits back in row order. Learner rows get an action too, which MergeRecentOpponents ignores.
	const torch::Tensor ownLogits = flatLogits.index_select(0, safePos);
	ModelManager::SampleLogitsInto(ownLogits, rowMasks, deterministic, temperature, noActionFloor, chosen, sampleRng);
	return chosen;
}

void RocketForge::MergeRecentOpponents(
	const GroupOpponentInputs& opponents,
	const torch::Tensor& chosen,
	torch::Tensor& actions,
	torch::Tensor& logProbs
) {
	const torch::Tensor& rows = opponents.rows;
	const torch::Tensor controlled = opponents.packedPos.ge(0);
	actions.index_copy_(0, rows, torch::where(controlled, chosen, actions.index_select(0, rows)));
	logProbs.index_copy_(0, rows, logProbs.index_select(0, rows).masked_fill(controlled, 0));
}

void RocketForge::SampleRecentOpponents(
	const GroupOpponentInputs& opponents,
	const torch::Tensor& states,
	const torch::Tensor& masks,
	bool deterministic,
	float temperature,
	torch::Tensor& actions,
	torch::Tensor& logProbs,
	const torch::Tensor& sampleRng
) {
	const torch::Tensor chosen = SampleRecentOpponentActions(opponents, states, masks, deterministic, temperature, sampleRng);
	MergeRecentOpponents(opponents, chosen, actions, logProbs);
}

int RocketForge::StochasticSlots(const GroupStaticInputs& statics) {
	return static_cast<int>(std::count_if(statics.slots.begin(), statics.slots.end(), [](const GroupStaticSlot& slot) {
		return !slot.deterministic;
	}));
}

torch::Tensor RocketForge::SampleStaticSlot(const GroupStaticSlot& slot, float temperature, const torch::Tensor& sampleRng) {
	// Static opponents act from their own distribution, as whole-batch static inference does.
	const float noActionFloor = 0;
	torch::Tensor actions, logProbs;
	ModelManager::SampleActionsInto(
		*slot.models,
		slot.obs,
		slot.masks,
		slot.deterministic,
		temperature,
		noActionFloor,
		actions,
		logProbs,
		slot.deterministic ? torch::Tensor{} : sampleRng
	);
	return actions;
}

void RocketForge::MergeStaticOpponents(
	const GroupStaticInputs& statics,
	const std::vector<torch::Tensor>& slotActions,
	torch::Tensor& actions,
	torch::Tensor& logProbs
) {
	const torch::Tensor& rows = statics.rows;
	const torch::Tensor& owners = statics.owners;
	torch::Tensor chosen = actions.index_select(0, rows);

	for (size_t slot = 0; slot < slotActions.size(); ++slot)
		chosen = torch::where(owners.eq(static_cast<int64_t>(slot)), slotActions[slot], chosen);

	actions.index_copy_(0, rows, chosen);
	logProbs.index_copy_(0, rows, logProbs.index_select(0, rows).masked_fill(owners.ge(0), 0));
}

RocketForge::GroupStepGraph::GroupStepGraph() = default;

RocketForge::GroupStepGraph::~GroupStepGraph() {
#ifdef RG_CUDA_SUPPORT
	try {
		CancelPrelaunch();
	} catch (...) {
	}

	// The graph and its pool, destroyed after this, may still be running on the stream.
	if (_replayStream) {
		cudaStreamSynchronize(_replayStream);
		cudaStreamDestroy(_replayStream);
	}
#endif
}

void RocketForge::GroupStepGraph::BeginRollout() {
	CancelPrelaunch();

	if (_step.defined())
		_step.zero_();

	_counterStep = 0;
	_rolloutsUntilRetry = std::max(0, _rolloutsUntilRetry - 1);
}

bool RocketForge::GroupStepGraph::Prepare(const GroupStepInputs& inputs) {
#ifdef RG_CUDA_SUPPORT
	if (_prelaunched) {
		if (inputs.step == _counterStep && MakeKey(inputs) == _key)
			return true;

		CancelPrelaunch();
	}

	if ((_step.defined() && _step.device() != inputs.states.device()) || _unusable || _rolloutsUntilRetry > 0 ||
		inputs.step != _counterStep || inputs.step < 0 || inputs.step >= inputs.gridStates.size(1))
		return false;

	if (!_step.defined())
		_step = torch::zeros({1}, inputs.states.options().dtype(torch::kLong));

	const Key key = MakeKey(inputs);

	if (!_graph || key != _key) {
		_graph.reset();

		if (!CanCapture(inputs, key)) {
			_unusable = true;
			return false;
		}

		if (!Capture(inputs)) {
			_rolloutsUntilRetry = 1 << std::min(_failedCaptures, MAX_RETRY_DOUBLINGS);
			_failedCaptures++;
			return false;
		}

		_failedCaptures = 0;
		_key = key;
	}

	return true;
#else
	return false;
#endif
}

void RocketForge::GroupStepGraph::Replay() {
#ifdef RG_CUDA_SUPPORT
	const c10::cuda::CUDAStream caller = c10::cuda::getCurrentCUDAStream(_poolDevice);

	if (_gated && _key.samplers > 0) {
		// A queued ordinary replay can still be reading these host words. Prelaunch already waited before reusing its event.
		if (!_prelaunched)
			_replayed->synchronize();

		ModelManager::ReserveActionSampleRng(_step.device(), _hostRng.narrow(0, 0, _key.samplers));
	}

	if (_prelaunched) {
		_prelaunched = false;
		WriteTicket();
	} else {
		// The gate finds its ticket already written, so it passes as soon as the replay reaches it.
		if (_gated)
			WriteTicket();
		Launch();
	}

	_replayed->block(caller);
	_counterStep++;
#endif
}

bool RocketForge::GroupStepGraph::Prelaunch() {
#ifdef RG_CUDA_SUPPORT
	if (!_graph || _unusable || !_gated || _prelaunched || _counterStep >= _key.gridSteps ||
		_key.generation != ModelManager::CudaGraphGeneration() ||
		(_key.ensemble && _key.ensemble->InputLayoutGeneration() != _key.opponentInputGeneration))
		return false;

	if (_key.samplers > 0)
		_replayed->synchronize();

	Launch();
	_prelaunched = true;
	return true;
#else
	return false;
#endif
}

bool RocketForge::GroupStepGraph::CancelPrelaunch() {
#ifdef RG_CUDA_SUPPORT
	if (!_prelaunched)
		return false;

	_prelaunched = false;
	WriteTicket();
	_replayed->synchronize();

	// The cancelled replay advanced the device counter past the step it didn't take.
	// Its outputs are rewritten by the rerun, so a gate that stopped waiting for it changes nothing.
	_step.sub_(1);
	TakeGateTimeout();
	return true;
#else
	return false;
#endif
}

bool RocketForge::GroupStepGraph::RerunTimedOutStep() {
#ifdef RG_CUDA_SUPPORT
	if (!TakeGateTimeout())
		return false;

	const c10::cuda::CUDAStream caller = c10::cuda::getCurrentCUDAStream(_poolDevice);
	_replayed->synchronize();

	// The timed-out replay advanced the device counter, and the rerun advances it again for the same step.
	_step.sub_(1);

	// The commit left the step's reserved draws in the host words, which the rerun's gate copies once the ticket lets it pass.
	WriteTicket();
	Launch();
	_replayed->block(caller);
	return true;
#else
	return false;
#endif
}

bool RocketForge::GroupStepGraph::TakeGateTimeout() {
	if (!_hostTimedOut.defined())
		return false;

	return std::atomic_ref<uint32_t>(*HostWord(_hostTimedOut)).exchange(0, std::memory_order_acq_rel) != 0;
}

void RocketForge::GroupStepGraph::Launch() {
#ifdef RG_CUDA_SUPPORT
	const c10::cuda::CUDAStream caller = c10::cuda::getCurrentCUDAStream(_poolDevice);
	const c10::cuda::CUDAStream replay = c10::cuda::getStreamFromExternal(_replayStream, _poolDevice);
	_callerReady->record(caller);
	_callerReady->block(replay);

	{
		const c10::cuda::CUDAStreamGuard guard(replay);
		_graph->replay();
	}

	_replayed->record(replay);
#endif
}

void RocketForge::GroupStepGraph::WriteTicket() {
	// The release orders every row the host staged before the ticket the gate reads.
	std::atomic_ref<uint32_t>(*HostWord(_hostTicket)).store(_nextTicket++, std::memory_order_release);
}

bool RocketForge::GroupStepGraph::PrepareGate(const torch::Device& device) {
#ifdef RG_CUDA_SUPPORT
	if (!_replayStream) {
		const c10::cuda::CUDAGuard guard(device);
		C10_CUDA_CHECK(cudaStreamCreateWithFlags(&_replayStream, cudaStreamNonBlocking));
		_callerReady = std::make_unique<c10::cuda::CUDAEvent>();
		_replayed = std::make_unique<c10::cuda::CUDAEvent>();
	}

#ifdef RG_CUDA_MODEL_KERNELS
	if (!_hostTicket.defined()) {
		const auto host = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
		_hostTicket = torch::empty({1}, host);
		_hostTimedOut = torch::empty({1}, host);
		_expectedTicket = torch::zeros({1}, host.pinned_memory(false).device(device));
		const int64_t wordsPerSampler = 2;
		_hostRng = torch::zeros({MAX_SAMPLERS, wordsPerSampler}, host.dtype(torch::kLong));
		_deviceRng = torch::empty_like(_hostRng, _hostRng.options().pinned_memory(false).device(device));

		// The first replay waits for ticket 0, so the word starts one behind it.
		*HostWord(_hostTicket) = _nextTicket - 1;
		*HostWord(_hostTimedOut) = 0;
	}

	return CudaModelKernelAvailable<StepGateStatus>(device, "collection step gate") && MappedDevicePointer(_hostTicket) &&
		MappedDevicePointer(_hostTimedOut) && MappedDevicePointer(_hostRng);
#else
	return false;
#endif
#else
	return false;
#endif
}

RocketForge::GroupStepGraph::Key RocketForge::GroupStepGraph::MakeKey(const GroupStepInputs& inputs) {
	Key key;
	key.policy = &inputs.models.Policy();
	key.sharedHead = inputs.models.SharedHead();
	key.generation = ModelManager::CudaGraphGeneration();
	key.fp16 = inputs.models.Inference().fp16;
	key.deterministic = inputs.deterministic;
	key.temperature = inputs.temperature;
	key.minActionProbability = inputs.minActionProbability;
	key.gridSteps = inputs.gridStates.size(1);
	key.storage = {
		inputs.hostStates.data_ptr(),
		inputs.hostMasks.data_ptr(),
		inputs.states.data_ptr(),
		inputs.masks.data_ptr(),
		inputs.gridStates.data_ptr(),
		inputs.gridMasks.data_ptr(),
		inputs.gridLogProbs.data_ptr(),
		inputs.gridEntropies.data_ptr(),
		inputs.hostActions.data_ptr()
	};

	if (inputs.opponents) {
		key.ensemble = &inputs.opponents->ensemble;
		key.opponentStorage = {
			inputs.opponents->rows.data_ptr(),
			inputs.opponents->hostPackedRows.data_ptr(),
			inputs.opponents->packedRows.data_ptr(),
			inputs.opponents->hostPackedPos.data_ptr(),
			inputs.opponents->packedPos.data_ptr()
		};
		key.opponentSlots = inputs.opponents->slots;
		key.opponentRowsPerSlot = inputs.opponents->rowsPerSlot;
		key.opponentInputGeneration = inputs.opponents->ensemble.InputLayoutGeneration();
	}

	if (inputs.statics) {
		for (const GroupStaticSlot& slot : inputs.statics->slots) {
			const RocketForge::NetworkSet& models = *slot.models;

			// Deterministic and stochastic slots differ in whether they read a reserved draw.
			key.statics.insert(
				key.statics.end(),
				{&models.Policy(),
				 models.SharedHead(),
				 reinterpret_cast<const void*>(static_cast<uintptr_t>(slot.deterministic)),
				 slot.hostObs.data_ptr(),
				 slot.hostMasks.data_ptr(),
				 slot.obs.data_ptr(),
				 slot.masks.data_ptr()}
			);
		}

		key.statics.insert(key.statics.end(), {inputs.statics->hostOwners.data_ptr(), inputs.statics->owners.data_ptr()});
	}

	const int learnerSamplers = 1;
	if (!inputs.deterministic)
		key.samplers = learnerSamplers + (inputs.opponents ? 1 : 0) + (inputs.statics ? StochasticSlots(*inputs.statics) : 0);

	return key;
}

bool RocketForge::GroupStepGraph::CanCapture(const GroupStepInputs& inputs, const Key& key) {
	if (!ModelManager::CanSampleActionsInto(inputs.masks) || key.samplers > MAX_SAMPLERS)
		return false;

	// Static opponents never use the learner's whole-batch sampler, so they can take wider action spaces.
	const bool wide = true;
	if (inputs.statics)
		for (const GroupStaticSlot& slot : inputs.statics->slots)
			if (!ModelManager::CanSampleActionsInto(slot.masks, wide))
				return false;

	return true;
}

bool RocketForge::GroupStepGraph::Capture(const GroupStepInputs& inputs) {
#ifdef RG_CUDA_SUPPORT
	const Key key = MakeKey(inputs);
	const c10::DeviceIndex deviceIndex = inputs.states.device().index();
	const c10::cuda::CUDAStream caller = c10::cuda::getCurrentCUDAStream(deviceIndex);
	const c10::cuda::CUDAGuard deviceGuard(deviceIndex);

	if (!_captureStream || _poolDevice != deviceIndex) {
		const bool highPriority = false;
		_poolDevice = deviceIndex;
		_captureStream = std::make_unique<ExclusiveCudaStream>(deviceIndex, highPriority);
	}

	// LibTorch's pinned-host allocator refuses a pool id whose earlier graphs were all destroyed,
	// so every capture takes a new pool, and the previous one returns its memory once its last replay is done.
	if (_pool) {
		if (_replayStream)
			C10_CUDA_CHECK(cudaStreamSynchronize(_replayStream));

		// Dropping a pool alone keeps its blocks reserved until the whole cache is emptied.
		c10::cuda::CUDACachingAllocator::emptyCache(_pool->id());
		_pool.reset();
	}

	_pool = std::make_unique<at::cuda::MemPool>();

	const c10::cuda::CUDAStream captureStream = _captureStream->Stream();

	// A capture needs a stream of its own, ordered after the caller's queued work.
	at::cuda::CUDAEvent callerReady;
	callerReady.record(caller);
	callerReady.block(captureStream);

#ifdef RG_CUDA_MODEL_KERNELS
	const bool hasCopyKernel = CudaModelKernelAvailable<DeviceByteCopyStatus>(inputs.states.device(), "rollout staging copy");
#else
	const bool hasCopyKernel = false;
#endif

	const bool gated = PrepareGate(inputs.states.device());

	auto graph = std::make_unique<at::cuda::CUDAGraph>();
	bool capturing = false;

	// Around the handler too, since a capture has to end on the stream it began on.
	const c10::cuda::CUDAStreamGuard streamGuard(captureStream);

	try {
		const torch::Tensor& states = inputs.states;
		const torch::Tensor& masks = inputs.masks;
		const bool nonBlocking = true;
		states.copy_(inputs.hostStates, nonBlocking);
		masks.copy_(inputs.hostMasks, nonBlocking);
		if (inputs.opponents)
			inputs.opponents->packedRows.copy_(inputs.opponents->hostPackedRows, nonBlocking);

		// Initialize the captured batch shape's kernels without consuming any action draws.
		for (int i = 0; i < WARMUP_FORWARDS; ++i) {
			ModelManager::InferPolicyProbsFromModels(inputs.models, states, masks, inputs.temperature, inputs.minActionProbability);

			if (inputs.opponents) {
				const auto& opponents = *inputs.opponents;
				const torch::Tensor flatRows = opponents.packedRows.reshape({-1});
				const torch::Tensor packedObs =
					states.index_select(0, flatRows).view({opponents.packedRows.size(0), opponents.packedRows.size(1), -1});
				opponents.ensemble.PackedSlotLogits(packedObs, opponents.slots);
			}

			// Greedy picks, so the warm-up consumes no draws.
			const bool greedy = true;
			const float noActionFloor = 0;

			if (inputs.statics) {
				for (const GroupStaticSlot& slot : inputs.statics->slots) {
					torch::Tensor actions, logProbs;
					ModelManager::SampleActionsInto(
						*slot.models,
						slot.obs,
						slot.masks,
						greedy,
						inputs.temperature,
						noActionFloor,
						actions,
						logProbs
					);
				}
			}
		}

		graph->capture_begin(_pool->id(), cudaStreamCaptureModeThreadLocal);
		capturing = true;
#ifdef RG_CUDA_MODEL_KERNELS
		if (gated) {
			LaunchStepGate(
				static_cast<const uint32_t*>(MappedDevicePointer(_hostTicket)),
				reinterpret_cast<uint32_t*>(_expectedTicket.data_ptr<int32_t>()),
				static_cast<uint32_t*>(MappedDevicePointer(_hostTimedOut)),
				static_cast<const int64_t*>(MappedDevicePointer(_hostRng)),
				_deviceRng.data_ptr<int64_t>(),
				2 * key.samplers,
				GATE_TIMEOUT_NANOSECONDS,
				captureStream
			);
			C10_CUDA_KERNEL_LAUNCH_CHECK();
		}
#endif

		RecordStep(inputs, hasCopyKernel, gated && key.samplers > 0);
		capturing = false;
		TORCH_CHECK(EndCudaCapture(*graph), "CUDA invalidated the capture");
	} catch (const std::exception& error) {
		if (capturing) {
			try {
				EndCudaCapture(*graph);
			} catch (...) {
			}
		}

		if (IsCudaDeviceError(error))
			throw;

		// Later failures in a row are the same story, so only the first is logged.
		if (_failedCaptures == 0)
			RG_LOG(
				"Warning: capturing the collection step as a CUDA graph failed, so collection is slower until a later try works: "
				<< error.what()
			);

		// Ordinary collection may need the memory, above all when the capture ran out of it.
		graph.reset();
		c10::cuda::CUDACachingAllocator::emptyCache(_pool->id());
		_pool.reset();

		// The eager fallback reuses the same staging buffers as the warm-up on the capture stream.
		at::cuda::CUDAEvent warmupDone;
		warmupDone.record(captureStream);
		warmupDone.block(caller);
		return false;
	}

	at::cuda::CUDAEvent captured;
	captured.record(captureStream);
	captured.block(caller);
	_graph = std::move(graph);
	_gated = gated;
	return true;
#else
	return false;
#endif
}

void RocketForge::GroupStepGraph::RecordStep(const GroupStepInputs& inputs, bool hasCopyKernel, bool stagedRng) {
#ifdef RG_CUDA_SUPPORT
	const torch::Tensor& states = inputs.states;
	const torch::Tensor& masks = inputs.masks;
	TORCH_CHECK(
		states.is_contiguous() && masks.is_contiguous() && inputs.hostStates.is_contiguous() && inputs.hostMasks.is_contiguous() &&
			inputs.hostActions.is_contiguous() && states.nbytes() == inputs.hostStates.nbytes() &&
			masks.nbytes() == inputs.hostMasks.nbytes(),
		"Mismatched step rows"
	);

	CopyStepRows(states, inputs.hostStates, cudaMemcpyHostToDevice, hasCopyKernel);
	CopyStepRows(masks, inputs.hostMasks, cudaMemcpyHostToDevice, hasCopyKernel);

	const GroupOpponentInputs* opponents = inputs.opponents;
	const GroupStaticInputs* statics = inputs.statics;

	if (opponents) {
		TORCH_CHECK(
			opponents->packedRows.is_contiguous() && opponents->hostPackedRows.is_contiguous() &&
				opponents->packedRows.nbytes() == opponents->hostPackedRows.nbytes() && opponents->packedPos.is_contiguous() &&
				opponents->hostPackedPos.is_contiguous() && opponents->packedPos.nbytes() == opponents->hostPackedPos.nbytes(),
			"Mismatched packed opponent buffers"
		);
		CopyStepRows(opponents->packedRows, opponents->hostPackedRows, cudaMemcpyHostToDevice, hasCopyKernel);
		CopyStepRows(opponents->packedPos, opponents->hostPackedPos, cudaMemcpyHostToDevice, hasCopyKernel);
	}

	if (statics) {
		TORCH_CHECK(
			statics->owners.is_contiguous() && statics->owners.nbytes() == statics->hostOwners.nbytes(),
			"Mismatched static owners"
		);
		CopyStepRows(statics->owners, statics->hostOwners, cudaMemcpyHostToDevice, hasCopyKernel);

		for (const GroupStaticSlot& slot : statics->slots) {
			TORCH_CHECK(
				slot.obs.is_contiguous() && slot.masks.is_contiguous() && slot.obs.nbytes() == slot.hostObs.nbytes() &&
					slot.masks.nbytes() == slot.hostMasks.nbytes(),
				"Mismatched static rows"
			);
			CopyStepRows(slot.obs, slot.hostObs, cudaMemcpyHostToDevice, hasCopyKernel);
			CopyStepRows(slot.masks, slot.hostMasks, cudaMemcpyHostToDevice, hasCopyKernel);
		}
	}

	// Opponents only read the uploaded rows, so their forwards can start here and run alongside the learner's.
	// Each then samples from its own reserved draw, so the order the streams run in doesn't change any action.
	// Without staged draws, each sampler takes the device generator's next offset when it is issued,
	// so the opponents are issued after the learner, in the same order as eager collection.
	const size_t sideJobs = (opponents ? 1 : 0) + (statics ? statics->slots.size() : 0);
	const c10::cuda::CUDAStream current = c10::cuda::getCurrentCUDAStream(_poolDevice);
	const bool highPriority = false;
	while (_opponentStreams.size() < sideJobs)
		_opponentStreams.push_back(std::make_unique<ExclusiveCudaStream>(_poolDevice, highPriority));

	at::cuda::CUDAEvent uploaded;
	if (sideJobs > 0)
		uploaded.record(current);

	std::vector<at::cuda::CUDAEvent> sideDone(sideJobs);
	size_t nextStream = 0;

	const auto runOnSideStream = [&](const std::function<void()>& job) {
		const c10::cuda::CUDAStream stream = _opponentStreams[nextStream]->Stream();
		uploaded.block(stream);
		const c10::cuda::CUDAStreamGuard guard(stream);
		job();
		sideDone[nextStream++].record(stream);
	};

	torch::Tensor recentActions;
	std::vector<torch::Tensor> staticActions;

	const auto startOpponents = [&] {
		if (opponents)
			runOnSideStream([&] {
				const torch::Tensor rng = stagedRng ? _deviceRng[1] : torch::Tensor{};
				recentActions = SampleRecentOpponentActions(*opponents, states, masks, inputs.deterministic, inputs.temperature, rng);
			});

		if (statics) {
			const int64_t firstStaticSampler = opponents ? 2 : 1;
			int64_t sampler = firstStaticSampler;

			for (const GroupStaticSlot& slot : statics->slots)
				runOnSideStream([&] {
					const torch::Tensor rng = stagedRng && !slot.deterministic ? _deviceRng[sampler++] : torch::Tensor{};
					staticActions.push_back(SampleStaticSlot(slot, inputs.temperature, rng));
				});
		}
	};

	if (stagedRng)
		startOpponents();

	const int64_t stepDim = 1;
	inputs.gridStates.index_copy_(stepDim, _step, states.unsqueeze(stepDim));
	inputs.gridMasks.index_copy_(stepDim, _step, masks.unsqueeze(stepDim));

	torch::Tensor actions, logProbs, entropies;
	ModelManager::SampleActionsInto(
		inputs.models,
		states,
		masks,
		inputs.deterministic,
		inputs.temperature,
		inputs.minActionProbability,
		actions,
		logProbs,
		stagedRng ? _deviceRng[0] : torch::Tensor{},
		&entropies
	);

	if (!stagedRng)
		startOpponents();

	for (at::cuda::CUDAEvent& done : sideDone)
		done.block(current);

	if (opponents)
		MergeRecentOpponents(*opponents, recentActions, actions, logProbs);
	if (statics)
		MergeStaticOpponents(*statics, staticActions, actions, logProbs);

	inputs.gridLogProbs.index_copy_(stepDim, _step, logProbs.unsqueeze(stepDim));
	inputs.gridEntropies.index_copy_(stepDim, _step, entropies.unsqueeze(stepDim));
	_step.add_(1);

	TORCH_CHECK(actions.is_contiguous() && actions.nbytes() == inputs.hostActions.nbytes(), "Mismatched step actions");
	CopyStepRows(inputs.hostActions, actions, cudaMemcpyDeviceToHost, hasCopyKernel);
#endif
}
