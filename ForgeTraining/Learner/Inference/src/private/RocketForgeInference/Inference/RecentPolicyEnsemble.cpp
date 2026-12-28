#include <RocketForgeInference/Inference/RecentPolicyEnsemble.h>

#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeInference/Networks/Layers/ModelActivation.h>

#include <ATen/CPUGeneratorImpl.h>
#include <ATen/ops/layer_norm.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>

#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>
#include <cuda_runtime_api.h>
#include <RocketForgeInference/Inference/CudaCapture.h>
#include <RocketForgeInference/Inference/ExclusiveCudaStream.h>
#endif

namespace {
	constexpr int64_t MIN_GRAPH_ROWS_PER_SLOT = 16;
	constexpr int64_t GRAPH_ROWS_PER_SLOT_QUANTUM = 16;
	constexpr size_t MAX_GRAPH_VARIANTS = 5;
	constexpr bool LOW_PRIORITY = false;
	constexpr float LAYER_NORM_EPSILON = 1e-5f;

	// Eager passes before capture, so lazy allocations and kernel selection happen outside the captured graph.
	constexpr int GRAPH_WARMUP_PASSES = 3;

	bool SameConfig(const RocketForge::ModelConfig& a, const RocketForge::ModelConfig& b) {
		return a.numInputs == b.numInputs && a.numOutputs == b.numOutputs && a.layerSizes == b.layerSizes && a.encoder == b.encoder &&
			a.customEncoder == b.customEncoder && a.gameMode == b.gameMode && (a.layerSizes.empty() || a.Activation() == b.Activation()) &&
			a.addLayerNorm == b.addLayerNorm && a.denseNormAffine == b.denseNormAffine && a.addOutputLayer == b.addOutputLayer;
	}

#ifdef RG_CUDA_SUPPORT
	// Fork and rejoin the capture stream so independent slot forwards can replay concurrently.
	// The side streams are exclusive for the same reason the capture stream is: their work is part of the graph.
	void RunSideBySide(
		std::vector<std::unique_ptr<RocketForge::ExclusiveCudaStream>>& streams,
		c10::DeviceIndex device,
		size_t jobs,
		const std::function<void(size_t)>& job
	) {
		const c10::cuda::CUDAStream current = c10::cuda::getCurrentCUDAStream(device);
		const bool highPriority = false;

		while (streams.size() + 1 < jobs)
			streams.push_back(std::make_unique<RocketForge::ExclusiveCudaStream>(device, highPriority));

		at::cuda::CUDAEvent inputsReady;
		inputsReady.record(current);
		std::vector<at::cuda::CUDAEvent> jobsDone(jobs - 1);

		for (size_t i = 1; i < jobs; ++i) {
			const c10::cuda::CUDAStream stream = streams[i - 1]->Stream();
			inputsReady.block(stream);
			const c10::cuda::CUDAStreamGuard guard(stream);
			job(i);
			jobsDone[i - 1].record(stream);
		}

		job(0);
		for (at::cuda::CUDAEvent& done : jobsDone)
			done.block(current);
	}

	bool CapturingOn(const torch::Tensor& value) {
		return value.is_cuda() && at::cuda::currentStreamCaptureStatusMayInitCtx() == at::cuda::CaptureStatus::Active;
	}
#endif

	int64_t GetGraphCapacity(int64_t rows) {
		if (rows <= MIN_GRAPH_ROWS_PER_SLOT)
			return MIN_GRAPH_ROWS_PER_SLOT;
		if (rows > INT64_MAX - (GRAPH_ROWS_PER_SLOT_QUANTUM - 1))
			return rows;

		return ((rows + GRAPH_ROWS_PER_SLOT_QUANTUM - 1)
			/ GRAPH_ROWS_PER_SLOT_QUANTUM) * GRAPH_ROWS_PER_SLOT_QUANTUM;
	}
}

struct RocketForge::RecentPolicyEnsemble::Impl {
	struct StackedModel {
		std::optional<ModelConfig> config;
		std::vector<torch::Tensor> parameters;
		std::vector<std::unique_ptr<Model>> slotModels;

#ifdef RG_CUDA_SUPPORT
		// Side streams for every slot after the first, kept so each capture reuses them.
		// The ensemble declares its stacked models before its graphs, so these outlive every graph that forked onto them.
		mutable std::vector<std::unique_ptr<ExclusiveCudaStream>> slotStreams;
#endif

		void Initialize(Model& model, int slotCount, bool perSlot) {
			config = model.config;

			// The fused dense path assumes alternating linear and normalization parameters.
			// Keep a full module per attention slot so the encoder uses the same forward path as the learner.
			if (perSlot) {
				slotModels.resize(slotCount);
				return;
			}

			parameters.clear();
			for (const torch::Tensor& parameter : model.parameters()) {
				std::vector<int64_t> sizes = { slotCount };
				sizes.insert(sizes.end(), parameter.sizes().begin(), parameter.sizes().end());
				parameters.push_back(torch::empty(sizes, parameter.options()));
			}
		}

		bool IsCompatible(Model& model) const {
			if (!config.has_value() || !SameConfig(config.value(), model.config))
				return false;
			if (!slotModels.empty())
				return true;

			const std::vector<torch::Tensor> source = model.parameters();
			if (source.size() != parameters.size())
				return false;

			for (size_t i = 0; i < source.size(); i++) {
				if (parameters[i].slice(0, 0, 1).squeeze(0).sizes() != source[i].sizes())
					return false;
			}

			return true;
		}

		void CopySlot(int slot, Model& model) {
			torch::NoGradGuard guard;
			const std::vector<torch::Tensor> source = model.parameters();

			if (!slotModels.empty()) {
				if (!slotModels[slot]) {
					// Dense slot storage is immediately overwritten and must not advance the learner's RNG.
					if (model.config.HasEncoder())
						slotModels[slot] = model.MakeEmptyClone();
					else
						slotModels[slot] =
							std::make_unique<Model>(model.modelName, model.config, model.device, at::detail::createCPUGenerator());
				}

				const auto destination = slotModels[slot]->parameters();
				for (size_t i = 0; i < source.size(); ++i)
					destination[i].copy_(source[i], true);
				return;
			}

			for (size_t i = 0; i < source.size(); i++)
				parameters[i][slot].copy_(source[i], true);
		}

		torch::Tensor Forward(torch::Tensor value) const {
			const int64_t activeSlots = value.size(0);

			if (!slotModels.empty()) {
				std::vector<torch::Tensor> outputs(activeSlots);
#ifdef RG_CUDA_SUPPORT
				if (activeSlots > 1 && CapturingOn(value)) {
					const auto forward = [&](size_t slot) { outputs[slot] = slotModels[slot]->Forward(value[slot]); };
					RunSideBySide(slotStreams, value.device().index(), activeSlots, forward);
					return torch::stack(outputs);
				}
#endif
				for (int64_t slot = 0; slot < activeSlots; ++slot)
					outputs[slot] = slotModels[slot]->Forward(value[slot]);
				return torch::stack(outputs);
			}

			size_t parameterIdx = 0;
			for (size_t layerIdx = 0; layerIdx < config->layerSizes.size(); layerIdx++) {
				torch::Tensor weight = parameters[parameterIdx++].narrow(0, 0, activeSlots);
				torch::Tensor bias = parameters[parameterIdx++].narrow(0, 0, activeSlots);
				value = torch::baddbmm(bias.unsqueeze(1), value, weight.transpose(1, 2));

				if (config->addLayerNorm) {
					value = at::layer_norm(
						value, { value.size(-1) }, std::nullopt, std::nullopt,
						LAYER_NORM_EPSILON, true);

					if (config->denseNormAffine) {
						auto weight = parameters[parameterIdx++].narrow(0, 0, activeSlots);
						auto bias = parameters[parameterIdx++].narrow(0, 0, activeSlots);
						value = torch::addcmul(bias.unsqueeze(1), value, weight.unsqueeze(1));
					}
				}

				value = RocketForge::ApplyModelActivation(value, config->Activation());
			}

			if (config->addOutputLayer) {
				torch::Tensor weight = parameters[parameterIdx++].narrow(0, 0, activeSlots);
				torch::Tensor bias = parameters[parameterIdx++].narrow(0, 0, activeSlots);
				value = torch::baddbmm(bias.unsqueeze(1), value, weight.transpose(1, 2));
			}

			return value;
		}
	};

#ifdef RG_CUDA_SUPPORT
	struct GraphKey {
		int64_t activeSlots = 0;
		int64_t rowsPerSlot = 0;
		float temperature = 1;
		float minActionProbability = 0;
		Output output;

		bool operator<(const GraphKey& other) const {
			return std::tie(activeSlots, rowsPerSlot, temperature, minActionProbability, output) <
				std::tie(other.activeSlots, other.rowsPerSlot, other.temperature, other.minActionProbability, other.output);
		}
	};

	struct GraphEntry {
		torch::Tensor staticObs;
		torch::Tensor staticMasks;
		torch::Tensor staticOutput;
		std::optional<ExclusiveCudaStream> captureStream;
		at::cuda::CUDAEvent inputsReady;
		at::cuda::CUDAEvent graphDone;
		at::cuda::CUDAGraph graph;
		uint64_t lastUsed = 0;
		bool captured = false;
	};

	/** Set by a failed graph; every variant runs the same networks, so none is captured after it. */
	bool graphsFailed = false;
#endif

	Impl(int slotCount, std::optional<bool> perSlot) : slotCount(slotCount), requestedPerSlot(perSlot) {
		if (slotCount <= 0)
			throw std::invalid_argument("RecentPolicyEnsemble slot count must be positive");
	}

	int slotCount;
	std::optional<bool> requestedPerSlot;
	bool perSlot = false;
	std::vector<uint8_t> populatedSlots;
	std::vector<torch::Tensor> inputAffines;
	uint64_t inputLayoutGeneration = 0;
	StackedModel sharedHead;
	StackedModel policy;
	bool hasSharedHead = false;
	RecentPolicyEnsembleStats stats = {};
#ifdef RG_CUDA_SUPPORT
	// SlotLogits' side streams, kept so each capture reuses them.
	// Declared before the graphs so the graphs are destroyed first.
	std::vector<std::unique_ptr<ExclusiveCudaStream>> logitStreams;

	std::map<GraphKey, std::unique_ptr<GraphEntry>> graphs;
	uint64_t graphUseSequence = 0;
#endif

	bool IsInitialized() const {
		return policy.config.has_value();
	}

	bool IsCompatible(const RocketForge::NetworkSet& models) const {
		if (!IsInitialized() || !models.Find(RocketForge::POLICY_MODEL_NAME))
			return false;
		if ((models.SharedHead() != nullptr) != hasSharedHead)
			return false;
		return policy.IsCompatible(models.Policy()) && (!hasSharedHead || sharedHead.IsCompatible(*models.SharedHead()));
	}

	void Initialize(const RocketForge::NetworkSet& models) {
		if (!models.Find(RocketForge::POLICY_MODEL_NAME))
			throw std::invalid_argument("RecentPolicyEnsemble requires a policy model");

		hasSharedHead = models.SharedHead() != nullptr;
		const bool attention = models.Policy().config.HasEncoder() || (hasSharedHead && models.SharedHead()->config.HasEncoder());
		if (attention && requestedPerSlot == false)
			throw std::invalid_argument("perSlotOpponentInference must be enabled for a policy with an encoder");

		perSlot = requestedPerSlot.value_or(attention);

		if (hasSharedHead)
			sharedHead.Initialize(*models.SharedHead(), slotCount, perSlot);
		policy.Initialize(models.Policy(), slotCount, perSlot);
		populatedSlots.assign(slotCount, 0);
	}

	torch::Tensor InferEager(torch::Tensor obs, torch::Tensor actionMasks, float temperature, float minActionProbability) {
		if (hasSharedHead)
			obs = sharedHead.Forward(obs);

		return RocketForge::PolicyProbsFromLogits(policy.Forward(obs), actionMasks, temperature, minActionProbability);
	}

#ifdef RG_CUDA_SUPPORT
	torch::Tensor TryInferGraph(
		torch::Tensor obs,
		torch::Tensor actionMasks,
		float temperature,
		float minActionProbability,
		Output output
	) {
		if (!obs.is_cuda() || torch::GradMode::is_enabled() || graphsFailed)
			return {};

		const int64_t actualRows = obs.size(1);
		const int64_t capacity = GetGraphCapacity(actualRows);
		const GraphKey key = {obs.size(0), capacity, temperature, minActionProbability, output};
		auto graphItr = graphs.find(key);

		if (graphItr == graphs.end()) {
			if (graphs.size() >= MAX_GRAPH_VARIANTS) {
				// Active-slot changes produce disjoint keys.
				// Evict the coldest variant instead of permanently forcing every new topology back to eager mode.
				auto evictionItr = std::min_element(graphs.begin(), graphs.end(), [](const auto& a, const auto& b) {
					return a.second->lastUsed < b.second->lastUsed;
				});

				// An ensemble replay may still be running after Run() has returned, because the caller stream only waits asynchronously.
				// Retire the graph safely.
				if (evictionItr->second->captured)
					evictionItr->second->graphDone.synchronize();

				graphs.erase(evictionItr);
				stats.graphEvictions++;
			}

			graphItr = graphs.emplace(key, std::make_unique<GraphEntry>()).first;
		}

		GraphEntry& entry = *graphItr->second;
		entry.lastUsed = ++graphUseSequence;

		if (!entry.captureStream)
			entry.captureStream.emplace(obs.device().index(), LOW_PRIORITY);

		const c10::cuda::CUDAStream stream = entry.captureStream->Stream();
		c10::cuda::CUDAStream callerStream = c10::cuda::getCurrentCUDAStream(obs.device().index());
		entry.inputsReady.record(callerStream);
		entry.inputsReady.block(stream);
		c10::cuda::CUDAStreamGuard streamGuard(stream.unwrap());

		bool captureStarted = false;
		auto endFailedCapture = [&]() {
			if (!captureStarted)
				return;
			try {
				RocketForge::EndCudaCapture(entry.graph);
			} catch (...) {
			}
			captureStarted = false;
		};

		try {
			if (!entry.captured) {
				entry.staticObs = torch::zeros({ obs.size(0), capacity, obs.size(2) }, obs.options());
				entry.staticMasks = torch::ones({ obs.size(0), capacity, actionMasks.size(2) }, actionMasks.options());
				entry.staticObs.narrow(1, 0, actualRows).copy_(obs, true);
				entry.staticMasks.narrow(1, 0, actualRows).copy_(actionMasks, true);
				for (int i = 0; i < GRAPH_WARMUP_PASSES; i++)
					entry.staticOutput = InferEager(entry.staticObs, entry.staticMasks, temperature, minActionProbability);

				entry.graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
				captureStarted = true;
				torch::Tensor probs = InferEager(entry.staticObs, entry.staticMasks, temperature, minActionProbability);
				if (output == Output::Probabilities)
					entry.staticOutput = probs;
				else if (output == Output::Greedy)
					entry.staticOutput = probs.argmax(-1);
				else
					entry.staticOutput = torch::multinomial(probs.flatten(0, 1), 1, true).reshape({probs.size(0), probs.size(1)});
				captureStarted = false;
				TORCH_CHECK(RocketForge::EndCudaCapture(entry.graph), "CUDA invalidated the capture");
				entry.captured = true;
				stats.captures++;
			} else {
				entry.staticObs.narrow(1, 0, actualRows).copy_(obs, true);
				entry.staticMasks.narrow(1, 0, actualRows).copy_(actionMasks, true);
			}

			entry.graph.replay();
			torch::Tensor result = entry.staticOutput.narrow(1, 0, actualRows).clone();
			result.record_stream(callerStream.unwrap());
			entry.graphDone.record(stream);
			entry.graphDone.block(callerStream);
			stats.replays++;
			stats.graphEntries = graphs.size();
			stats.actualRows += obs.size(0) * actualRows;
			stats.evaluatedRows += obs.size(0) * capacity;
			return result;
		} catch (const std::exception& error) {
			endFailedCapture();
			graphs.erase(key);
			stats.captureFailures++;
			if (RocketForge::IsCudaDeviceError(error) || RocketForge::IsCudaOutOfMemory(error))
				throw;

			graphsFailed = true;
			RG_LOG("Warning: recent opponents can't run as a CUDA graph, so they run without one, which is slower: " << error.what());
			return {};
		}
	}
#endif
};

RocketForge::RecentPolicyEnsemble::RecentPolicyEnsemble(int slotCount, std::optional<bool> perSlotInference) :
		impl(std::make_unique<Impl>(slotCount, perSlotInference)) {
}

RocketForge::RecentPolicyEnsemble::~RecentPolicyEnsemble() = default;

bool RocketForge::RecentPolicyEnsemble::UsesPerSlotInference() const {
	return impl->perSlot;
}

int RocketForge::RecentPolicyEnsemble::SlotCount() const {
	return impl->slotCount;
}

uint64_t RocketForge::RecentPolicyEnsemble::InputLayoutGeneration() const {
	return impl->inputLayoutGeneration;
}

bool RocketForge::RecentPolicyEnsemble::IsInitialized() const {
	return impl->IsInitialized();
}

bool RocketForge::RecentPolicyEnsemble::IsCompatible(const RocketForge::NetworkSet& models) const {
	return impl->IsCompatible(models);
}

void RocketForge::RecentPolicyEnsemble::SetSlot(int slot, const RocketForge::NetworkSet& models) {
	if (slot < 0 || slot >= impl->slotCount)
		throw std::out_of_range("RecentPolicyEnsemble slot is out of range");
	if (!impl->IsInitialized())
		impl->Initialize(models);
	if (!impl->IsCompatible(models))
		throw std::invalid_argument("RecentPolicyEnsemble model architecture does not match existing slots");

	impl->policy.CopySlot(slot, models.Policy());
	if (impl->hasSharedHead)
		impl->sharedHead.CopySlot(slot, *models.SharedHead());

	const auto& affine = (impl->hasSharedHead ? *models.SharedHead() : models.Policy()).GetInputAffine();
	if (affine.defined() && impl->inputAffines.empty())
		impl->inputAffines.resize(impl->slotCount);

	if (!impl->inputAffines.empty()) {
		torch::Tensor& slotAffine = impl->inputAffines[slot];

		// A captured graph reads the slot's statistics, so a refresh writes them in place.
		if (affine.defined() && slotAffine.defined() && slotAffine.sizes() == affine.sizes())
			slotAffine.copy_(affine);
		else if (affine.defined() || slotAffine.defined()) {
			slotAffine = affine.defined() ? affine.clone() : torch::Tensor{};
			++impl->inputLayoutGeneration;
		}
	}

	impl->populatedSlots[slot] = 1;
	impl->stats.weightCopies++;
}

torch::Tensor RocketForge::RecentPolicyEnsemble::InferPolicyProbs(
	torch::Tensor obs,
	torch::Tensor actionMasks,
	float temperature,
	float minActionProbability,
	bool useCudaGraph
) {
	return Infer(std::move(obs), std::move(actionMasks), temperature, minActionProbability, useCudaGraph, Output::Probabilities);
}

torch::Tensor RocketForge::RecentPolicyEnsemble::Infer(
	torch::Tensor obs,
	torch::Tensor actionMasks,
	float temperature,
	float minActionProbability,
	bool useCudaGraph,
	Output output
) {
	if (!impl->IsInitialized())
		throw std::runtime_error("RecentPolicyEnsemble has no populated slots");

	const bool validShapes = obs.dim() == 3 && actionMasks.dim() == 3 && obs.size(0) == actionMasks.size(0) && obs.size(0) > 0 &&
		obs.size(0) <= impl->slotCount && obs.size(1) == actionMasks.size(1);
	if (!validShapes)
		throw std::invalid_argument("RecentPolicyEnsemble inputs have invalid shapes");

	const auto activeEnd = impl->populatedSlots.begin() + obs.size(0);
	if (std::find(impl->populatedSlots.begin(), activeEnd, 0) != activeEnd)
		throw std::invalid_argument("RecentPolicyEnsemble inputs reference an empty slot");

	// Normalize outside graph capture so replacing a slot can also replace its input statistics.
	if (!impl->inputAffines.empty()) {
		auto rows = obs.unbind(0);
		for (size_t slot = 0; slot < rows.size(); ++slot)
			rows[slot] = Model::ApplyInputAffine(rows[slot], impl->inputAffines[slot]);
		obs = torch::stack(rows);
	}

#ifdef RG_CUDA_SUPPORT
	if (useCudaGraph) {
		torch::Tensor result = impl->TryInferGraph(obs, actionMasks, temperature, minActionProbability, output);
		if (result.defined())
			return result;
		impl->stats.fallbacks++;
	}
#else
	if (useCudaGraph)
		impl->stats.fallbacks++;
#endif

	impl->stats.actualRows += obs.size(0) * obs.size(1);
	impl->stats.evaluatedRows += obs.size(0) * obs.size(1);

	torch::Tensor probs = impl->InferEager(obs, actionMasks, temperature, minActionProbability);
	if (output == Output::Probabilities)
		return probs;
	if (output == Output::Greedy)
		return probs.argmax(-1);

	return torch::multinomial(probs.reshape({-1, probs.size(2)}), 1, true).view({probs.size(0), probs.size(1)});
}

void RocketForge::RecentPolicyEnsemble::InferActions(
	torch::Tensor obs,
	torch::Tensor actionMasks,
	bool deterministic,
	float temperature,
	torch::Tensor* outActions,
	float minActionProbability,
	bool useCudaGraph
) {
	torch::Tensor actions = Infer(
		std::move(obs),
		std::move(actionMasks),
		temperature,
		minActionProbability,
		useCudaGraph,
		deterministic ? Output::Greedy : Output::Sampled
	);

	if (outActions)
		*outActions = std::move(actions);
}

torch::Tensor RocketForge::RecentPolicyEnsemble::SlotLogits(const torch::Tensor& obs, uint32_t slots) {
	if (!impl->IsInitialized())
		throw std::runtime_error("RecentPolicyEnsemble has no populated slots");

	const int bits = std::numeric_limits<uint32_t>::digits;
	if (obs.dim() != 2 || slots == 0 || (impl->slotCount < bits && (slots >> impl->slotCount) != 0))
		throw std::invalid_argument("RecentPolicyEnsemble slot logits need [row, feature] inputs and existing slots");

	std::vector<int> used;

	for (int slot = 0; slot < impl->slotCount && slot < bits; ++slot) {
		if (((slots >> slot) & 1) == 0)
			continue;

		if (!impl->populatedSlots[slot])
			throw std::invalid_argument("RecentPolicyEnsemble slot logits reference an empty slot");
		used.push_back(slot);
	}

	const auto slotInputs = [&](int slot) {
		return impl->inputAffines.empty() ? obs : Model::ApplyInputAffine(obs, impl->inputAffines[slot]);
	};

	impl->stats.actualRows += obs.size(0) * used.size();

	// Stacked dense slots run as one batched forward, so they evaluate every slot up to the last one used.
	if (!impl->perSlot) {
		const int activeSlots = used.back() + 1;
		std::vector<torch::Tensor> inputs;
		for (int slot = 0; slot < activeSlots; ++slot)
			inputs.push_back(impl->populatedSlots[slot] ? slotInputs(slot) : obs);

		torch::Tensor value = torch::stack(inputs);
		if (impl->hasSharedHead)
			value = impl->sharedHead.Forward(value);

		impl->stats.evaluatedRows += obs.size(0) * activeSlots;
		const auto dense = impl->policy.Forward(value);
		if (used.size() == impl->slotCount)
			return dense;

		std::vector<torch::Tensor> logits(impl->slotCount, dense[used.front()]);
		for (int slot : used)
			logits[slot] = dense[slot];
		return torch::stack(logits);
	}

	impl->stats.evaluatedRows += obs.size(0) * used.size();
	std::vector<torch::Tensor> logits(impl->slotCount);
	const auto forward = [&](size_t i) {
		const int slot = used[i];
		torch::Tensor value = slotInputs(slot);
		if (impl->hasSharedHead)
			value = impl->sharedHead.slotModels[slot]->Forward(value);
		logits[slot] = impl->policy.slotModels[slot]->Forward(value);
	};

#ifdef RG_CUDA_SUPPORT
	if (used.size() > 1 && CapturingOn(obs))
		RunSideBySide(impl->logitStreams, obs.device().index(), used.size(), forward);
	else
#endif
		for (size_t i = 0; i < used.size(); ++i)
			forward(i);

	for (torch::Tensor& slotLogits : logits)
		if (!slotLogits.defined())
			slotLogits = logits[used.front()];
	return torch::stack(logits);
}

torch::Tensor RocketForge::RecentPolicyEnsemble::PackedSlotLogits(const torch::Tensor& obs, uint32_t slots) {
	if (!impl->IsInitialized())
		throw std::runtime_error("RecentPolicyEnsemble has no populated slots");

	const int bits = std::numeric_limits<uint32_t>::digits;
	if (obs.dim() != 3 || slots == 0 || (impl->slotCount < bits && (slots >> impl->slotCount) != 0))
		throw std::invalid_argument("RecentPolicyEnsemble packed slot logits need [activeSlot, row, feature] inputs and existing slots");

	std::vector<int> used;

	for (int slot = 0; slot < impl->slotCount && slot < bits; ++slot) {
		if (((slots >> slot) & 1) == 0)
			continue;

		if (!impl->populatedSlots[slot])
			throw std::invalid_argument("RecentPolicyEnsemble packed slot logits reference an empty slot");
		used.push_back(slot);
	}

	if (obs.size(0) != static_cast<int64_t>(used.size()))
		throw std::invalid_argument("RecentPolicyEnsemble packed slot logits input count must match set slots");

	const auto slotInputs = [&](int slot, const torch::Tensor& rows) {
		return impl->inputAffines.empty() ? rows : Model::ApplyInputAffine(rows, impl->inputAffines[slot]);
	};

	const int64_t rowsPerSlot = obs.size(1);
	impl->stats.actualRows += rowsPerSlot * used.size();

	// Stacked dense slots run as one batched forward up to the highest set slot, then keep only the set slots.
	if (!impl->perSlot) {
		const int activeSlots = used.back() + 1;
		std::vector<torch::Tensor> inputs;
		inputs.reserve(activeSlots);
		size_t usedIdx = 0;

		for (int slot = 0; slot < activeSlots; ++slot) {
			if (usedIdx < used.size() && used[usedIdx] == slot) {
				inputs.push_back(slotInputs(slot, obs[static_cast<int64_t>(usedIdx)]));
				++usedIdx;
			} else {
				const torch::Tensor fallback = obs[0];
				inputs.push_back(impl->populatedSlots[slot] ? slotInputs(slot, fallback) : fallback);
			}
		}

		torch::Tensor value = torch::stack(inputs);
		if (impl->hasSharedHead)
			value = impl->sharedHead.Forward(value);

		impl->stats.evaluatedRows += rowsPerSlot * activeSlots;
		const torch::Tensor dense = impl->policy.Forward(value);
		if (static_cast<int>(used.size()) == activeSlots)
			return dense;

		std::vector<torch::Tensor> activeLogits;
		activeLogits.reserve(used.size());

		for (int slot : used)
			activeLogits.push_back(dense[slot]);

		return torch::stack(activeLogits);
	}

	impl->stats.evaluatedRows += rowsPerSlot * used.size();
	std::vector<torch::Tensor> logits(used.size());
	const auto forward = [&](size_t i) {
		const int slot = used[i];
		torch::Tensor value = slotInputs(slot, obs[static_cast<int64_t>(i)]);
		if (impl->hasSharedHead)
			value = impl->sharedHead.slotModels[slot]->Forward(value);
		logits[i] = impl->policy.slotModels[slot]->Forward(value);
	};

#ifdef RG_CUDA_SUPPORT
	if (used.size() > 1 && CapturingOn(obs))
		RunSideBySide(impl->logitStreams, obs.device().index(), used.size(), forward);
	else
#endif
		for (size_t i = 0; i < used.size(); ++i)
			forward(i);

	return torch::stack(logits);
}

RocketForge::RecentPolicyEnsembleStats RocketForge::RecentPolicyEnsemble::GetStats() const {
	RecentPolicyEnsembleStats result = impl->stats;
#ifdef RG_CUDA_SUPPORT
	result.graphEntries = impl->graphs.size();
#endif
	return result;
}

void RocketForge::RecentPolicyEnsemble::ResetStats() {
	const uint64_t weightCopies = impl->stats.weightCopies;
	impl->stats = {};
	impl->stats.weightCopies = weightCopies;
#ifdef RG_CUDA_SUPPORT
	impl->stats.graphEntries = impl->graphs.size();
#endif
}
