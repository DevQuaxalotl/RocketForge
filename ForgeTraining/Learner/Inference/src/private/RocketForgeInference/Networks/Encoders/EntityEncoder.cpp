#include "EntityEncoder.h"
#include <RocketForgeInference/Networks/Layers/FusedEncoderLayers.h>
#include <RocketForgeInference/Networks/Layers/LinearInitialization.h>
#include <RocketForgeInference/Networks/Layers/ModelActivation.h>
#include <RocketForgeInference/Networks/Layers/ProjectionBias.h>
#include <RocketForgeInference/Networks/Layers/TwiceDifferentiableNorm.h>
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
#include <RocketForgeInference/Networks/Layers/SingleQueryAttention.h>
#endif
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RLGymCPP/CommonValues.h>
#include <ATen/autocast_mode.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <torch/serialize.h>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>

using namespace RocketForge;
using namespace RocketForge::Entity;
using namespace torch::nn;
using torch::Tensor;
namespace Layout = RocketForge::EntityObsLayout;

namespace {
	bool FixedMemory(Tokens group) {
		return group == Tokens::InputEntities || group == Tokens::InputEntitiesAndPads;
	}

	Tensor ApplyNorm(LayerNorm& norm, const Tensor& input, bool higherDerivatives) {
		return higherDerivatives ? NormalizeTwiceDifferentiable(input, norm->weight, norm->bias, norm->options.eps()) : norm(input);
	}

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	FusedLayers::Linear Fused(const Linear& layer) {
		return {layer->weight, layer->bias};
	}

	FusedLayers::Norm Fused(const LayerNorm& norm) {
		return {norm->weight, norm->bias, norm->options.eps()};
	}
#endif
}

EntityEncoderImpl::EntityEncoderImpl(
	int obsWidth,
	const EncoderPlan& plan,
	const std::optional<at::Generator>& generator,
	RocketSim::GameMode gameMode
) :
		_obsWidth(obsWidth),
		_gameMode(gameMode),
		_plan(plan) {
	_plan.Validate();
	Build(generator);
}

void EntityEncoderImpl::reset() {
	Build({});
}

void EntityEncoderImpl::Build(const std::optional<at::Generator>& generator) {
	_embeddings.clear();
	_steps.clear();
	_pools.clear();
	_bigPadToken.reset();
	_entityCount = _carCount = 0;
	const int width = _plan.width;
	auto linear = [&](const std::string& name, int64_t in, int64_t out) { return register_module(name, MakeLinear(in, out, generator)); };
	auto norm = [&](const std::string& name, int size, bool affine) {
		return register_module(name, LayerNorm(LayerNormOptions({size}).elementwise_affine(affine)));
	};

	std::vector<TokenGroup> groups = _plan.input.groups;

	if (groups.empty()) {
		const int slots = Layout::CarSlots(_obsWidth);
		constexpr int ROW_PADS = RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT;
		const bool hoops = _gameMode == RocketSim::GameMode::HOOPS;
		const int modePadCount = hoops ? RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT_HOOPS : ROW_PADS;
		const int separatedRowPads = _plan.input.SeparatesPads() ? ROW_PADS : 0;
		groups = {
			{GroupKind::Self, 1, Layout::SELF - separatedRowPads},
			{GroupKind::Ball, 1, Layout::BALL},
			{GroupKind::Cars, slots, Layout::CAR},
		};

		if (_plan.input.bigPadTokens) {
			_bigPadToken.emplace(*this, _gameMode);
			groups.push_back(BigPadToken::Group(_gameMode));
		} else if (_plan.input.boostPadTokens) {
			const RocketSim::Vec* locations = hoops ? RLGC::CommonValues::BOOST_LOCATIONS_HOOPS : RLGC::CommonValues::BOOST_LOCATIONS;
			std::vector<float> positions;
			positions.reserve(modePadCount * 3);

			for (int i = 0; i < modePadCount; ++i)
				positions.insert(positions.end(), {locations[i].x / 5000.f, locations[i].y / 5000.f, locations[i].z / 5000.f});

			_padPositions = register_buffer("pad_positions", torch::tensor(positions).reshape({1, modePadCount, 3}));
			groups.push_back({GroupKind::Pads, modePadCount, 4});
		}
	}

	int64_t featureCount = 0;

	for (const TokenGroup& group : groups) {
		Embedding embedding{group};
		const std::string prefix = "embed_" + std::to_string(_embeddings.size());
		const int hidden = _plan.input.embeddingHidden;
		embedding.first = linear(prefix, group.features, hidden ? hidden : width);
		if (hidden)
			embedding.second = linear(prefix + "_out", hidden, width);
		_embeddings.push_back(std::move(embedding));
		if (group.kind != GroupKind::Pads)
			_entityCount += group.count;
		if (group.kind == GroupKind::Cars)
			_carCount += group.count;
		featureCount += int64_t(group.features) * group.count;
	}

	if (!_plan.input.groups.empty())
		TORCH_CHECK(
			featureCount + _carCount == _obsWidth,
			"Packed encoder expects ",
			featureCount + _carCount,
			" observation features, got ",
			_obsWidth
		);

	auto attention = [&](const std::string& name, int heads) {
		Attention read;
		read.heads = heads;
		read.query = linear(name + "_q", width, width);
		read.keyValue = linear(name + "_kv", width, 2LL * width);
		read.output = linear(name + "_out", width, width);
		return read;
	};

	for (const auto& spec : _plan.layers.steps) {
		Step step{spec};
		const std::string name = "layer_" + std::to_string(_steps.size());
		if (spec.kind == Layer::Kind::Normalize || spec.options.norm != Norm::None)
			step.norm = norm(name + "_norm", width, spec.options.affine);

		if (spec.kind == Layer::Kind::FeedForward) {
			step.up = linear(name + "_up", width, spec.activation == ModelActivationType::SWIGLU ? 2LL * spec.hidden : spec.hidden);
			step.down = linear(name + "_down", spec.hidden, width);
		} else if (spec.kind != Layer::Kind::Normalize) {
			step.attention = attention(name, spec.heads);
			if (spec.keyNorm == KeyNorm::PerHead)
				step.attention.keyNorm = norm(name + "_key_norm", width / spec.heads, true);
			if (spec.gate == Gate::DoubleSigmoid)
				step.attention.gate = linear(name + "_gate", width, width);
		}

		step.firstReducible = ReducibleWeights().size();
		_steps.push_back(std::move(step));
	}

	for (const auto& spec : _plan.readout) {
		Pool pool{spec};

		if (spec.kind == Readout::Kind::Attention) {
			const std::string name = "pool_" + std::to_string(_pools.size());
			pool.attention = attention(name, spec.heads);
			pool.seed = register_parameter(name + "_seed", torch::zeros({1, 1, width}));
		}

		_pools.push_back(std::move(pool));
	}
}

Tensor EntityEncoderImpl::Attention::Read(
	const Tensor& input,
	const Tensor& memory,
	const Tensor& present,
	bool higherDerivatives,
	Tensor* outputBias
) {
	const auto batch = input.size(0), width = input.size(2), headWidth = width / heads;
	const bool singleQuery = input.size(1) == 1;
	const bool deferBias = singleQuery && !keyNorm && DefersProjectionBias(input, query) && DefersProjectionBias(memory, keyValue);
	Tensor projectedQuery = deferBias ? ProjectWithoutBias(query, input) : ProjectLinear(query, input);
	Tensor projectedKeyValue = deferBias ? ProjectWithoutBias(keyValue, memory) : ProjectLinear(keyValue, memory);
	Tensor read;

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)

	if (singleQuery) {
		Tensor packed = projectedKeyValue;

		if (keyNorm) {
			auto pair = projectedKeyValue.view({batch, memory.size(1), 2, heads, headWidth});

			// Autocast runs layer norm in FP32; matching the values' type keeps the read on the fused kernel.
			auto keys = ApplyNorm(keyNorm, pair.select(2, 0), higherDerivatives).to(pair.scalar_type());
			packed = torch::stack({keys, pair.select(2, 1)}, 2).view_as(projectedKeyValue);
		}

		if (deferBias) {
			read = TrySingleQueryAttention(projectedQuery, packed, present, heads, query->bias, keyValue->bias);

			// General attention consumes fully biased projections if the fused read cannot run on this device or layout.
			if (!read.defined()) {
				projectedQuery.add_(query->bias);
				projectedKeyValue.add_(keyValue->bias);
			}
		} else {
			read = TrySingleQueryAttention(projectedQuery, packed, present, heads);
		}
	}
#endif

	if (!read.defined()) {
		auto queries = projectedQuery.reshape({batch, input.size(1), heads, headWidth}).transpose(1, 2);
		auto pair = projectedKeyValue.reshape({batch, memory.size(1), 2, heads, headWidth}).permute({2, 0, 3, 1, 4});
		Tensor keys = pair[0], values = pair[1];

		if (keyNorm)
			keys = ApplyNorm(keyNorm, keys, higherDerivatives);

		Tensor mask = present.unsqueeze(1).unsqueeze(1);

		if (higherDerivatives) {
			// Fisher differentiates the score a second time, which scaled_dot_product_attention's kernels don't support.
			auto scores = torch::matmul(queries, keys.transpose(-2, -1)) / std::sqrt(static_cast<double>(headWidth));
			read = torch::matmul(scores.masked_fill(mask.logical_not(), -std::numeric_limits<float>::infinity()).softmax(-1), values);
		} else {
			read = at::scaled_dot_product_attention(queries, keys, values, mask);
		}

		read = read.transpose(1, 2).reshape_as(input);
	}

	if (gate)
		read = read * (2 * ProjectLinear(gate, input).sigmoid());

	if (outputBias && DefersProjectionBias(read, output)) {
		*outputBias = output->bias;
		return ProjectWithoutBias(output, read);
	}

	return ProjectLinear(output, read);
}

Tensor EntityEncoderImpl::Select(const Tensor& tokens, Tokens group) const {
	switch (group) {
	case Tokens::Self:
		return tokens.narrow(1, 0, 1);
	case Tokens::Field:
		return tokens.slice(1, 1, _entityCount);
	case Tokens::InputEntities:
		// A slice of every token would still copy the whole gradient into a zeroed tensor.
		return tokens.size(1) == _entityCount ? tokens : tokens.slice(1, 0, _entityCount);
	case Tokens::InputEntitiesAndPads:
	case Tokens::All:
		return tokens;
	}

	TORCH_CHECK(false, "Invalid token group");
}

Tensor EntityEncoderImpl::Replace(const Tensor& tokens, Tokens group, Tensor update) const {
	if (group == Tokens::All)
		return update;
	if (group == Tokens::Self)
		return torch::cat({update, tokens.slice(1, 1)}, 1);
	return torch::cat({tokens.narrow(1, 0, 1), update, tokens.slice(1, _entityCount)}, 1);
}

bool EntityEncoderImpl::RunsFused(const Step& step, const Tensor& tokens) const {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	const Layer& spec = step.spec;
	if (!HasFusedKernels(spec) || !FusedLayers::Available(tokens, _embeddings.front().first->weight))
		return false;
	if (spec.kind != Layer::Kind::CrossAttention)
		return true;
	return FusedLayers::ReadAvailable(tokens, spec.heads) &&
		(!FixedMemory(spec.memory) || FusedLayers::ShareTokensAvailable(_embeddings.size()));
#else
	return false;
#endif
}

bool EntityEncoderImpl::HasFusedKernels(const Layer& spec) {
	if (spec.kind == Layer::Kind::Normalize)
		return true;
	if (spec.options.norm != Norm::Pre || !spec.options.residual)
		return false;
	if (spec.kind == Layer::Kind::FeedForward)
		return spec.activation == ModelActivationType::SWIGLU;
	return spec.kind == Layer::Kind::CrossAttention && spec.target == Tokens::Self && spec.keyNorm == KeyNorm::None &&
		spec.gate == Gate::None;
}

std::vector<ReducibleWeight> EntityEncoderImpl::ReducibleWeights() const {
	std::vector<ReducibleWeight> result;

	for (const Step& step : _steps) {
		if (!HasFusedKernels(step.spec))
			continue;

		const auto& attention = step.attention;
		if (step.spec.kind == Layer::Kind::FeedForward)
			result.insert(result.end(), {{step.up->weight}, {step.down->weight}});
		else if (step.spec.kind == Layer::Kind::CrossAttention)
			result.insert(
				result.end(),
				{{attention.query->weight}, {attention.keyValue->weight}, {attention.keyValue->weight, true}, {attention.output->weight}}
			);
	}

	return result;
}

bool EntityEncoderImpl::RefinesOnlySelf() const {
	return _pools.size() == 1 && _pools.front().spec.kind == Readout::Kind::Self &&
		std::all_of(_steps.begin(), _steps.end(), [](const Step& step) {
			   const auto& spec = step.spec;
			   return spec.target == Tokens::Self &&
				   (spec.kind != Layer::Kind::CrossAttention || spec.memory == Tokens::Field || FixedMemory(spec.memory));
		   });
}

std::vector<Tensor> EntityEncoderImpl::GroupFeatures(const Tensor& rows) const {
	const auto batch = rows.size(0);
	std::vector<Tensor> result;
	int offset = 0;

	for (const Embedding& embedding : _embeddings) {
		const auto& group = embedding.group;

		if (_plan.input.boostPadTokens && group.kind == GroupKind::Pads) {
			auto timers = rows.narrow(1, Layout::SELF - RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT, group.count).unsqueeze(-1);
			result.push_back(torch::cat({timers, _padPositions.to(rows.scalar_type()).expand({batch, group.count, 3})}, -1));
			continue;
		}

		if (_bigPadToken && group.kind == GroupKind::Pads) {
			result.push_back(_bigPadToken->Features(rows));
			continue;
		}

		result.push_back(rows.narrow(1, offset, group.count * group.features).reshape({batch, group.count, group.features}));
		offset += group.count * group.features;
		if (_plan.input.SeparatesPads() && group.kind == GroupKind::Self)
			offset = Layout::SELF;
	}

	return result;
}

std::optional<FusedLayers::EmbeddedTokens> EntityEncoderImpl::EmbedFused(const Tensor& rows) const {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)

	// The table of computed features carries no gradient back to the observations.
	const bool computesFeatures = _bigPadToken.has_value();
	if (!RefinesOnlySelf() || (computesFeatures && rows.requires_grad()))
		return {};

	Tensor observations = rows;

	if (computesFeatures) {
		int64_t columns = _carCount;
		for (const Embedding& embedding : _embeddings)
			columns += embedding.group.count * embedding.group.features;

		// Only the layout matters until every check below has passed.
		observations = torch::empty({rows.size(0), columns}, rows.options().dtype(at::kFloat));
	}

	std::vector<FusedLayers::EmbeddedGroup> groups;
	int offset = 0, carOffset = 0;

	for (const Embedding& embedding : _embeddings) {
		if (embedding.second)
			return {};

		const auto& group = embedding.group;
		const bool fixedPads = !computesFeatures && _plan.input.boostPadTokens && group.kind == GroupKind::Pads;
		FusedLayers::EmbeddedGroup fused{Fused(embedding.first), group.count, offset};

		if (fixedPads) {
			fused.firstColumn = Layout::SELF - RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT;
			fused.constants = _padPositions[0].to(rows.scalar_type());
		} else {
			offset += group.count * group.features;
			if (!computesFeatures && _plan.input.boostPadTokens && group.kind == GroupKind::Self)
				offset = Layout::SELF;
		}

		if (group.kind == GroupKind::Cars) {
			fused.presenceColumn = static_cast<int>(observations.size(1)) - _carCount + carOffset;
			carOffset += group.count;
		}

		groups.push_back(std::move(fused));
	}

	if (!FusedLayers::EmbedTokensAvailable(observations, groups))
		return {};

	// Only the layout of this tensor matters, so it is never filled.
	const Tensor self = torch::empty({rows.size(0), 1, _plan.width}, rows.options().dtype(at::autocast::get_autocast_dtype(at::kCUDA)));
	bool reads = false;

	for (const Step& step : _steps) {
		if (!RunsFused(step, self))
			return {};
		if (step.spec.kind != Layer::Kind::CrossAttention)
			continue;

		// The pads come last, so a read that leaves them out reads the first tokens of the same memory.
		if (step.spec.memory != Tokens::InputEntitiesAndPads && step.spec.memory != Tokens::InputEntities)
			return {};
		reads = true;
	}

	if (!reads)
		return {};

	if (computesFeatures) {
		// The kernel embeds features it finds in an FP32 table, so the computed pad token goes into one first, laid out group by group.
		const torch::NoGradGuard noGrad;
		std::vector<Tensor> columns;
		for (const Tensor& features : GroupFeatures(rows))
			columns.push_back(features.flatten(1));
		columns.push_back(rows.narrow(1, _obsWidth - _carCount, _carCount));
		observations = torch::cat(columns, 1).to(at::kFloat);
	}

	return FusedLayers::EmbedTokens(observations, groups);
#else
	return {};
#endif
}

EntityEncoderImpl::FixedMemories EntityEncoderImpl::ShareFixedMemory(
	const std::vector<Tensor>& embeddings,
	const std::vector<bool>& fused
) const {
	FixedMemories result;
	result.steps.resize(_steps.size());
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)

	for (const Tokens source : {Tokens::InputEntities, Tokens::InputEntitiesAndPads}) {
		FusedLayers::SharedTokens shared;

		for (size_t i = 0; i < _steps.size(); ++i) {
			if (!fused[i] || _steps[i].spec.kind != Layer::Kind::CrossAttention || _steps[i].spec.memory != source)
				continue;

			if (!shared.first.defined()) {
				std::vector<Tensor> groups;
				int64_t tokens = 0;

				// Only pads come after the entities.
				for (const Tensor& embedding : embeddings) {
					if (source == Tokens::InputEntities && tokens == _entityCount)
						break;
					groups.push_back(embedding);
					tokens += embedding.size(1);
				}

				shared = FusedLayers::ShareTokens(groups);
				if (groups.size() == embeddings.size())
					result.self = shared.first;
			}

			result.steps[i] = shared.memory;
		}
	}
#endif

	return result;
}

Tensor EntityEncoderImpl::RunFused(
	const Step& step,
	const Tensor& target,
	const Tensor& tokens,
	const Tensor& present,
	FusedLayers::SharedMemory memory,
	at::TensorList reduced
) const {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	const Layer& spec = step.spec;
	if (spec.kind == Layer::Kind::Normalize)
		return FusedLayers::Normalize(target, Fused(step.norm));

	// Biases stay in FP32, which is how the kernels add them.
	const at::TensorList weights = reduced.empty() ? reduced : reduced.slice(step.firstReducible);

	if (spec.kind == Layer::Kind::FeedForward) {
		FusedLayers::Linear up = Fused(step.up), down = Fused(step.down);

		if (!weights.empty()) {
			up.weight = weights[0];
			down.weight = weights[1];
		}

		return FusedLayers::SwiGLULayer(target, Fused(step.norm), up, down);
	}

	FusedLayers::Linear query = Fused(step.attention.query), keyValue = Fused(step.attention.keyValue),
						output = Fused(step.attention.output);

	if (!weights.empty()) {
		query.weight = weights[0];
		keyValue.weight = weights[1];
		keyValue.transposed = weights[2];
		output.weight = weights[3];
	}

	// Memory that earlier steps can change is read as it is now.
	if (!memory.tokens.defined())
		memory = FusedLayers::ShareMemory(Select(tokens, spec.memory));

	return FusedLayers::ReadLayer(target, memory, Select(present, spec.memory), spec.heads, Fused(step.norm), query, keyValue, output);
#else
	TORCH_CHECK(false, "Fused encoder layers need CUDA model kernels");
#endif
}

Tensor EntityEncoderImpl::PoolTokens(Pool& pool, const Tensor& tokens, const Tensor& present, bool higherDerivatives) {
	if (pool.spec.kind == Readout::Kind::Self)
		return tokens.select(1, 0);

	Tensor values = Select(tokens, pool.spec.tokens), valid = Select(present, pool.spec.tokens);
	Tensor absent = valid.logical_not().unsqueeze(-1);
	constexpr float infinity = std::numeric_limits<float>::infinity();

	switch (pool.spec.kind) {
	case Readout::Kind::Mean:
		return values.masked_fill(absent, 0).sum(1) / valid.sum(1, true);
	case Readout::Kind::Sum:
		return values.masked_fill(absent, 0).sum(1);
	case Readout::Kind::Min:
		return values.masked_fill(absent, infinity).amin(1);
	case Readout::Kind::Max:
		return values.masked_fill(absent, -infinity).amax(1);
	case Readout::Kind::Attention:
		return pool.attention.Read(pool.seed.expand({tokens.size(0), 1, _plan.width}), values, valid, higherDerivatives).squeeze(1);
	default:
		TORCH_CHECK(false, "Invalid encoder readout");
	}
}

Tensor EntityEncoderImpl::forward(Tensor rows) {
	return ForwardWithActivations(std::move(rows), nullptr);
}

Tensor EntityEncoderImpl::ForwardWithActivations(Tensor rows, std::vector<Tensor>* hidden) {
	return Run(std::move(rows), hidden, {});
}

Tensor EntityEncoderImpl::ForwardReduced(Tensor rows, at::TensorList weights) {
	return Run(std::move(rows), nullptr, weights);
}

Tensor EntityEncoderImpl::Run(Tensor rows, std::vector<Tensor>* hidden, at::TensorList reduced) {
	TORCH_CHECK(rows.dim() == 2 && rows.size(1) == _obsWidth, "Expected packed entity observations of width ", _obsWidth);

	// Activation taps need each layer's inner tensors and second derivatives, which the fused layers don't keep.
	if (!hidden) {
		if (const auto embedded = EmbedFused(rows)) {
			Tensor self = embedded->tokens.first;
			for (const Step& step : _steps)
				self = RunFused(step, self, {}, embedded->present, embedded->tokens.memory, reduced);
			return self.squeeze(1);
		}
	}

	Tensor carMask = rows.slice(1, _obsWidth - _carCount).gt(0.5);
	std::vector<Tensor> embeddings;
	const std::vector<Tensor> groupFeatures = GroupFeatures(rows);
	int carOffset = 0;

	for (size_t i = 0; i < _embeddings.size(); ++i) {
		const Embedding& embedding = _embeddings[i];
		const auto& group = embedding.group;
		Tensor features = groupFeatures[i], absent;

		if (group.kind == GroupKind::Cars) {
			absent = carMask.narrow(1, carOffset, group.count).logical_not().unsqueeze(-1);
			carOffset += group.count;

			// Mask before the projection so invalid padding cannot enter its weight gradients.
			features = features.masked_fill(absent, 0);
		}

		Tensor token = ProjectLinear(embedding.first, features);
		if (embedding.second)
			token = ProjectLinear(embedding.second, torch::relu(token));
		if (absent.defined())
			token = token.masked_fill(absent, 0);
		embeddings.push_back(token);
	}

	// The validated layout puts two always-present tokens before the cars and any pads after them.
	const int64_t tokenCount = std::accumulate(embeddings.begin(), embeddings.end(), int64_t(0), [](int64_t count, const Tensor& group) {
		return count + group.size(1);
	});
	Tensor present = torch::constant_pad_nd(carMask, {2, tokenCount - _entityCount}, true);

	std::vector<bool> fused(_steps.size(), false);

	for (size_t i = 0; i < _steps.size() && !hidden; ++i) {
		fused[i] = RunsFused(_steps[i], embeddings.front());

		// Autocast runs this step's layer norm in FP32, so from here on the tokens don't have the embeddings' type, which the kernels need.
		if (_steps[i].spec.options.norm == Norm::Post)
			break;
	}

	const FixedMemories memories = ShareFixedMemory(embeddings, fused);

	// A self-only readout can leave the field in place while the car is refined.
	// Reading live All or Self memory would need the updated car in the token table.
	const bool separateSelf = RefinesOnlySelf();

	// Fused reads of the input embeddings don't need them in one table.
	bool needsTable = !separateSelf || !memories.self.defined();
	for (size_t i = 0; i < _steps.size(); ++i)
		needsTable |= _steps[i].spec.kind == Layer::Kind::CrossAttention && !memories.steps[i].tokens.defined();

	Tensor tokens, inputMemory, selfToken = separateSelf ? memories.self : Tensor();
	if (needsTable)
		tokens = torch::cat(embeddings, 1);

	for (size_t i = 0; i < _steps.size() && !inputMemory.defined(); ++i)
		if (!fused[i] && _steps[i].spec.kind == Layer::Kind::CrossAttention && FixedMemory(_steps[i].spec.memory))
			inputMemory = hidden ? NormalizeTwiceDifferentiable(tokens) : torch::layer_norm(tokens, {_plan.width});

	// A slice of the table keeps embeddings that no layer reads connected to autograd.
	if (separateSelf && !selfToken.defined())
		selfToken = Select(tokens, Tokens::Self);

	for (size_t index = 0; index < _steps.size(); ++index) {
		Step& step = _steps[index];
		const auto& spec = step.spec;
		Tensor target = separateSelf ? selfToken : Select(tokens, spec.target);
		Tensor next, nextBias;

		if (fused[index]) {
			next = RunFused(step, target, tokens, present, memories.steps[index], reduced);
		} else if (spec.kind == Layer::Kind::Normalize) {
			next = ApplyNorm(step.norm, target, hidden != nullptr);
		} else {
			Tensor input = spec.options.norm == Norm::Pre ? ApplyNorm(step.norm, target, hidden != nullptr) : target;

			if (spec.kind == Layer::Kind::FeedForward) {
				Tensor channels;

				// Inference adds the up projection's bias inside the gate and the down projection's with the residual.
				if (!hidden && spec.activation == ModelActivationType::SWIGLU && DefersProjectionBias(input, step.up))
					channels = ApplySwiGLU(ProjectWithoutBias(step.up, input), step.up->bias);
				else
					channels = ApplyModelActivation(ProjectLinear(step.up, input), spec.activation);

				if (hidden)
					hidden->push_back(channels);

				if (spec.options.residual && !hidden && DefersProjectionBias(channels, step.down)) {
					next = ProjectWithoutBias(step.down, channels);
					nextBias = step.down->bias;
				} else {
					next = ProjectLinear(step.down, channels);
				}
			} else {
				const bool self = spec.kind == Layer::Kind::SelfAttention;
				const Tokens source = self ? spec.target : spec.memory;
				Tensor memory = self ? input : Select(FixedMemory(source) ? inputMemory : tokens, source);
				Tensor* outputBias = spec.options.residual && !hidden ? &nextBias : nullptr;
				next = step.attention.Read(input, memory, Select(present, source), hidden != nullptr, outputBias);
			}

			if (spec.options.residual)
				next = nextBias.defined() ? AddBiasAndResidual(target, next, nextBias) : target + next;

			if (spec.options.norm == Norm::Post)
				next = ApplyNorm(step.norm, next, hidden != nullptr);
		}

		if (separateSelf) {
			selfToken = next;
		} else {
			if (spec.target != Tokens::Self)
				next = next.masked_fill(Select(present, spec.target).logical_not().unsqueeze(-1), 0);
			tokens = Replace(tokens, spec.target, next);
		}
	}

	if (separateSelf)
		return selfToken.squeeze(1);

	std::vector<Tensor> features;
	for (auto& pool : _pools)
		features.push_back(PoolTokens(pool, tokens, present, hidden != nullptr));
	return features.size() == 1 ? features.front() : torch::cat(features, -1);
}

std::string EntityEncoderImpl::LayoutIdentity() const {
	std::string identity = std::to_string(_obsWidth) + "/" + _plan.Identity();
	if (_gameMode == RocketSim::GameMode::HOOPS && _plan.input.groups.empty() && _plan.input.SeparatesPads())
		identity += "/mode=" + std::to_string(static_cast<int>(_gameMode));
	return identity;
}

void EntityEncoderImpl::save(torch::serialize::OutputArchive& archive) const {
	Module::save(archive);
	archive.write("encoder_plan", c10::IValue(LayoutIdentity()));
}

void EntityEncoderImpl::load(torch::serialize::InputArchive& archive) {
	c10::IValue layout;
	archive.read("encoder_plan", layout);
	TORCH_CHECK(layout.isString() && layout.toStringRef() == LayoutIdentity(), "Entity encoder checkpoint architecture mismatch");
	Module::load(archive);
}
