#include "RocketForgeInference/Networks/Model.h"
#include <RocketForgeInference/Networks/Encoders/EntityEncoder.h>
#include <RocketForgeInference/Networks/Encoders/EncoderRegistry.h>
#include <RocketForgeInference/Networks/Layers/FusedEncoderLayers.h>
#include <RocketForgeInference/Networks/Layers/LinearInitialization.h>
#include <RocketForgeInference/Networks/Layers/ModelActivation.h>
#include <RocketForgeInference/Networks/Layers/TwiceDifferentiableNorm.h>
#include <torch/nn/modules/container/functional.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RocketForgeInference/Inference/ModelManager.h>

#include <torch/csrc/api/include/torch/serialize.h>
#include <torch/csrc/api/include/torch/nn/utils/convert_parameters.h>
#include <torch/nn/modules/normalization.h>
#include <ATen/autocast_mode.h>
#include <ATen/ops/_foreach_copy.h>
#include <c10/core/impl/LocalDispatchKeySet.h>

#include <algorithm>
#include <iterator>
#include <mutex>

using namespace RocketForge;

namespace {
	// Autocast runs layer norm in FP32, so the activation after it, and the copy back to half for the next projection, run in FP32 too.
	// Normalizing reduced-precision activations in their own type keeps the layer in that type;
	// the kernel still accumulates the statistics in FP32.
	torch::Tensor RunLayer(torch::nn::AnyModule& module, torch::Tensor input) {
		const bool reduced = input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16;
		auto* norm = reduced ? module.ptr()->as<torch::nn::LayerNormImpl>() : nullptr;
		if (!norm)
			return module.forward(std::move(input));

		c10::impl::ExcludeDispatchKeyGuard noAutocast(c10::autocast_dispatch_keyset);
		const auto type = input.scalar_type();
		const torch::Tensor weight = norm->weight.defined() ? norm->weight.to(type) : torch::Tensor();
		const torch::Tensor bias = norm->bias.defined() ? norm->bias.to(type) : torch::Tensor();
		return torch::layer_norm(input, norm->options.normalized_shape(), weight, bias, norm->options.eps());
	}

	torch::Tensor CopyAt(const std::vector<torch::Tensor>& copies, int index) {
		return index < 0 ? torch::Tensor() : copies[index];
	}

	/** Converts each source, or its transpose, into its contiguous copy. */
	void CopyWeights(at::TensorList sources, const std::vector<bool>& transposed, at::TensorList copies) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
		if (RocketForge::FusedLayers::ConvertWeights(sources, transposed, copies))
			return;
#endif
		std::vector<torch::Tensor> views;
		for (size_t i = 0; i < sources.size(); ++i)
			views.push_back(transposed[i] ? sources[i].t() : sources[i]);
		at::_foreach_copy_(copies, views);
	}

	// Inference threads can share a model, so the cache is swapped under one lock.
	std::mutex g_reducedWeightsMutex;

	constexpr const char* CUSTOM_ENCODER_KEY = "custom_encoder";
	constexpr const char* CUSTOM_ENCODER_IDENTITY_KEY = "custom_encoder_identity";

	// What a checkpoint of a network with this custom encoder records,
	// so one saved by other settings or a different encoder is refused.
	std::string CustomEncoderCheckpointIdentity(const ModelConfig& config) {
		return std::to_string(config.numInputs) + "/" + config.customEncoder->Identity();
	}
}

void RocketForge::AddActivationFunc(torch::nn::Sequential& seq, ModelActivationType type) {
	switch (type) {
	case ModelActivationType::RELU:
		seq->push_back(torch::nn::ReLU());
		return;

	case ModelActivationType::LEAKY_RELU:
		seq->push_back(torch::nn::LeakyReLU());
		return;

	case ModelActivationType::SIGMOID:
		seq->push_back(torch::nn::Sigmoid());
		return;

	case ModelActivationType::TANH:
		seq->push_back(torch::nn::Tanh());
		return;

	case ModelActivationType::SWIGLU:
		seq->push_back(torch::nn::Functional([](const torch::Tensor& projected) { return ApplySwiGLU(projected); }));
		return;
	}

	RG_ERR_CLOSE("Unknown model activation: " << static_cast<int>(type));
}

RocketForge::Model::Model(std::string modelName, ModelConfig config, torch::Device device) : Model(modelName, config, device, {}) {
}

RocketForge::Model::Model(std::string modelName, ModelConfig config, torch::Device device, const std::optional<at::Generator>& generator) :
		modelName(std::move(modelName)),
		device(device),
		seq({}),
		config(config) {
	if (!config.IsValid())
		RG_ERR_CLOSE("Failed to create model \"" << this->modelName << "\" with invalid config");

	int lastSize = config.numInputs;

	TORCH_CHECK(!(config.encoder && config.customEncoder), "A network has an encoder plan or a custom encoder, not both");

	if (config.HasEncoder()) {
		TORCH_CHECK(config.readsObservation, "An encoder must read observations");

		if (config.encoder)
			seq->push_back("entity_encoder", EntityEncoder(config.numInputs, *config.encoder, generator, config.gameMode));
		else
			seq->push_back(
				CUSTOM_ENCODER_KEY,
				EncoderRegistry::Build(config.customEncoder->name, {config.numInputs, config.customEncoder->settings, generator})
			);

		_encoder = dynamic_cast<Encoder*>(seq->ptr(0).get());
		lastSize = config.EncoderOutputWidth();
	}

	const bool gated = config.Activation() == ModelActivationType::SWIGLU;
	for (int i = 0; i < config.layerSizes.size(); i++) {
		const ParameterRole role = i == 0 && config.readsObservation && !config.HasEncoder() ? ParameterRole::Input : ParameterRole::Hidden;
		_denseLayers.push_back({seq->size(), lastSize, role});
		const int64_t width = config.layerSizes[i];
		const int64_t projectedWidth = gated ? 2 * width : width;
		auto projection = MakeLinear(lastSize, projectedWidth, generator);

		// A gated layer can have the same stored dimensions as a wider plain layer in a legacy checkpoint.
		if (gated)
			seq->push_back("swiglu_" + std::to_string(i), projection);
		else
			seq->push_back(projection);

		if (config.addLayerNorm) {
			auto norm = torch::nn::LayerNorm(torch::nn::LayerNormOptions({projectedWidth}).elementwise_affine(config.denseNormAffine));
			if (config.denseNormAffine)
				seq->push_back(norm);
			else
				seq->push_back("fixed_norm_" + std::to_string(i), norm);
		}

		AddActivationFunc(seq, config.Activation());

		lastSize = config.layerSizes[i];
	}
	
	if (config.addOutputLayer) {
		_denseLayers.push_back({seq->size(), lastSize, ParameterRole::Head});
		seq->push_back(MakeLinear(lastSize, config.numOutputs, generator));
	}

	register_module("seq", seq);
	seq->to(device);
}

RocketForge::Model::~Model() {
	// Evict any CUDA graphs captured from this model so a later allocation at the same
	// address can never replay a graph that references this model's freed weights.
	ModelManager::ReleaseCudaGraphs(this);
}

void RocketForge::Model::SetInputAffine(const torch::Tensor& affine) {
	if (affine.defined()) {
		const int width = config.StandardizedWidth();
		TORCH_CHECK(
			width > 0 && config.numInputs >= width && affine.dim() == 2 && affine.size(0) == 2 && affine.size(1) == width,
			"Invalid observation normalization dimensions"
		);
		const auto values = affine.detach().to(device, torch::kFloat32);

		if (_inputAffine.defined()) {
			// Captured inference graphs retain this tensor's storage when the statistics change.
			_inputAffine.copy_(values);
			return;
		}
		ModelManager::ReleaseCudaGraphs(this);
		_inputAffine = values.clone();
	} else if (_inputAffine.defined()) {
		ModelManager::ReleaseCudaGraphs(this);
		_inputAffine = torch::Tensor{};
	}
}

torch::Tensor RocketForge::Model::ApplyInputAffine(torch::Tensor rows, const torch::Tensor& affine) {
	if (!affine.defined())
		return rows;
	const auto width = affine.size(1);
	auto normalized = torch::addcmul(affine[0], rows.narrow(-1, 0, width), affine[1]);
	if (width == rows.size(-1))
		return normalized;

	return torch::cat({normalized, rows.slice(-1, width)}, -1);
}

torch::Tensor RocketForge::Model::Forward(torch::Tensor input) {
	input = ApplyInputAffine(std::move(input), _inputAffine);
	return ForwardRange(std::move(input), 0, seq->size());
}

const RocketForge::Model::DenseLayer& RocketForge::Model::FirstHeadLayer(int headDepth) const {
	TORCH_CHECK(
		headDepth >= 1 && static_cast<size_t>(headDepth) <= _denseLayers.size(),
		"Invalid head depth ",
		headDepth,
		" for model ",
		modelName,
		" with ",
		_denseLayers.size(),
		" dense layers"
	);

	return _denseLayers[_denseLayers.size() - headDepth];
}

// Autocast casts each weight on every forward, which in a captured inference graph is one node per tensor.
// One batched copy per forward costs one node and still reads the current weights,
// even when an optimizer step replayed from a graph changed them without bumping their version counters.
std::shared_ptr<const RocketForge::Model::ReducedWeights> RocketForge::Model::RefreshReducedWeights(
	const torch::Tensor& input,
	size_t begin,
	size_t end
) {
	if (torch::GradMode::is_enabled() || !input.is_cuda() || !at::autocast::is_autocast_enabled(at::kCUDA))
		return nullptr;

	const at::ScalarType type = at::autocast::get_autocast_dtype(at::kCUDA);
	if (type != at::kHalf && type != at::kBFloat16)
		return nullptr;

	std::shared_ptr<const ReducedWeights> reduced;
	{
		// A thread still running with the previous cache keeps it alive through its own pointer.
		std::lock_guard lock(g_reducedWeightsMutex);
		std::shared_ptr<const ReducedWeights>& cached = type == at::kHalf ? _halfWeights : _bfloatWeights;
		const bool stale = !cached || cached->device != input.device() || cached->moduleIndices.size() != seq->size();

		if (stale) {
			auto weights = std::make_shared<ReducedWeights>(ReducedWeights{type, input.device()});
			auto add = [&](const torch::Tensor& tensor, bool transposed = false) {
				if (!tensor.defined())
					return -1;
				weights->sources.push_back(tensor);
				weights->transposed.push_back(transposed);
				weights->copies.push_back(torch::empty(transposed ? tensor.t().sizes() : tensor.sizes(), tensor.options().dtype(type)));
				return static_cast<int>(weights->sources.size()) - 1;
			};

			for (auto& module : *seq) {
				std::array<int, 2> indices = {-1, -1};
				weights->moduleStarts.push_back(weights->sources.size());
				if (auto* linear = module.ptr()->as<torch::nn::LinearImpl>())
					indices = {add(linear->weight), add(linear->bias)};
				else if (auto* norm = module.ptr()->as<torch::nn::LayerNormImpl>())
					indices = {add(norm->weight), add(norm->bias)};
				else if (_encoder && module.ptr() == seq->ptr(0))
					for (const auto& weight : _encoder->ReducibleWeights())
						add(weight.source, weight.transposed);
				weights->moduleIndices.push_back(indices);
			}

			weights->moduleStarts.push_back(weights->sources.size());
			cached = std::move(weights);
		}

		reduced = cached;
	}

	// Only the layers this forward runs are copied, so a trunk and head split doesn't copy every weight twice.
	const size_t first = reduced->moduleStarts[begin], count = reduced->moduleStarts[end] - first;
	if (count > 0)
		CopyWeights(
			c10::ArrayRef(reduced->sources).slice(first, count),
			std::vector<bool>(reduced->transposed.begin() + first, reduced->transposed.begin() + first + count),
			c10::ArrayRef(reduced->copies).slice(first, count)
		);

	return reduced;
}

bool RocketForge::Model::StartsNormalizedGate(size_t index) const {
	const bool normalizedGate = config.addLayerNorm && config.Activation() == ModelActivationType::SWIGLU;
	return normalizedGate && std::any_of(_denseLayers.begin(), _denseLayers.end(), [&](const DenseLayer& layer) {
			   return layer.begin == index && layer.role != ParameterRole::Head;
		   });
}

torch::Tensor RocketForge::Model::ForwardRange(torch::Tensor input, size_t begin, size_t end, bool allowFused) {
	const std::shared_ptr<const ReducedWeights> reduced = RefreshReducedWeights(input, begin, end);

	for (size_t i = begin; i < end; ++i) {
		torch::nn::AnyModule& module = *(seq->begin() + i);

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)

		// A gated layer is its projection, its norm and its activation.
		constexpr size_t GATED_LAYER_MODULES = 3;

		if (allowFused && i + GATED_LAYER_MODULES <= end && StartsNormalizedGate(i)) {
			const auto& projection = seq->at<torch::nn::LinearImpl>(i);
			const auto& norm = seq->at<torch::nn::LayerNormImpl>(i + 1);

			if (FusedLayers::DenseAvailable(input, projection.weight)) {
				const torch::Tensor weight = reduced ? reduced->copies[reduced->moduleIndices[i][0]] : projection.weight;
				input = FusedLayers::DenseLayer(input, {weight, projection.bias}, {norm.weight, norm.bias, norm.options.eps()});
				i += GATED_LAYER_MODULES - 1;
				continue;
			}
		}
#endif

		if (!allowFused && input.scalar_type() == at::kFloat) {
			if (auto* norm = module.ptr()->as<torch::nn::LayerNormImpl>()) {
				input = NormalizeTwiceDifferentiable(input, norm->weight, norm->bias, norm->options.eps());
				continue;
			}
		}

		// An encoder that names no reducible weights runs its own forward under autocast, like any other module.
		const size_t encoderWeights = reduced && _encoder && i == 0 ? reduced->moduleStarts[1] - reduced->moduleStarts[0] : 0;

		if (encoderWeights > 0) {
			input =
				_encoder->ForwardReduced(std::move(input), c10::ArrayRef(reduced->copies).slice(reduced->moduleStarts[0], encoderWeights));
			continue;
		}

		auto* linear = reduced ? module.ptr()->as<torch::nn::LinearImpl>() : nullptr;
		auto* norm = reduced ? module.ptr()->as<torch::nn::LayerNormImpl>() : nullptr;

		if (!linear && !norm) {
			input = RunLayer(module, std::move(input));
			continue;
		}

		// The same arithmetic autocast would do, on weights that are already converted.
		c10::impl::ExcludeDispatchKeyGuard noAutocast(c10::autocast_dispatch_keyset);
		const auto [weight, bias] = reduced->moduleIndices[i];
		input = input.to(reduced->type);

		if (linear)
			input = torch::linear(input, CopyAt(reduced->copies, weight), CopyAt(reduced->copies, bias));
		else
			input = torch::layer_norm(
				input,
				norm->options.normalized_shape(),
				CopyAt(reduced->copies, weight),
				CopyAt(reduced->copies, bias),
				norm->options.eps()
			);
	}

	return input;
}

torch::Tensor RocketForge::Model::ForwardTrunk(torch::Tensor input, int headDepth) {
	const size_t split = FirstHeadLayer(headDepth).begin;
	return ForwardRange(ApplyInputAffine(std::move(input), _inputAffine), 0, split);
}

torch::Tensor RocketForge::Model::ForwardHead(torch::Tensor trunk, int headDepth) {
	return ForwardRange(std::move(trunk), FirstHeadLayer(headDepth).begin, seq->size());
}

int RocketForge::Model::TrunkWidth(int headDepth) const {
	return FirstHeadLayer(headDepth).inputWidth;
}

std::vector<torch::Tensor> RocketForge::Model::HeadParameters(int headDepth) const {
	std::vector<torch::Tensor> result;

	for (size_t i = FirstHeadLayer(headDepth).begin; i < seq->size(); ++i) {
		const auto parameters = seq->ptr(i)->parameters();
		result.insert(result.end(), parameters.begin(), parameters.end());
	}

	return result;
}

std::vector<ModelParameter> RocketForge::Model::Parameters() const {
	std::vector<ModelParameter> result;

	// The encoder precedes the dense layers and owns its entire observation embedding.
	ParameterRole role = ParameterRole::Input;
	auto layer = _denseLayers.begin();

	for (size_t i = 0; i < seq->size(); ++i) {
		if (layer != _denseLayers.end() && i == layer->begin)
			role = (layer++)->role;
		for (const auto& parameter : seq->ptr(i)->parameters())
			result.push_back({parameter, role});
	}

	return result;
}

torch::Tensor RocketForge::Model::ForwardWithActivations(torch::Tensor input, std::vector<torch::Tensor>& activations) {
	// An opaque policy implements its own forward and has no accessible dense activations.
	if (_denseLayers.empty() && !_encoder)
		return Forward(std::move(input));
	input = ApplyInputAffine(std::move(input), _inputAffine);

	if (_encoder) {
		const auto previousSites = activations.size();
		input = _encoder->ForwardWithActivations(input, activations);

		// A pooled feature is the only hidden activation when the readout directly feeds the action projection.
		if (config.layerSizes.empty() && activations.size() == previousSites)
			activations.push_back(input);
	}

	for (auto layer = _denseLayers.begin(); layer != _denseLayers.end(); ++layer) {
		const auto next = std::next(layer);
		const size_t end = next == _denseLayers.end() ? seq->size() : next->begin;
		constexpr bool ALLOW_FUSED = false;
		input = ForwardRange(std::move(input), layer->begin, end, ALLOW_FUSED);
		if (layer->role != ParameterRole::Head)
			activations.push_back(input);
	}

	return input;
}

namespace {
	// LibTorch accepts changed tensor sizes and ignores extra layers. Check the archive before modifying live weights.
	void CheckCheckpointShapes(torch::serialize::InputArchive& archive, const torch::nn::Module& module, const std::string& name) {
		for (const auto& parameter : module.named_parameters(false)) {
			torch::Tensor saved;
			archive.read(parameter.key(), saved);
			TORCH_CHECK(saved.sizes() == parameter.value().sizes(), "Checkpoint architecture mismatch at ", name, ".", parameter.key(),
				": expected ", parameter.value().sizes(), ", got ", saved.sizes());
		}
		for (const auto& child : module.named_children()) {
			if (!child.value()->is_serializable())
				continue;
			torch::serialize::InputArchive nested;
			archive.read(child.key(), nested);
			CheckCheckpointShapes(nested, *child.value(), name + "." + child.key());
		}
	}
}

void RocketForge::Model::Save(std::filesystem::path folder) {
	std::filesystem::path path = GetSavePath(folder);
	auto streamOut = std::ofstream(path, std::ios::binary);
	torch::serialize::OutputArchive archive;
	seq->save(archive);
	if (config.customEncoder)
		archive.write(CUSTOM_ENCODER_IDENTITY_KEY, c10::IValue(CustomEncoderCheckpointIdentity(config)));
	if (_inputAffine.defined())
		archive.write("entity_input_affine", _inputAffine, true);
	archive.save_to(streamOut);

	// LibTorch ignores the stream's state, so a full disk would otherwise leave a cut-off model behind.
	streamOut.close();
	if (streamOut.fail())
		RG_ERR_CLOSE("Failed to write model \"" << modelName << "\" to " << path);
}

void RocketForge::Model::Load(std::filesystem::path folder, bool allowNotExist) {
	std::filesystem::path path = GetSavePath(folder);

	if (!std::filesystem::exists(path)) {
		if (allowNotExist) {
			RG_LOG("Warning: Model \"" << modelName << "\" does not exist in " << folder << " and will be reset");
			return;
		} else {
			RG_ERR_CLOSE("Model \"" << modelName << "\" does not exist in " << folder);
		}
	}

	auto streamIn = std::ifstream(path, std::ios::binary);
	streamIn >> std::noskipws;

	if (!streamIn.good())
		RG_ERR_CLOSE("Failed to load from " << path << ", file does not exist or can't be accessed");

	try {
		torch::serialize::InputArchive archive;
		archive.load_from(streamIn, device);
		torch::Tensor affine;
		archive.try_read("entity_input_affine", affine, true);
		const auto children = seq->named_children();
		for (const auto& key : archive.keys()) {
			if (key == "entity_encoder" || key == CUSTOM_ENCODER_KEY || key.starts_with("fixed_norm_") || key.starts_with("swiglu_") ||
				(!key.empty() && key.find_first_not_of("0123456789") == std::string::npos))
				TORCH_CHECK(children.contains(key), "Checkpoint architecture mismatch: unexpected layer ", key);
		}

		if (config.customEncoder) {
			c10::IValue identity;
			TORCH_CHECK(
				archive.try_read(CUSTOM_ENCODER_IDENTITY_KEY, identity) && identity.isString() &&
					identity.toStringRef() == CustomEncoderCheckpointIdentity(config),
				"Custom encoder checkpoint architecture mismatch"
			);
		}

		CheckCheckpointShapes(archive, *seq, modelName);
		if (affine.defined()) {
			TORCH_CHECK(
				affine.dim() == 2 && affine.size(0) == 2 && affine.size(1) > 0 && affine.size(1) <= config.numInputs &&
					affine.size(1) == config.StandardizedWidth() && affine.is_floating_point() && affine.isfinite().all().item<bool>() &&
					affine[1].gt(0).all().item<bool>(),
				"Invalid saved observation normalization"
			);
		}
		// Loading can replace parameter storage referenced by a previously captured inference graph.
		ModelManager::ReleaseCudaGraphs(this);
		seq->load(archive);
		SetInputAffine(affine);
	} catch (std::exception& e) {
		RG_ERR_CLOSE(
			"Failed to load model \"" << modelName << ", checkpoint may be corrupt or of different model arch.\n" <<
			"Exception: " << e.what()
		);
	}
}

torch::Tensor RocketForge::Model::CopyParams() const {
	// A copy that kept its autograd history would hold each parameter's gradient node, and with it the stream it was built on,
	// which a later training-graph capture rejects.
	return torch::nn::utils::parameters_to_vector(parameters()).detach().cpu();
}
