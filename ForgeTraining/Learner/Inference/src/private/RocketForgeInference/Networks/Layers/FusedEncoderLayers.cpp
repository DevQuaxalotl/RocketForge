#include <RocketForgeInference/Networks/Layers/FusedEncoderLayers.h>

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
#include <RocketForgeInference/Kernels/BiasResidualKernel.cuh>
#include <RocketForgeInference/Kernels/CudaModelKernelSupport.h>
#include <RocketForgeInference/Kernels/FeedForwardKernel.cuh>
#include <RocketForgeInference/Kernels/GatedProductKernel.cuh>
#include <RocketForgeInference/Kernels/NormGateKernel.cuh>
#include <RocketForgeInference/Kernels/PooledReadKernel.cuh>
#include <RocketForgeInference/Kernels/ReadLayerKernel.cuh>
#include <RocketForgeInference/Kernels/RowNormKernel.cuh>
#include <RocketForgeInference/Kernels/SwiGLUKernel.cuh>
#include <RocketForgeInference/Kernels/TokenInputKernel.cuh>
#include <RocketForgeInference/Kernels/WeightCopyKernel.cuh>
#include <ATen/autocast_mode.h>
#include <ATen/cuda/CUDADataType.h>
#include <torch/autograd.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>
#endif

using namespace RocketForge;
using torch::Tensor;

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

/**
 * A read's backward pass leaves its inputs here instead of returning a memory gradient.
 * The memory's own backward pass, which autograd runs after every read's, computes the sum of their gradients.
 */
class FusedLayers::PendingReads {
public:
	struct Read {
		PooledRead kernel;

		// The tensors that the memory's backward kernel reads.
		// The memory itself isn't one of them, and holding it here would keep its graph alive in a cycle.
		variable_list owners;
	};

	void Add(Read read) { _reads.push_back(std::move(read)); }

	/** Returns the reads that ran since the last call. */
	std::vector<Read> Take() { return std::exchange(_reads, {}); }

private:
	std::vector<Read> _reads;
};

namespace {
	constexpr int MIN_TENSOR_CORE_CAPABILITY = 8;

	using NoAutocast = c10::impl::ExcludeDispatchKeyGuard;

	const c10::DispatchKeySet AUTOCAST_KEYS = c10::autocast_dispatch_keyset;

	at::ScalarType ComputeType(const Tensor& input) {
		return at::autocast::is_autocast_enabled(at::kCUDA) ? at::autocast::get_autocast_dtype(at::kCUDA) : input.scalar_type();
	}

	void* DataOrNull(const Tensor& tensor) {
		return tensor.defined() ? tensor.data_ptr() : nullptr;
	}

	const float* FloatsOrNull(const Tensor& tensor) {
		return tensor.defined() ? tensor.data_ptr<float>() : nullptr;
	}

	cudaDataType CudaType(const Tensor& tensor) {
		return at::cuda::ScalarTypeToCudaDataType(tensor.scalar_type());
	}

	bool IsFullPrecision(const Tensor& tensor) {
		return tensor.scalar_type() == at::kFloat;
	}

	/** Matrix views of [rows, tokens, width] tensors, so a matmul runs on one large batch of rows. */
	Tensor Rows(const Tensor& tokens) {
		return tokens.reshape({-1, tokens.size(-1)});
	}

	Tensor Project(const Tensor& tokens, const Tensor& weight) {
		return at::mm(Rows(tokens), weight.t()).view({tokens.size(0), tokens.size(1), weight.size(0)});
	}

	/** The weight's gradient in the parameter's type, given the gradient of `Project(input, weight)`. */
	Tensor WeightGrad(const Tensor& outputGrad, const Tensor& input, const Tensor& weight) {
		return at::mm(Rows(outputGrad).t(), Rows(input)).to(weight.scalar_type());
	}

	NormRows NormInput(const Tensor& tokens) {
		return {
			tokens.data_ptr(),
			tokens.size(0) * tokens.size(1),
			tokens.size(1),
			tokens.stride(0),
			tokens.stride(1),
			static_cast<int>(tokens.size(2))
		};
	}

	/** The kernels read the affine parameters in FP32; a reduced-precision model's are converted. */
	Tensor AffineParameter(const Tensor& parameter) {
		return parameter.defined() ? parameter.to(at::kFloat) : parameter;
	}

	Tensor RunNorm(const Tensor& tokens, const Tensor& scale, const Tensor& shift, double epsilon) {
		c10::cuda::CUDAGuard guard(tokens.device());
		Tensor result = torch::empty(tokens.sizes(), tokens.options());
		const Tensor scales = AffineParameter(scale), shifts = AffineParameter(shift);
		LaunchRowNorm(
			NormInput(tokens),
			FloatsOrNull(scales),
			FloatsOrNull(shifts),
			float(epsilon),
			result.data_ptr(),
			CudaType(tokens),
			c10::cuda::getCurrentCUDAStream()
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();
		return result;
	}

	struct NormGrads {
		Tensor input, scale, shift;

		// The FP32 sum of the residual's gradient over the rows.
		Tensor residualSum;
	};

	NormGrads RunNormBackward(
		const Tensor& tokens,
		const Tensor& outputGrad,
		const Tensor& residualGrad,
		const Tensor& scale,
		double epsilon
	) {
		c10::cuda::CUDAGuard guard(tokens.device());
		const int64_t rows = tokens.size(0) * tokens.size(1), width = tokens.size(2);
		const Tensor scales = AffineParameter(scale);
		NormGrads grads{torch::empty(tokens.sizes(), tokens.options())};
		Tensor partials;
		if (scale.defined() || residualGrad.defined())
			partials = torch::empty({RowNormGroups(rows), 3, width}, tokens.options().dtype(at::kFloat));

		LaunchRowNormBackward(
			NormInput(tokens),
			outputGrad.data_ptr(),
			DataOrNull(residualGrad),
			FloatsOrNull(scales),
			float(epsilon),
			grads.input.data_ptr(),
			partials.defined() ? partials.data_ptr<float>() : nullptr,
			CudaType(tokens),
			c10::cuda::getCurrentCUDAStream()
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();

		if (partials.defined()) {
			const Tensor sums = partials.sum(0);

			if (scale.defined()) {
				grads.scale = sums[0].to(scale.scalar_type());
				grads.shift = sums[1].to(scale.scalar_type());
			}

			if (residualGrad.defined())
				grads.residualSum = sums[2];
		}

		return grads;
	}

	Tensor RunBiasResidual(const Tensor& residual, const Tensor& projected, const Tensor& bias) {
		c10::cuda::CUDAGuard guard(projected.device());
		Tensor result = torch::empty_like(projected);
		LaunchBiasResidual(
			projected.data_ptr(),
			bias.data_ptr(),
			IsFullPrecision(bias),
			residual.data_ptr(),
			result.data_ptr(),
			projected.size(0) * projected.size(1),
			static_cast<int>(projected.size(2)),
			projected.size(1),
			residual.stride(0),
			residual.stride(1),
			CudaType(projected),
			c10::cuda::getCurrentCUDAStream()
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();
		return result;
	}

	/** Runs the gate, or its backward pass when `outputGrad` is defined, which also fills `biasGrad`. */
	Tensor RunGate(const Tensor& projected, const Tensor& bias, const Tensor& outputGrad = {}, Tensor* biasGrad = nullptr) {
		c10::cuda::CUDAGuard guard(projected.device());
		const int rows = static_cast<int>(projected.size(0) * projected.size(1)), width = static_cast<int>(projected.size(2) / 2);
		Tensor result, partials;

		if (outputGrad.defined()) {
			result = torch::empty_like(projected);
			partials = torch::empty({SwiGLUGroups(rows), 2LL * width}, projected.options().dtype(at::kFloat));
		} else {
			result = torch::empty({projected.size(0), projected.size(1), width}, projected.options());
		}

		LaunchSwiGLU(
			projected.data_ptr(),
			bias.data_ptr(),
			IsFullPrecision(bias),
			DataOrNull(outputGrad),
			result.data_ptr(),
			partials.defined() ? partials.data_ptr<float>() : nullptr,
			rows,
			width,
			CudaType(projected),
			c10::cuda::getCurrentCUDAStream()
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();

		if (biasGrad)
			*biasGrad = partials.sum(0).to(bias.scalar_type());
		return result;
	}

	bool GatedProductAvailable(const Tensor& input, int64_t width) {
		return input.scalar_type() != at::kFloat && input.size(-1) % GATED_PRODUCT_CHANNEL_MULTIPLE == 0 &&
			width % GATED_PRODUCT_CHANNEL_MULTIPLE == 0 &&
			at::cuda::getDeviceProperties(input.device().index())->major >= MIN_TENSOR_CORE_CAPABILITY &&
			CudaModelKernelAvailable<GatedProductKernelStatus>(input.device(), "gated projection");
	}

	GatedProduct DescribeProduct(
		const Tensor& input,
		const Tensor& weight,
		const Tensor& bias,
		const Tensor& projected,
		const Tensor& result
	) {
		GatedProduct product;
		product.input = input.data_ptr();
		product.weight = weight.data_ptr();
		product.bias = bias.data_ptr();
		product.fullPrecisionBias = IsFullPrecision(bias);
		product.projected = DataOrNull(projected);
		product.result = result.data_ptr();
		product.rows = input.size(0) * input.size(1);
		product.width = static_cast<int>(bias.size(0) / 2);
		product.depth = static_cast<int>(input.size(2));
		return product;
	}

	void RunProduct(const GatedProduct& product, const Tensor& input) {
		c10::cuda::CUDAGuard guard(input.device());
		LaunchGatedProduct(product, CudaType(input), c10::cuda::getCurrentCUDAStream());
		C10_CUDA_KERNEL_LAUNCH_CHECK();
	}

	/** Projects `input` and gates the result. Also returns the projection, without its bias, when `projected` isn't null. */
	Tensor ProjectAndGate(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor* projected) {
		const int64_t width = weight.size(0) / 2;

		if (!GatedProductAvailable(input, width)) {
			const Tensor projection = Project(input, weight);
			if (projected)
				*projected = projection;
			return RunGate(projection, bias);
		}

		const Tensor result = torch::empty({input.size(0), input.size(1), width}, input.options());
		if (projected)
			*projected = torch::empty({input.size(0), input.size(1), 2 * width}, input.options());
		RunProduct(DescribeProduct(input, weight, bias, projected ? *projected : Tensor(), result), input);
		return result;
	}

	/** The gradient of the projection, given the gradient of what `downWeight` makes of the gated output. */
	Tensor ProjectAndGateBackward(
		const Tensor& outputGrad,
		const Tensor& downWeight,
		const Tensor& projected,
		const Tensor& bias,
		Tensor& biasGrad
	) {
		const int64_t width = downWeight.size(1);
		if (!GatedProductAvailable(outputGrad, width))
			return RunGate(projected, bias, Project(outputGrad, downWeight.t()), &biasGrad);

		const Tensor result = torch::empty_like(projected), weight = downWeight.t().contiguous();
		GatedProduct product = DescribeProduct(outputGrad, weight, bias, projected, result);
		const Tensor partials = torch::empty({GatedProductGroups(product.rows), 2 * width}, projected.options().dtype(at::kFloat));
		product.biasGradPartials = partials.data_ptr<float>();
		RunProduct(product, outputGrad);
		biasGrad = partials.sum(0).to(bias.scalar_type());
		return result;
	}

	bool IsAligned(const Tensor& tensor) {
		constexpr uintptr_t PACK_BYTES = 16;
		return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % PACK_BYTES == 0;
	}

	bool FeedForwardAvailable(const Tensor& target, int64_t hidden) {
		auto isMultiple = [](int64_t channels) { return channels % FEED_FORWARD_CHANNEL_MULTIPLE == 0; };
		const int64_t width = target.size(2);
		return target.scalar_type() != at::kFloat && width <= FEED_FORWARD_MAX_WIDTH &&
			target.size(0) * target.size(1) >= FEED_FORWARD_MIN_ROWS && isMultiple(width) && isMultiple(hidden) &&
			isMultiple(target.stride(0)) && isMultiple(target.stride(1)) && IsAligned(target) &&
			at::cuda::getDeviceProperties(target.device().index())->major >= MIN_TENSOR_CORE_CAPABILITY &&
			CudaModelKernelAvailable<FeedForwardKernelStatus>(target.device(), "feed-forward layer");
	}

	/** A feed-forward layer's tensors, in the form its kernels read. */
	struct FeedForwardTensors {
		const Tensor &target, &normalized, &upWeight, &downWeight;
		Tensor upBias, downBias;

		FeedForwardTensors(
			const Tensor& target,
			const Tensor& normalized,
			const Tensor& upWeight,
			const Tensor& upBias,
			const Tensor& downWeight,
			const Tensor& downBias
		) :
				target(target),
				normalized(normalized),
				upWeight(upWeight),
				downWeight(downWeight),
				upBias(AffineParameter(upBias)),
				downBias(AffineParameter(downBias)) {
			if (!IsAligned(this->upBias))
				this->upBias = this->upBias.clone();
		}

		FeedForward Describe() const {
			FeedForward layer;
			layer.input = normalized.data_ptr();
			layer.upBias = upBias.data_ptr<float>();
			layer.downBias = downBias.data_ptr<float>();
			layer.residual = target.data_ptr();
			layer.tokens = target.size(1);
			layer.batchStride = target.stride(0);
			layer.tokenStride = target.stride(1);
			layer.rows = target.size(0) * target.size(1);
			layer.width = static_cast<int>(target.size(2));
			layer.hidden = static_cast<int>(downWeight.size(1));
			return layer;
		}

		/** Copies the weights in the order that the forward or the backward kernels read them. */
		Tensor ArrangeWeights(bool backward) const {
			const FeedForward layer = Describe();
			const Tensor up = upWeight.contiguous(), down = downWeight.contiguous();
			const Tensor result =
				torch::empty({static_cast<int64_t>(FeedForwardWeightChannels(layer.width, layer.hidden, backward))}, target.options());
			LaunchFeedForwardWeights(
				up.data_ptr(),
				down.data_ptr(),
				IsFullPrecision(up),
				layer.width,
				layer.hidden,
				backward ? nullptr : result.data_ptr(),
				backward ? result.data_ptr() : nullptr,
				CudaType(target),
				c10::cuda::getCurrentCUDAStream()
			);
			C10_CUDA_KERNEL_LAUNCH_CHECK();
			return result;
		}
	};

	Tensor RunFeedForward(const FeedForwardTensors& tensors) {
		c10::cuda::CUDAGuard guard(tensors.target.device());
		constexpr bool BACKWARD = true;
		const Tensor weights = tensors.ArrangeWeights(!BACKWARD), result = torch::empty_like(tensors.normalized);
		FeedForward layer = tensors.Describe();
		layer.forwardWeights = weights.data_ptr();
		LaunchFeedForward(layer, result.data_ptr(), CudaType(result), c10::cuda::getCurrentCUDAStream());
		C10_CUDA_KERNEL_LAUNCH_CHECK();
		return result;
	}

	struct FeedForwardGrads {
		Tensor normalized, upWeight, upBias, downWeight;
	};

	FeedForwardGrads RunFeedForwardBackward(const FeedForwardTensors& tensors, const Tensor& outputGrad) {
		c10::cuda::CUDAGuard guard(outputGrad.device());
		constexpr bool BACKWARD = true;
		const Tensor weights = tensors.ArrangeWeights(BACKWARD), inputGrad = torch::empty_like(tensors.normalized);
		FeedForward layer = tensors.Describe();
		layer.backwardWeights = weights.data_ptr();
		layer.outputGrad = outputGrad.data_ptr();

		const int groups = FeedForwardGroups(layer);
		const at::TensorOptions floats = outputGrad.options().dtype(at::kFloat);
		const Tensor upPartials = torch::empty({groups, 2 * layer.hidden, layer.width}, floats);
		const Tensor downPartials = torch::empty({groups, layer.hidden, layer.width}, floats);
		const Tensor biasPartials = torch::empty({groups, 2 * layer.hidden}, floats);

		const cudaDataType type = CudaType(outputGrad);
		const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
		LaunchFeedForwardInputGrad(layer, inputGrad.data_ptr(), type, stream);
		LaunchFeedForwardWeightGrad(
			layer,
			upPartials.data_ptr<float>(),
			downPartials.data_ptr<float>(),
			biasPartials.data_ptr<float>(),
			type,
			stream
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();

		return {
			inputGrad,
			upPartials.sum(0).to(tensors.upWeight.scalar_type()),
			biasPartials.sum(0),
			downPartials.sum(0).t().contiguous().to(tensors.downWeight.scalar_type())
		};
	}

	/** How many of the memory's tokens a read reads: the first ones, as many as `present` covers. */
	int64_t ReadTokens(const Tensor& memory, const Tensor& present) {
		return std::min(memory.size(1), present.size(1));
	}

	bool ReadLayerAvailable(const Tensor& target, const Tensor& memory, const Tensor& present, int64_t heads) {
		const int64_t width = target.size(2), headWidth = width / heads, tokens = memory.size(1);
		if (ReadTokens(memory, present) != tokens)
			return false;

		return target.scalar_type() != at::kFloat && target.size(0) >= READ_LAYER_MIN_ROWS && memory.size(2) == width &&
			width <= READ_LAYER_MAX_WIDTH && headWidth <= READ_LAYER_MAX_HEAD_WIDTH && headWidth % READ_LAYER_CHANNEL_MULTIPLE == 0 &&
			tokens <= READ_LAYER_MAX_TOKENS && tokens * width <= READ_LAYER_MAX_TOKEN_CHUNKS * READ_LAYER_CHANNEL_MULTIPLE &&
			target.stride(0) % FEED_FORWARD_CHANNEL_MULTIPLE == 0 && IsAligned(target) && IsAligned(memory) &&
			at::cuda::getDeviceProperties(target.device().index())->major >= MIN_TENSOR_CORE_CAPABILITY &&
			CudaModelKernelAvailable<ReadLayerKernelStatus>(target.device(), "attention layer");
	}

	/** The gradient of the [rows, tokens, width] memory that `reads` share. */
	Tensor RunMemoryGrad(
		const std::vector<FusedLayers::PendingReads::Read>& reads,
		at::IntArrayRef sizes,
		const at::TensorOptions& options
	) {
		c10::cuda::CUDAGuard guard(options.device());
		Tensor total;

		for (size_t first = 0; first < reads.size(); first += POOLED_READ_MAX_READS) {
			std::vector<PooledRead> kernels;
			int tokens = 0;

			for (size_t i = first; i < std::min(first + POOLED_READ_MAX_READS, reads.size()); ++i) {
				kernels.push_back(reads[i].kernel);
				tokens = std::max(tokens, reads[i].kernel.tokens);
			}

			// The kernel leaves out tokens that no read reads.
			const Tensor grad = tokens < sizes[1] ? torch::zeros(sizes, options) : torch::empty(sizes, options);
			LaunchPooledReadMemoryGrad(
				kernels.data(),
				static_cast<int>(kernels.size()),
				grad.data_ptr(),
				CudaType(grad),
				c10::cuda::getCurrentCUDAStream()
			);
			C10_CUDA_KERNEL_LAUNCH_CHECK();
			total = total.defined() ? total + grad : grad;
		}

		return total;
	}

	struct PendingHolder : torch::CustomClassHolder {
		std::shared_ptr<FusedLayers::PendingReads> pending;

		explicit PendingHolder(std::shared_ptr<FusedLayers::PendingReads> pending) : pending(std::move(pending)) {}
	};

	void SavePending(AutogradContext* context, const std::shared_ptr<FusedLayers::PendingReads>& pending) {
		context->saved_data["pending"] = c10::IValue::make_capsule(c10::make_intrusive<PendingHolder>(pending));
	}

	FusedLayers::PendingReads& SavedPending(AutogradContext* context) {
		return *c10::static_intrusive_pointer_cast<PendingHolder>(context->saved_data["pending"].toCapsule())->pending;
	}

	// Differentiable versions of the layers, for a backward pass that must itself be differentiated.
	Tensor DifferentiableNorm(const Tensor& tokens, const Tensor& scale, const Tensor& shift, double epsilon) {
		const Tensor input = tokens.to(at::kFloat);
		return torch::layer_norm(input, {tokens.size(-1)}, AffineParameter(scale), AffineParameter(shift), epsilon)
			.to(tokens.scalar_type());
	}

	Tensor DifferentiableLinear(const Tensor& input, const Tensor& weight, const Tensor& bias) {
		const Tensor projected = input.matmul(weight.to(input.scalar_type()).t());
		return bias.defined() ? (projected + bias).to(input.scalar_type()) : projected;
	}

	/**
	 * The gradients of `layer(inputs)` as a graph, where `layer` returns a tensor for each of `outputGrads`.
	 * Inputs that are undefined or need no gradient get an undefined one.
	 * So do all of them when no output that depends on them has a gradient.
	 */
	template <typename Layer>
	variable_list DifferentiableGrads(Layer layer, const variable_list& inputs, const variable_list& outputGrads) {
		variable_list aliases(inputs.size()), used, outputs, upstream, grads(inputs.size());
		std::vector<size_t> indices;

		for (size_t i = 0; i < inputs.size(); ++i) {
			if (!inputs[i].defined())
				continue;

			// One input can depend on another, as a later read's target does on the memory.
			// Differentiating by aliases leaves those paths to the rest of the graph, which already follows them.
			aliases[i] = inputs[i].view_as(inputs[i]);

			if (inputs[i].requires_grad()) {
				used.push_back(aliases[i]);
				indices.push_back(i);
			}
		}

		const variable_list results = layer(aliases);

		for (size_t i = 0; i < outputGrads.size(); ++i) {
			if (outputGrads[i].defined() && results[i].requires_grad()) {
				outputs.push_back(results[i]);
				upstream.push_back(outputGrads[i]);
			}
		}

		if (outputs.empty() || used.empty())
			return grads;

		constexpr bool RETAIN_GRAPH = true, CREATE_GRAPH = true, ALLOW_UNUSED = true;
		const variable_list usedGrads = torch::autograd::grad(outputs, used, upstream, RETAIN_GRAPH, CREATE_GRAPH, ALLOW_UNUSED);
		for (size_t i = 0; i < indices.size(); ++i)
			grads[indices[i]] = usedGrads[i];
		return grads;
	}

	/** A norm parameter as an argument of an autograd function, which can't take an undefined tensor. */
	std::optional<Tensor> Parameter(const Tensor& parameter) {
		return parameter.defined() ? std::optional(parameter) : std::nullopt;
	}

	struct NormalizeFunction : torch::autograd::Function<NormalizeFunction> {
		static Tensor forward(
			AutogradContext* context,
			const Tensor& tokens,
			const std::optional<Tensor>& optionalScale,
			const std::optional<Tensor>& optionalShift,
			double epsilon
		) {
			const Tensor scale = optionalScale.value_or(Tensor()), shift = optionalShift.value_or(Tensor());
			context->save_for_backward({tokens, scale, shift});
			context->saved_data["epsilon"] = epsilon;
			return RunNorm(tokens, scale, shift, epsilon);
		}

		static variable_list backward(AutogradContext* context, variable_list gradients) {
			const auto saved = context->get_saved_variables();
			const double epsilon = context->saved_data["epsilon"].toDouble();

			if (torch::GradMode::is_enabled()) {
				const auto layer = [&](const variable_list& inputs) -> variable_list {
					return {DifferentiableNorm(inputs[0], inputs[1], inputs[2], epsilon)};
				};
				variable_list grads = DifferentiableGrads(layer, {saved[0], saved[1], saved[2]}, {gradients[0]});
				grads.emplace_back();
				return grads;
			}

			const Tensor noResidualGrad;
			const NormGrads grads = RunNormBackward(saved[0], gradients[0].contiguous(), noResidualGrad, saved[1], epsilon);
			return {grads.input, grads.scale, grads.shift, Tensor()};
		}
	};

	/**
	 * Adds what the pending reads left behind to `grad`,
	 * which autograd collected from reads whose backward pass was itself differentiated.
	 */
	Tensor CollectMemoryGrad(AutogradContext* context, const Tensor& grad, at::IntArrayRef sizes, const at::TensorOptions& options) {
		const std::vector<FusedLayers::PendingReads::Read> reads = SavedPending(context).Take();
		if (reads.empty())
			return grad;
		const Tensor collected = RunMemoryGrad(reads, sizes, options);
		return grad.defined() ? grad + collected : collected;
	}

	// Memories are normalized without parameters, with LibTorch's default epsilon.
	constexpr float MEMORY_EPSILON = 1e-5f;

	struct ShareMemoryFunction : torch::autograd::Function<ShareMemoryFunction> {
		static Tensor forward(AutogradContext* context, const Tensor& memory, const std::shared_ptr<FusedLayers::PendingReads>& pending) {
			if (context) {
				context->save_for_backward({memory});

				// Reads that left their inputs in `pending` return no gradient.
				context->set_materialize_grads(false);
				SavePending(context, pending);
			}

			return memory.contiguous();
		}

		static variable_list backward(AutogradContext* context, variable_list gradients) {
			const Tensor memory = context->get_saved_variables()[0];
			return {CollectMemoryGrad(context, gradients[0], memory.sizes(), memory.options()), Tensor()};
		}
	};

	struct ShareTokensFunction : torch::autograd::Function<ShareTokensFunction> {
		/** `groups` must be a TensorList: autograd ignores the tensors in any other container, and they would get no gradient. */
		static variable_list forward(
			AutogradContext* context,
			at::TensorList groups,
			const std::shared_ptr<FusedLayers::PendingReads>& pending
		) {
			const Tensor& first = groups.front();

			if (context) {
				context->save_for_backward(groups.vec());
				context->set_materialize_grads(false);
				SavePending(context, pending);
			}

			c10::cuda::CUDAGuard guard(first.device());
			const Tensor result = torch::empty({first.size(0), CountTokens(groups), first.size(2)}, first.options());
			LaunchTokenNorm(Describe(groups), MEMORY_EPSILON, result.data_ptr(), CudaType(result), c10::cuda::getCurrentCUDAStream());
			C10_CUDA_KERNEL_LAUNCH_CHECK();
			return {result, first};
		}

		static variable_list backward(AutogradContext* context, variable_list gradients) {
			const variable_list groups = context->get_saved_variables();
			const Tensor &first = groups.front(), &firstGrad = gradients[1];
			const std::vector<int64_t> sizes = {first.size(0), CountTokens(groups), first.size(2)};
			const Tensor grad = CollectMemoryGrad(context, gradients[0], sizes, first.options());
			variable_list grads(groups.size() + 1);

			if (!grad.defined()) {
				grads[0] = firstGrad;
			} else if (torch::GradMode::is_enabled()) {
				const auto layer = [&](const variable_list& inputs) -> variable_list {
					return {DifferentiableNorm(torch::cat(inputs, 1), {}, {}, MEMORY_EPSILON)};
				};
				grads = DifferentiableGrads(layer, groups, {grad});
				if (firstGrad.defined())
					grads[0] = grads[0].defined() ? grads[0] + firstGrad : firstGrad;
				grads.emplace_back();
			} else {
				c10::cuda::CUDAGuard guard(first.device());
				TokenGroups layout = Describe(groups);

				for (size_t i = 0; i < groups.size(); ++i) {
					grads[i] = torch::empty(groups[i].sizes(), groups[i].options());
					layout.groups[i].grad = grads[i].data_ptr();
				}

				const Tensor outputGrad = grad.contiguous(), residual = firstGrad.defined() ? firstGrad.contiguous() : firstGrad;
				layout.firstResidualGrad = DataOrNull(residual);
				LaunchTokenNormBackward(
					layout,
					outputGrad.data_ptr(),
					MEMORY_EPSILON,
					CudaType(outputGrad),
					c10::cuda::getCurrentCUDAStream()
				);
				C10_CUDA_KERNEL_LAUNCH_CHECK();
			}

			return grads;
		}

	private:
		static int64_t CountTokens(at::TensorList groups) {
			int64_t tokens = 0;
			for (const Tensor& group : groups)
				tokens += group.size(1);
			return tokens;
		}

		static TokenGroups Describe(at::TensorList groups) {
			TokenGroups result{};
			result.count = static_cast<int>(groups.size());
			result.width = static_cast<int>(groups.front().size(2));
			result.batch = groups.front().size(0);
			for (size_t i = 0; i < groups.size(); ++i)
				result.groups[i] = {groups[i].data_ptr(), nullptr, static_cast<int>(groups[i].size(1))};
			return result;
		}
	};

	struct EmbedTokensFunction : torch::autograd::Function<EmbedTokensFunction> {
		using Groups = std::vector<FusedLayers::EmbeddedGroup>;

		/**
		 * `parameters` holds each group's weight and then its bias. It must be a TensorList for autograd to see them.
		 * Returns the memory, the first token and the presence mask.
		 */
		static variable_list forward(
			AutogradContext* context,
			at::TensorList parameters,
			const Tensor& observations,
			const Groups& groups,
			at::ScalarType type,
			const std::shared_ptr<FusedLayers::PendingReads>& pending
		) {
			const InputTensors tensors(parameters, observations, groups);
			TokenInput input = tensors.input;
			const at::TensorOptions options = observations.options();
			const Tensor memory = torch::empty({input.batch, input.tokens, input.width}, options.dtype(type));
			const Tensor first = torch::empty({input.batch, 1, input.width}, options.dtype(type));
			const Tensor present = torch::empty({input.batch, input.tokens}, options.dtype(at::kBool));
			input.memory = memory.data_ptr();
			input.first = first.data_ptr();
			input.present = present.data_ptr<bool>();

			if (context) {
				const Tensor inverse = torch::empty({input.batch, input.tokens}, options.dtype(at::kFloat));
				input.inverse = inverse.data_ptr<float>();

				variable_list saved = parameters.vec();
				saved.insert(saved.end(), {observations, memory, inverse});
				for (const auto& group : groups)
					saved.push_back(group.constants);

				context->save_for_backward(saved);
				context->saved_data["layout"] = Layout(groups);
				context->set_materialize_grads(false);
				context->mark_non_differentiable({present});
				SavePending(context, pending);
			}

			c10::cuda::CUDAGuard guard(observations.device());
			LaunchTokenInput(input, IsFullPrecision(parameters[0]), CudaType(memory), c10::cuda::getCurrentCUDAStream());
			C10_CUDA_KERNEL_LAUNCH_CHECK();
			return {memory, first, present};
		}

		static variable_list backward(AutogradContext* context, variable_list gradients) {
			const variable_list saved = context->get_saved_variables();
			const std::vector<int64_t> layout = context->saved_data["layout"].toIntVector();
			const size_t count = layout.size() / LAYOUT_FIELDS, parameterCount = 2 * count;
			const variable_list parameters(saved.begin(), saved.begin() + parameterCount);
			const Tensor &observations = saved[parameterCount], &memory = saved[parameterCount + 1], &inverse = saved[parameterCount + 2];
			const Groups groups = Restore(layout, {saved.begin() + parameterCount + 3, saved.end()});

			const Tensor memoryGrad = CollectMemoryGrad(context, gradients[0], memory.sizes(), memory.options());
			const Tensor& firstGrad = gradients[1];
			variable_list grads(parameterCount + OTHER_ARGUMENTS);
			if (!memoryGrad.defined() && !firstGrad.defined())
				return grads;

			if (torch::GradMode::is_enabled()) {
				const auto layer = [&](const variable_list& inputs) {
					return Differentiable(inputs, observations, groups, memory.scalar_type());
				};
				grads = DifferentiableGrads(layer, parameters, {memoryGrad, firstGrad});
				grads.resize(parameterCount + OTHER_ARGUMENTS);
				return grads;
			}

			const Tensor memoryRows = memoryGrad.defined() ? memoryGrad.contiguous() : memoryGrad;
			const Tensor firstRows = firstGrad.defined() ? firstGrad.contiguous() : firstGrad;
			const InputTensors tensors(parameters, observations, groups);
			TokenInput input = tensors.input;
			input.memory = memory.data_ptr();
			input.inverse = inverse.data_ptr<float>();
			input.memoryGrad = DataOrNull(memoryRows);
			input.firstGrad = DataOrNull(firstRows);

			c10::cuda::CUDAGuard guard(observations.device());
			const Tensor partials =
				torch::empty({TokenInputRowGroups(input.batch), TokenInputPartials(input)}, observations.options().dtype(at::kFloat));
			LaunchTokenInputGrad(input, partials.data_ptr<float>(), CudaType(memory), c10::cuda::getCurrentCUDAStream());
			C10_CUDA_KERNEL_LAUNCH_CHECK();

			const Tensor sums = partials.sum(0);
			int64_t offset = 0;

			for (size_t i = 0; i < parameterCount; ++i) {
				grads[i] = sums.narrow(0, offset, parameters[i].numel()).view(parameters[i].sizes()).to(parameters[i].scalar_type());
				offset += parameters[i].numel();
			}

			return grads;
		}

	private:
		static constexpr size_t OTHER_ARGUMENTS = 4, LAYOUT_FIELDS = 3;

		/** The kernel's description of the input, with the parameters that it points to. */
		struct InputTensors {
			TokenInput input{};
			variable_list parameters;

			InputTensors(at::TensorList source, const Tensor& observations, const Groups& groups) {
				input.count = static_cast<int>(groups.size());
				input.width = static_cast<int>(source[0].size(0));
				input.observations = observations.data_ptr<float>();
				input.batch = observations.size(0);
				input.rowStride = observations.stride(0);
				input.epsilon = MEMORY_EPSILON;

				for (size_t i = 0; i < groups.size(); ++i) {
					const Tensor weight = source[2 * i].contiguous(), bias = AffineParameter(source[2 * i + 1]);
					const Tensor& constants = groups[i].constants;
					TokenInputGroup& group = input.groups[i];
					group.weight = weight.data_ptr();
					group.bias = bias.data_ptr<float>();
					group.features = static_cast<int>(weight.size(1));
					group.tokens = groups[i].tokens;
					group.firstColumn = groups[i].firstColumn;
					group.presenceColumn = groups[i].presenceColumn;
					group.constants = FloatsOrNull(constants);
					group.constantFeatures = constants.defined() ? static_cast<int>(constants.size(1)) : 0;
					input.tokens += group.tokens;
					parameters.insert(parameters.end(), {weight, bias});
				}
			}
		};

		static std::vector<int64_t> Layout(const Groups& groups) {
			std::vector<int64_t> result;
			for (const auto& group : groups)
				result.insert(result.end(), {group.tokens, group.firstColumn, group.presenceColumn});
			return result;
		}

		/** The groups that Layout describes, without their parameters. */
		static Groups Restore(const std::vector<int64_t>& layout, const variable_list& constants) {
			Groups groups(constants.size());

			for (size_t i = 0; i < groups.size(); ++i) {
				const int64_t* fields = layout.data() + i * LAYOUT_FIELDS;
				groups[i].tokens = static_cast<int>(fields[0]);
				groups[i].firstColumn = static_cast<int>(fields[1]);
				groups[i].presenceColumn = static_cast<int>(fields[2]);
				groups[i].constants = constants[i];
			}

			return groups;
		}

		/** The memory and the first token from LibTorch's operators. */
		static variable_list Differentiable(
			const variable_list& parameters,
			const Tensor& observations,
			const Groups& groups,
			at::ScalarType type
		) {
			const int64_t batch = observations.size(0);
			variable_list tokens;

			for (size_t i = 0; i < groups.size(); ++i) {
				const auto& group = groups[i];
				const Tensor &weight = parameters[2 * i], &bias = parameters[2 * i + 1];
				const int64_t constants = group.constants.defined() ? group.constants.size(1) : 0, observed = weight.size(1) - constants;
				Tensor features =
						   observations.narrow(1, group.firstColumn, group.tokens * observed).reshape({batch, group.tokens, observed}),
					   absent;
				if (constants)
					features = torch::cat({features, group.constants.expand({batch, group.tokens, constants})}, -1);

				if (group.presenceColumn >= 0) {
					absent = observations.narrow(1, group.presenceColumn, group.tokens).gt(0.5).logical_not().unsqueeze(-1);
					features = features.masked_fill(absent, 0);
				}

				const Tensor embedded = torch::matmul(features.to(type), weight.to(type).t()) + bias.to(type);
				tokens.push_back(absent.defined() ? embedded.masked_fill(absent, 0) : embedded);
			}

			return {DifferentiableNorm(torch::cat(tokens, 1), {}, {}, MEMORY_EPSILON), tokens.front()};
		}
	};

	struct ReadLayerFunction : torch::autograd::Function<ReadLayerFunction> {
		static Tensor forward(
			AutogradContext* context,
			const Tensor& target,
			const Tensor& memory,
			const std::optional<Tensor>& optionalScale,
			const std::optional<Tensor>& optionalShift,
			const Tensor& queryWeight,
			const Tensor& queryBias,
			const Tensor& keyValueWeight,
			const Tensor& keyValueBias,
			const Tensor& outputWeight,
			const Tensor& outputBias,
			const Tensor& present,
			int64_t heads,
			double epsilon,
			const std::shared_ptr<FusedLayers::PendingReads>& pending,
			const Tensor& transposedKeyValue = {}
		) {
			const Tensor scale = optionalScale.value_or(Tensor()), shift = optionalShift.value_or(Tensor());

			if (ReadLayerAvailable(target, memory, present, heads)) {
				const variable_list inputs =
					{target, memory, scale, shift, queryWeight, queryBias, keyValueWeight, keyValueBias, outputWeight, outputBias};
				return ForwardFused(context, inputs, present, heads, epsilon, pending);
			}

			const at::ScalarType type = target.scalar_type();
			const Tensor normalized = RunNorm(target, scale, shift, epsilon);
			const Tensor queryWeights = queryWeight.to(type), outputWeights = outputWeight.to(type);
			const Tensor keyValueWeights = keyValueWeight.to(type).contiguous();
			const Tensor transposedWeights = transposedKeyValue.defined() ? transposedKeyValue : keyValueWeights.t().contiguous();
			const Tensor query = Project(normalized, queryWeights), value = torch::empty_like(query);

			Tensor attention;
			if (context)
				attention = torch::empty({heads, query.size(0), ReadTokens(memory, present)}, query.options().dtype(at::kFloat));

			const ReadTensors tensors{query, memory, present, keyValueWeights, transposedWeights, queryBias, keyValueBias, attention};
			PooledRead read = Describe(tensors, static_cast<int>(heads));
			read.result = value.data_ptr();

			// The backward kernels read the queries with their bias.
			if (context)
				read.biasedQuery = query.data_ptr();

			{
				c10::cuda::CUDAGuard guard(query.device());
				LaunchPooledRead(read, CudaType(query), c10::cuda::getCurrentCUDAStream());
				C10_CUDA_KERNEL_LAUNCH_CHECK();
			}

			if (context) {
				context->save_for_backward(
					{target,
					 memory,
					 scale,
					 shift,
					 queryWeight,
					 queryBias,
					 keyValueWeight,
					 keyValueBias,
					 outputWeight,
					 outputBias,
					 present,
					 normalized,
					 query,
					 value,
					 attention,
					 queryWeights,
					 keyValueWeights,
					 transposedWeights,
					 outputWeights}
				);
				context->saved_data["heads"] = heads;
				context->saved_data["epsilon"] = epsilon;
				SavePending(context, pending);
			}

			return RunBiasResidual(target, Project(value, outputWeights), outputBias);
		}

		static variable_list backward(AutogradContext* context, variable_list gradients) {
			const auto saved = context->get_saved_variables();
			const Tensor &target = saved[0], &memory = saved[1], &scale = saved[2], &queryWeight = saved[4], &queryBias = saved[5];
			const Tensor &keyValueWeight = saved[6], &keyValueBias = saved[7], &outputWeight = saved[8], &outputBias = saved[9];
			const Tensor &present = saved[10], &normalized = saved[11], &query = saved[12], &value = saved[13], &attention = saved[14];
			const Tensor &queryWeights = saved[15], &keyValueWeights = saved[16], &transposedWeights = saved[17],
						 &outputWeights = saved[18];
			const int heads = static_cast<int>(context->saved_data["heads"].toInt());
			const double epsilon = context->saved_data["epsilon"].toDouble();

			if (torch::GradMode::is_enabled()) {
				const variable_list inputs(saved.begin(), saved.begin() + DIFFERENTIABLE_INPUTS);
				const auto layer = [&](const variable_list& aliases) -> variable_list {
					return {Differentiable(aliases, present, heads, epsilon)};
				};
				variable_list grads = DifferentiableGrads(layer, inputs, {gradients[0]});
				grads.resize(ARGUMENTS);
				return grads;
			}

			if (!queryWeights.defined())
				return BackwardFused(context, saved, heads, epsilon, gradients[0].contiguous());

			const Tensor outputGrad = gradients[0].contiguous(), valueGrad = Project(outputGrad, outputWeights.t());
			const Tensor queryGrad = torch::empty_like(query), scoreGrad = torch::empty_like(attention);

			const ReadTensors tensors{query, memory, present, keyValueWeights, transposedWeights, queryBias, keyValueBias, attention};
			PooledRead read = Describe(tensors, heads);
			const int64_t width = query.size(2);
			const at::TensorOptions floats = query.options().dtype(at::kFloat);
			const Tensor biasPartials = torch::empty({PooledReadBiasGroups(read), 2, width}, floats);

			read.outputGrad = valueGrad.data_ptr();
			read.scoreGrad = scoreGrad.data_ptr<float>();
			read.result = queryGrad.data_ptr();
			read.biasGradPartials = biasPartials.data_ptr<float>();

			{
				c10::cuda::CUDAGuard guard(query.device());
				LaunchPooledRead(read, CudaType(query), c10::cuda::getCurrentCUDAStream());
				C10_CUDA_KERNEL_LAUNCH_CHECK();
			}

			if (context->needs_input_grad(MEMORY_ARGUMENT))
				SavedPending(context).Add({read, {query, transposedWeights, attention, valueGrad, scoreGrad}});

			const Tensor biasGrads = biasPartials.sum(0).to(queryBias.scalar_type());
			const NormGrads normGrads = RunNormBackward(target, Project(queryGrad, queryWeights.t()), outputGrad, scale, epsilon);

			return {
				normGrads.input,
				Tensor(),
				normGrads.scale,
				normGrads.shift,
				WeightGrad(queryGrad, normalized, queryWeight),
				biasGrads[0],
				KeyValueWeightGrad(read, query, keyValueWeight),
				torch::cat({torch::zeros_like(biasGrads[1]), biasGrads[1]}),
				WeightGrad(outputGrad, value, outputWeight),
				normGrads.residualSum.to(outputBias.scalar_type()),
				Tensor(),
				Tensor(),
				Tensor(),
				Tensor()
			};
		}

	private:
		static constexpr size_t MEMORY_ARGUMENT = 1;
		static constexpr int DIFFERENTIABLE_INPUTS = 10, ARGUMENTS = 14;

		/**
		 * The whole layer in one kernel.
		 * It saves no weights in the compute type, which is how the backward pass tells the two forms apart.
		 */
		static Tensor ForwardFused(
			AutogradContext* context,
			const variable_list& inputs,
			const Tensor& present,
			int64_t heads,
			double epsilon,
			const std::shared_ptr<FusedLayers::PendingReads>& pending
		) {
			const Tensor &target = inputs[0], &memory = inputs[1];
			c10::cuda::CUDAGuard guard(target.device());
			constexpr bool BACKWARD = true;
			const FusedTensors tensors(inputs, heads, !BACKWARD);
			ReadLayer layer = tensors.Describe(present, epsilon);
			const Tensor result = torch::empty(target.sizes(), target.options());

			if (context) {
				const Tensor normalized = torch::empty_like(result), query = torch::empty_like(result), value = torch::empty_like(result);
				const Tensor attention = torch::empty({heads, target.size(0), memory.size(1)}, target.options().dtype(at::kFloat));
				layer.normalized = normalized.data_ptr();
				layer.query = query.data_ptr();
				layer.value = value.data_ptr();
				layer.attention = attention.data_ptr<float>();

				variable_list saved = inputs;
				saved.insert(saved.end(), {present, normalized, query, value, attention, Tensor(), Tensor(), Tensor(), Tensor()});
				context->save_for_backward(saved);
				context->saved_data["heads"] = heads;
				context->saved_data["epsilon"] = epsilon;
				SavePending(context, pending);
			}

			LaunchReadLayer(layer, result.data_ptr(), CudaType(result), c10::cuda::getCurrentCUDAStream());
			C10_CUDA_KERNEL_LAUNCH_CHECK();
			return result;
		}

		static variable_list BackwardFused(
			AutogradContext* context,
			const variable_list& saved,
			int heads,
			double epsilon,
			const Tensor& outputGrad
		) {
			const variable_list inputs(saved.begin(), saved.begin() + DIFFERENTIABLE_INPUTS);
			const Tensor &target = saved[0], &memory = saved[1], &scale = saved[2], &queryWeight = saved[4], &queryBias = saved[5];
			const Tensor &keyValueWeight = saved[6], &outputWeight = saved[8], &outputBias = saved[9], &present = saved[10];
			const Tensor &normalized = saved[11], &query = saved[12], &value = saved[13], &attention = saved[14];
			c10::cuda::CUDAGuard guard(target.device());
			constexpr bool BACKWARD = true;
			const FusedTensors tensors(inputs, heads, BACKWARD);

			const Tensor targetGrad = torch::empty_like(outputGrad), valueGrad = torch::empty_like(outputGrad),
						 queryGrad = torch::empty_like(outputGrad);
			const Tensor scoreGrad = torch::empty_like(attention);
			const Tensor partials =
				torch::empty({ReadLayerGroups(target.size(0)), READ_LAYER_PARTIALS, target.size(2)}, target.options().dtype(at::kFloat));

			ReadLayer layer = tensors.Describe(present, epsilon);
			layer.attention = attention.data_ptr<float>();
			layer.outputGrad = outputGrad.data_ptr();
			layer.valueGrad = valueGrad.data_ptr();
			layer.queryGrad = queryGrad.data_ptr();
			layer.scoreGrad = scoreGrad.data_ptr<float>();
			layer.partials = partials.data_ptr<float>();
			LaunchReadLayer(layer, targetGrad.data_ptr(), CudaType(outputGrad), c10::cuda::getCurrentCUDAStream());
			C10_CUDA_KERNEL_LAUNCH_CHECK();

			const Tensor keyValueWeights = keyValueWeight.to(target.scalar_type()).contiguous(),
						 transposedWeights = keyValueWeights.t().contiguous();
			const ReadTensors readTensors{query, memory, present, keyValueWeights, transposedWeights, queryBias, saved[7], attention};
			PooledRead read = Describe(readTensors, heads);
			read.outputGrad = valueGrad.data_ptr();
			read.scoreGrad = scoreGrad.data_ptr<float>();
			if (context->needs_input_grad(MEMORY_ARGUMENT))
				SavedPending(context).Add({read, {query, transposedWeights, attention, valueGrad, scoreGrad}});

			const Tensor sums = partials.sum(0).to(queryBias.scalar_type());
			return {
				targetGrad,
				Tensor(),
				scale.defined() ? sums[3] : Tensor(),
				scale.defined() ? sums[4] : Tensor(),
				WeightGrad(queryGrad, normalized, queryWeight),
				sums[0],
				KeyValueWeightGrad(read, query, keyValueWeight),
				torch::cat({torch::zeros_like(sums[1]), sums[1]}),
				WeightGrad(outputGrad, value, outputWeight),
				sums[2].to(outputBias.scalar_type()),
				Tensor(),
				Tensor(),
				Tensor(),
				Tensor()
			};
		}

		static Tensor KeyValueWeightGrad(const PooledRead& read, const Tensor& query, const Tensor& weight) {
			c10::cuda::CUDAGuard guard(query.device());
			const Tensor partials =
				torch::empty({PooledReadWeightGroups(read), weight.size(0), weight.size(1)}, query.options().dtype(at::kFloat));
			LaunchPooledReadWeightGrad(read, partials.data_ptr<float>(), CudaType(query), c10::cuda::getCurrentCUDAStream());
			C10_CUDA_KERNEL_LAUNCH_CHECK();
			return partials.sum(0).to(weight.scalar_type());
		}

		/** The fused layer's inputs, in the form its kernel reads. */
		struct FusedTensors {
			const variable_list& inputs;
			int64_t heads;
			Tensor weights, scale, shift, queryBias, keyValueBias, outputBias;

			FusedTensors(const variable_list& inputs, int64_t heads, bool backward) :
					inputs(inputs),
					heads(heads),
					scale(AffineParameter(inputs[2])),
					shift(AffineParameter(inputs[3])),
					queryBias(AffineParameter(inputs[5])),
					keyValueBias(AffineParameter(inputs[7])),
					outputBias(AffineParameter(inputs[9])) {
				const Tensor query = inputs[4].contiguous(), keyValue = inputs[6].contiguous(), output = inputs[8].contiguous();
				const Tensor& target = inputs[0];
				const int width = static_cast<int>(target.size(2));
				weights = torch::empty({static_cast<int64_t>(ReadLayerWeightChannels(width))}, target.options());
				LaunchReadLayerWeights(
					query.data_ptr(),
					keyValue.data_ptr(),
					output.data_ptr(),
					IsFullPrecision(query),
					backward,
					width,
					static_cast<int>(heads),
					weights.data_ptr(),
					CudaType(target),
					c10::cuda::getCurrentCUDAStream()
				);
				C10_CUDA_KERNEL_LAUNCH_CHECK();
			}

			ReadLayer Describe(const Tensor& present, double epsilon) const {
				const Tensor &target = inputs[0], &memory = inputs[1];
				ReadLayer layer;
				layer.target = target.data_ptr();
				layer.targetStride = target.stride(0);
				layer.memory = memory.data_ptr();
				layer.present = present.data_ptr<bool>();
				layer.maskStride = present.stride(0);
				layer.scale = FloatsOrNull(scale);
				layer.shift = FloatsOrNull(shift);
				layer.epsilon = float(epsilon);
				layer.weights = weights.data_ptr();
				layer.queryBias = queryBias.data_ptr<float>();
				layer.valueBias = keyValueBias.data_ptr<float>() + target.size(2);
				layer.outputBias = outputBias.data_ptr<float>();
				layer.rows = target.size(0);
				layer.tokens = static_cast<int>(memory.size(1));
				layer.heads = static_cast<int>(heads);
				layer.width = static_cast<int>(target.size(2));
				return layer;
			}
		};

		struct ReadTensors {
			const Tensor &query, &memory, &present, &weights, &transposedWeights, &queryBias, &keyValueBias, &attention;
		};

		static PooledRead Describe(const ReadTensors& tensors, int heads) {
			const int64_t width = tensors.query.size(2);
			PooledRead read;
			read.query = tensors.query.data_ptr();
			read.memory = tensors.memory.data_ptr();
			read.present = tensors.present.data_ptr<bool>();
			read.weight = tensors.weights.data_ptr();
			read.transposedWeight = tensors.transposedWeights.data_ptr();
			read.queryBias = tensors.queryBias.data_ptr();
			read.valueBias = tensors.keyValueBias.narrow(0, width, width).data_ptr();
			read.fullPrecisionBias = IsFullPrecision(tensors.queryBias);
			read.attention = tensors.attention.defined() ? tensors.attention.data_ptr<float>() : nullptr;
			read.rows = tensors.query.size(0);
			read.maskStride = tensors.present.stride(0);
			read.tokens = static_cast<int>(ReadTokens(tensors.memory, tensors.present));
			read.tokenStride = static_cast<int>(tensors.memory.size(1));
			read.heads = heads;
			read.headWidth = static_cast<int>(width / heads);
			read.memoryWidth = static_cast<int>(tensors.memory.size(2));
			return read;
		}

		static Tensor Differentiable(const variable_list& inputs, const Tensor& present, int heads, double epsilon) {
			const Tensor& target = inputs[0];
			const int64_t tokens = ReadTokens(inputs[1], present);
			const Tensor memory = inputs[1].narrow(1, 0, tokens);
			const int64_t batch = target.size(0), headWidth = target.size(2) / heads;
			const Tensor normalized = DifferentiableNorm(target, inputs[2], inputs[3], epsilon);
			const Tensor query =
				DifferentiableLinear(normalized, inputs[4], inputs[5]).to(at::kFloat).reshape({batch, 1, heads, headWidth});
			const variable_list pair =
				DifferentiableLinear(memory, inputs[6], inputs[7]).to(at::kFloat).reshape({batch, tokens, 2, heads, headWidth}).unbind(2);

			// A row with no visible token reads zeros, so its scores must not become a softmax over minus infinities.
			const Tensor absent = present.narrow(1, 0, tokens).unsqueeze(-1).logical_not();
			const Tensor scores = (query * pair[0]).sum(-1) / std::sqrt(static_cast<double>(headWidth));
			const Tensor masked =
				torch::where(absent.all(1, true), 0., scores.masked_fill(absent, -std::numeric_limits<float>::infinity()));
			const Tensor weights = masked.softmax(1).masked_fill(absent, 0);
			const Tensor value = (weights.unsqueeze(-1) * pair[1]).sum(1).reshape_as(target).to(target.scalar_type());

			return target + DifferentiableLinear(value, inputs[8], inputs[9]);
		}
	};

	struct SwiGLULayerFunction : torch::autograd::Function<SwiGLULayerFunction> {
		static Tensor forward(
			AutogradContext* context,
			const Tensor& target,
			const std::optional<Tensor>& optionalScale,
			const std::optional<Tensor>& optionalShift,
			const Tensor& upWeight,
			const Tensor& upBias,
			const Tensor& downWeight,
			const Tensor& downBias,
			double epsilon
		) {
			const Tensor scale = optionalScale.value_or(Tensor()), shift = optionalShift.value_or(Tensor());
			const at::ScalarType type = target.scalar_type();
			const Tensor normalized = RunNorm(target, scale, shift, epsilon);

			// The fused layer computes its projections again in the backward pass, so it leaves the tensors that hold them undefined.
			const bool fused = FeedForwardAvailable(target, downWeight.size(1));
			Tensor projected, gated, upWeights, downWeights;

			if (!fused) {
				upWeights = upWeight.to(type);
				downWeights = downWeight.to(type);
				gated = ProjectAndGate(normalized, upWeights, upBias, context ? &projected : nullptr);
			}

			if (context) {
				context->save_for_backward(
					{target, scale, shift, upWeight, upBias, downWeight, downBias, normalized, projected, gated, upWeights, downWeights}
				);
				context->saved_data["epsilon"] = epsilon;
			}

			if (fused)
				return RunFeedForward({target, normalized, upWeight, upBias, downWeight, downBias});
			return RunBiasResidual(target, Project(gated, downWeights), downBias);
		}

		static variable_list backward(AutogradContext* context, variable_list gradients) {
			const auto saved = context->get_saved_variables();
			const Tensor &target = saved[0], &scale = saved[1], &upWeight = saved[3], &upBias = saved[4];
			const Tensor &downWeight = saved[5], &downBias = saved[6], &normalized = saved[7], &projected = saved[8];
			const Tensor &gated = saved[9], &upWeights = saved[10], &downWeights = saved[11];
			const double epsilon = context->saved_data["epsilon"].toDouble();

			if (torch::GradMode::is_enabled()) {
				const variable_list inputs(saved.begin(), saved.begin() + 7);
				const auto layer = [&](const variable_list& aliases) -> variable_list { return {Differentiable(aliases, epsilon)}; };
				variable_list grads = DifferentiableGrads(layer, inputs, {gradients[0]});
				grads.emplace_back();
				return grads;
			}

			const Tensor outputGrad = gradients[0].contiguous();

			if (!projected.defined()) {
				const FeedForwardGrads grads =
					RunFeedForwardBackward({target, normalized, upWeight, upBias, downWeight, downBias}, outputGrad);
				const NormGrads normGrads = RunNormBackward(target, grads.normalized, outputGrad, scale, epsilon);
				return {
					normGrads.input,
					normGrads.scale,
					normGrads.shift,
					grads.upWeight,
					grads.upBias.to(upBias.scalar_type()),
					grads.downWeight,
					normGrads.residualSum.to(downBias.scalar_type()),
					Tensor()
				};
			}

			Tensor upBiasGrad;
			const Tensor projectedGrad = ProjectAndGateBackward(outputGrad, downWeights, projected, upBias, upBiasGrad);
			const Tensor normalizedGrad = Project(projectedGrad, upWeights.t());
			const NormGrads normGrads = RunNormBackward(target, normalizedGrad, outputGrad, scale, epsilon);

			return {
				normGrads.input,
				normGrads.scale,
				normGrads.shift,
				WeightGrad(projectedGrad, normalized, upWeight),
				upBiasGrad,
				WeightGrad(outputGrad, gated, downWeight),
				normGrads.residualSum.to(downBias.scalar_type()),
				Tensor()
			};
		}

	private:
		static Tensor Differentiable(const variable_list& inputs, double epsilon) {
			const Tensor& target = inputs[0];
			const Tensor normalized = DifferentiableNorm(target, inputs[1], inputs[2], epsilon);
			const std::vector<Tensor> halves = DifferentiableLinear(normalized, inputs[3], inputs[4]).chunk(2, -1);
			return target + DifferentiableLinear(torch::silu(halves[0]) * halves[1], inputs[5], inputs[6]);
		}
	};

	struct DenseLayerFunction : torch::autograd::Function<DenseLayerFunction> {
		static Tensor forward(
			AutogradContext* context,
			const Tensor& input,
			const Tensor& weight,
			const Tensor& bias,
			const std::optional<Tensor>& optionalScale,
			const std::optional<Tensor>& optionalShift,
			double epsilon
		) {
			const Tensor scale = optionalScale.value_or(Tensor()), shift = optionalShift.value_or(Tensor());
			const Tensor weights = weight.to(input.scalar_type()), projected = at::mm(input, weights.t());

			if (context) {
				context->save_for_backward({input, weight, bias, scale, shift, weights, projected});
				context->saved_data["epsilon"] = epsilon;
			}

			const Tensor result = torch::empty({projected.size(0), projected.size(1) / 2}, projected.options());
			Run(projected, bias, scale, shift, epsilon, result);
			return result;
		}

		static variable_list backward(AutogradContext* context, variable_list gradients) {
			const auto saved = context->get_saved_variables();
			const Tensor &input = saved[0], &weight = saved[1], &bias = saved[2], &scale = saved[3], &shift = saved[4];
			const Tensor &weights = saved[5], &projected = saved[6];
			const double epsilon = context->saved_data["epsilon"].toDouble();

			if (torch::GradMode::is_enabled()) {
				const auto layer = [&](const variable_list& inputs) -> variable_list {
					const Tensor projection = DifferentiableLinear(inputs[0], inputs[1], inputs[2]);
					const std::vector<Tensor> halves = DifferentiableNorm(projection, inputs[3], inputs[4], epsilon).chunk(2, -1);
					return {torch::silu(halves[0]) * halves[1]};
				};
				variable_list grads = DifferentiableGrads(layer, {input, weight, bias, scale, shift}, {gradients[0]});
				grads.emplace_back();
				return grads;
			}

			const Tensor projectedGrad = torch::empty_like(projected);
			const Tensor partials =
				torch::empty({NormGateGroups(projected.size(0)), 3, projected.size(1)}, projected.options().dtype(at::kFloat));
			Run(projected, bias, scale, shift, epsilon, projectedGrad, gradients[0].contiguous(), partials);
			const Tensor sums = partials.sum(0).to(weight.scalar_type());

			return {
				context->needs_input_grad(0) ? at::mm(projectedGrad, weights) : Tensor(),
				WeightGrad(projectedGrad, input, weight),
				sums[2],
				scale.defined() ? sums[0] : Tensor(),
				scale.defined() ? sums[1] : Tensor(),
				Tensor()
			};
		}

	private:
		static void Run(
			const Tensor& projected,
			const Tensor& bias,
			const Tensor& scale,
			const Tensor& shift,
			double epsilon,
			const Tensor& result,
			const Tensor& outputGrad = {},
			const Tensor& partials = {}
		) {
			c10::cuda::CUDAGuard guard(projected.device());
			const Tensor scales = AffineParameter(scale), shifts = AffineParameter(shift);
			NormGate layer;
			layer.projected = projected.data_ptr();
			layer.bias = bias.data_ptr();
			layer.fullPrecisionBias = IsFullPrecision(bias);
			layer.scale = FloatsOrNull(scales);
			layer.shift = FloatsOrNull(shifts);
			layer.epsilon = float(epsilon);
			layer.outputGrad = DataOrNull(outputGrad);
			layer.result = result.data_ptr();
			layer.partials = partials.defined() ? partials.data_ptr<float>() : nullptr;
			layer.rows = projected.size(0);
			layer.width = static_cast<int>(projected.size(1) / 2);
			LaunchNormGate(layer, CudaType(projected), c10::cuda::getCurrentCUDAStream());
			C10_CUDA_KERNEL_LAUNCH_CHECK();
		}
	};
}

bool FusedLayers::Available(const Tensor& tokens, const Tensor& parameter) {
	const at::ScalarType type = tokens.scalar_type();
	return tokens.is_cuda() && tokens.dim() == 3 && tokens.numel() > 0 && tokens.stride(2) == 1 && tokens.size(2) <= ROW_NORM_MAX_WIDTH &&
		tokens.size(0) * tokens.size(1) <= INT_MAX / 8 && type == ComputeType(tokens) &&
		(type == at::kFloat || type == at::kHalf || type == at::kBFloat16) && parameter.device() == tokens.device() &&
		(parameter.scalar_type() == type || parameter.scalar_type() == at::kFloat) &&
		CudaModelKernelAvailable<RowNormKernelStatus>(tokens.device(), "layer norm") &&
		CudaModelKernelAvailable<SwiGLUKernelStatus>(tokens.device(), "SwiGLU gate") &&
		CudaModelKernelAvailable<BiasResidualKernelStatus>(tokens.device(), "bias and residual add");
}

bool FusedLayers::ReadAvailable(const Tensor& memory, int heads) {
	const int64_t width = memory.size(2), headWidth = heads > 0 ? width / heads : 0;
	return headWidth > 0 && width % heads == 0 && headWidth % POOLED_READ_CHANNEL_MULTIPLE == 0 &&
		headWidth <= POOLED_READ_MAX_HEAD_WIDTH && width <= POOLED_READ_MAX_MEMORY_WIDTH && memory.size(1) <= POOLED_READ_MAX_TOKENS &&
		memory.scalar_type() != at::kFloat && at::cuda::getDeviceProperties(memory.device().index())->major >= MIN_TENSOR_CORE_CAPABILITY &&
		CudaModelKernelAvailable<PooledReadKernelStatus>(memory.device(), "pooled attention read");
}

bool FusedLayers::DenseAvailable(const Tensor& input, const Tensor& weight) {
	const at::ScalarType type = ComputeType(input);
	return input.is_cuda() && input.dim() == 2 && input.numel() > 0 && weight.device() == input.device() && weight.size(0) % 2 == 0 &&
		weight.size(0) <= NORM_GATE_MAX_WIDTH && (type == at::kFloat || type == at::kHalf || type == at::kBFloat16) &&
		(weight.scalar_type() == type || weight.scalar_type() == at::kFloat) &&
		CudaModelKernelAvailable<NormGateKernelStatus>(input.device(), "dense layer norm and gate");
}

Tensor FusedLayers::DenseLayer(const Tensor& input, const Linear& projection, const Norm& norm) {
	const at::ScalarType type = ComputeType(input);
	const NoAutocast guard(AUTOCAST_KEYS);
	const Tensor rows = input.to(type).contiguous();
	if (!torch::GradMode::is_enabled())
		return DenseLayerFunction::forward(
			nullptr,
			rows,
			projection.weight,
			projection.bias,
			Parameter(norm.scale),
			Parameter(norm.shift),
			norm.epsilon
		);
	return DenseLayerFunction::apply(rows, projection.weight, projection.bias, Parameter(norm.scale), Parameter(norm.shift), norm.epsilon);
}

bool FusedLayers::ConvertWeights(at::TensorList sources, const std::vector<bool>& transposed, at::TensorList copies) {
	// The kernel loads and stores this many values at a time.
	constexpr int VALUES = WEIGHT_COPY_VALUES;
	constexpr uintptr_t ALIGNMENT = VALUES * sizeof(float);
	std::vector<WeightCopy> kernels;

	for (size_t i = 0; i < sources.size(); ++i) {
		const Tensor& source = sources[i];
		if (!source.is_cuda() || source.scalar_type() != at::kFloat || !source.is_contiguous() || source.dim() > 2 || source.numel() == 0 ||
			reinterpret_cast<uintptr_t>(source.data_ptr()) % ALIGNMENT != 0)
			return false;
		const int columns = static_cast<int>(source.size(-1)), rows = static_cast<int>(source.numel() / columns);

		// A transpose starts its accesses at every row and column, and not only at the start of the matrix.
		if (transposed[i] && (rows % VALUES != 0 || columns % VALUES != 0))
			return false;
		kernels.push_back({source.data_ptr<float>(), copies[i].data_ptr(), rows, columns, transposed[i]});
	}

	if (kernels.empty() || !CudaModelKernelAvailable<WeightCopyKernelStatus>(sources[0].device(), "weight conversion"))
		return false;

	c10::cuda::CUDAGuard guard(sources[0].device());

	for (size_t first = 0; first < kernels.size(); first += WEIGHT_COPY_MAX_COUNT) {
		const int count = static_cast<int>(std::min<size_t>(WEIGHT_COPY_MAX_COUNT, kernels.size() - first));
		LaunchWeightCopies(kernels.data() + first, count, CudaType(copies[0]), c10::cuda::getCurrentCUDAStream());
		C10_CUDA_KERNEL_LAUNCH_CHECK();
	}

	return true;
}

Tensor FusedLayers::Normalize(const Tensor& tokens, const Norm& norm) {
	const NoAutocast guard(AUTOCAST_KEYS);
	if (!torch::GradMode::is_enabled())
		return RunNorm(tokens, norm.scale, norm.shift, norm.epsilon);
	return NormalizeFunction::apply(tokens, Parameter(norm.scale), Parameter(norm.shift), norm.epsilon);
}

FusedLayers::SharedMemory FusedLayers::ShareMemory(const Tensor& memory) {
	const NoAutocast guard(AUTOCAST_KEYS);
	SharedMemory shared;
	shared.pending = std::make_shared<PendingReads>();
	shared.tokens = torch::GradMode::is_enabled() ? ShareMemoryFunction::apply(memory, shared.pending)
												  : ShareMemoryFunction::forward(nullptr, memory, shared.pending);
	return shared;
}

bool FusedLayers::ShareTokensAvailable(size_t groups) {
	return groups <= TokenGroups::MAX_GROUPS;
}

FusedLayers::SharedTokens FusedLayers::ShareTokens(const std::vector<Tensor>& groups) {
	const NoAutocast guard(AUTOCAST_KEYS);
	variable_list contiguous;
	for (const Tensor& group : groups)
		contiguous.push_back(group.contiguous());

	const auto pending = std::make_shared<PendingReads>();
	const at::TensorList tensors = contiguous;
	const variable_list outputs = torch::GradMode::is_enabled() ? ShareTokensFunction::apply(tensors, pending)
																: ShareTokensFunction::forward(nullptr, tensors, pending);
	return {{outputs[0], pending}, outputs[1]};
}

bool FusedLayers::EmbedTokensAvailable(const Tensor& observations, const std::vector<EmbeddedGroup>& groups) {
	const at::ScalarType type = ComputeType(observations);
	if (!observations.is_cuda() || observations.scalar_type() != at::kFloat || observations.requires_grad() || observations.numel() == 0 ||
		observations.stride(1) != 1 || (type != at::kHalf && type != at::kBFloat16) || groups.size() > TOKEN_INPUT_MAX_GROUPS ||
		groups.front().tokens != 1 || at::cuda::getDeviceProperties(observations.device().index())->major < MIN_TENSOR_CORE_CAPABILITY)
		return false;

	for (const EmbeddedGroup& group : groups) {
		const Tensor& weight = group.embedding.weight;
		if (weight.size(0) % TOKEN_INPUT_WIDTH_MULTIPLE != 0 || weight.size(0) > TOKEN_INPUT_MAX_WIDTH ||
			weight.size(1) > TOKEN_INPUT_MAX_FEATURES || weight.device() != observations.device() ||
			(weight.scalar_type() != at::kFloat && weight.scalar_type() != type))
			return false;
	}

	return CudaModelKernelAvailable<TokenInputKernelStatus>(observations.device(), "token input");
}

FusedLayers::EmbeddedTokens FusedLayers::EmbedTokens(const Tensor& observations, const std::vector<EmbeddedGroup>& groups) {
	const at::ScalarType type = ComputeType(observations);
	const NoAutocast guard(AUTOCAST_KEYS);
	variable_list parameters;
	for (const EmbeddedGroup& group : groups)
		parameters.insert(parameters.end(), {group.embedding.weight, group.embedding.bias});

	const auto pending = std::make_shared<PendingReads>();
	const at::TensorList tensors = parameters;
	const variable_list outputs = torch::GradMode::is_enabled()
		? EmbedTokensFunction::apply(tensors, observations, groups, type, pending)
		: EmbedTokensFunction::forward(nullptr, tensors, observations, groups, type, pending);
	return {{{outputs[0], pending}, outputs[1]}, outputs[2]};
}

Tensor FusedLayers::ReadLayer(
	const Tensor& target,
	const SharedMemory& memory,
	const Tensor& present,
	int heads,
	const Norm& norm,
	const Linear& query,
	const Linear& keyValue,
	const Linear& output
) {
	TORCH_CHECK(
		target.scalar_type() == memory.tokens.scalar_type() && target.scalar_type() != at::kFloat,
		"A fused read needs a target and a memory of one 16-bit type, got ",
		target.scalar_type(),
		" and ",
		memory.tokens.scalar_type()
	);
	const NoAutocast guard(AUTOCAST_KEYS);
	auto run = [&](auto&& function) {
		return function(
			target,
			memory.tokens,
			Parameter(norm.scale),
			Parameter(norm.shift),
			query.weight,
			query.bias,
			keyValue.weight,
			keyValue.bias,
			output.weight,
			output.bias,
			present,
			int64_t(heads),
			norm.epsilon,
			memory.pending
		);
	};

	if (torch::GradMode::is_enabled())
		return run([](const auto&... arguments) { return ReadLayerFunction::apply(arguments...); });
	return run([&](const auto&... arguments) { return ReadLayerFunction::forward(nullptr, arguments..., keyValue.transposed); });
}

Tensor FusedLayers::SwiGLULayer(const Tensor& target, const Norm& norm, const Linear& up, const Linear& down) {
	const NoAutocast guard(AUTOCAST_KEYS);
	if (!torch::GradMode::is_enabled())
		return SwiGLULayerFunction::forward(
			nullptr,
			target,
			Parameter(norm.scale),
			Parameter(norm.shift),
			up.weight,
			up.bias,
			down.weight,
			down.bias,
			norm.epsilon
		);
	return SwiGLULayerFunction::apply(
		target,
		Parameter(norm.scale),
		Parameter(norm.shift),
		up.weight,
		up.bias,
		down.weight,
		down.bias,
		norm.epsilon
	);
}
#endif
