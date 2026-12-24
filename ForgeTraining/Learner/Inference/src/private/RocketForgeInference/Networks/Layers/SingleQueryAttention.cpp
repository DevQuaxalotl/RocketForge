#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
#include <RocketForgeInference/Networks/Layers/SingleQueryAttention.h>
#include <RocketForgeInference/Kernels/CurvatureKernels.cuh>
#include <RocketForgeInference/Kernels/SingleQueryAttentionKernel.cuh>

#include <RocketForgeInference/Kernels/CudaModelKernelSupport.h>
#include <ATen/cuda/CUDADataType.h>
#include <torch/autograd.h>
#include <climits>
#include <cmath>
#include <limits>

using torch::Tensor;

namespace {
	constexpr int REGISTER_TOKENS = 8;

	// The backward pass writes key and value gradients into keyValueGrad and expects already biased projections.
	Tensor Run(
		const Tensor& query,
		const Tensor& keyValue,
		const Tensor& present,
		int heads,
		const Tensor& outputGrad,
		const Tensor& logSumExp,
		Tensor& keyValueGrad,
		const Tensor& queryBias = {},
		const Tensor& keyValueBias = {}
	) {
		c10::cuda::CUDAGuard guard(query.device());
		Tensor result = torch::empty_like(query);
		if (outputGrad.defined())
			keyValueGrad = torch::empty_like(keyValue);
		RocketForge::LaunchSingleQueryAttention(
			query.data_ptr(),
			keyValue.data_ptr(),
			queryBias.defined() ? queryBias.data_ptr() : nullptr,
			keyValueBias.defined() ? keyValueBias.data_ptr() : nullptr,
			present.data_ptr<bool>(),
			outputGrad.defined() ? outputGrad.data_ptr() : nullptr,
			logSumExp.defined() ? logSumExp.data_ptr<float>() : nullptr,
			result.data_ptr(),
			keyValueGrad.defined() ? keyValueGrad.data_ptr() : nullptr,
			query.size(0),
			heads,
			static_cast<int>(query.size(2) / heads),
			present.stride(0),
			static_cast<int>(keyValue.size(1)),
			at::cuda::ScalarTypeToCudaDataType(query.scalar_type()),
			c10::cuda::getCurrentCUDAStream()
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();
		return result;
	}

	/** The FP32 gradients of the query and of the keys and values, as a function of those and the output's gradient. */
	class ReadInputGradients : public torch::autograd::Function<ReadInputGradients> {
	public:
		static torch::autograd::variable_list forward(
			torch::autograd::AutogradContext* ctx,
			const Tensor& query,
			const Tensor& keyValue,
			const Tensor& outputGrad,
			const Tensor& present,
			const std::optional<Tensor>& logSumExp,
			int64_t heads
		) {
			ctx->save_for_backward({query, keyValue, outputGrad, present});
			ctx->saved_data["heads"] = heads;
			ctx->set_materialize_grads(false);
			Tensor keyValueGrad;
			const Tensor queryGrad =
				Run(query, keyValue, present, static_cast<int>(heads), outputGrad, logSumExp.value_or(Tensor()), keyValueGrad);
			return {queryGrad, keyValueGrad};
		}

		static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list gradients) {
			TORCH_CHECK(!torch::GradMode::is_enabled(), "The fused single-query attention has no third derivative");
			torch::autograd::variable_list result(6);
			if (!gradients[0].defined() && !gradients[1].defined())
				return result;

			const torch::autograd::variable_list saved = ctx->get_saved_variables();
			const Tensor &query = saved[0], &keyValue = saved[1], &outputGrad = saved[2], &present = saved[3];
			const Tensor queryCotangent = gradients[0].defined() ? gradients[0].contiguous() : Tensor();
			const Tensor keyValueCotangent = gradients[1].defined() ? gradients[1].contiguous() : Tensor();
			const c10::cuda::CUDAGuard guard(query.device());
			for (int i = 0; i < 3; ++i)
				result[i] = torch::empty_like(saved[i]);

			RocketForge::ReadCurvature read;
			read.query = query.data_ptr<float>();
			read.keyValue = keyValue.data_ptr<float>();
			read.outputGrad = outputGrad.data_ptr<float>();
			read.present = present.data_ptr<bool>();
			read.presentStride = present.stride(0);
			read.queryCotangent = queryCotangent.defined() ? queryCotangent.data_ptr<float>() : nullptr;
			read.keyValueCotangent = keyValueCotangent.defined() ? keyValueCotangent.data_ptr<float>() : nullptr;
			read.queryGrad = result[0].data_ptr<float>();
			read.keyValueGrad = result[1].data_ptr<float>();
			read.outputGradGrad = result[2].data_ptr<float>();
			read.rows = query.size(0);
			read.heads = static_cast<int>(ctx->saved_data["heads"].toInt());
			read.headWidth = static_cast<int>(query.size(2)) / read.heads;
			read.tokens = static_cast<int>(keyValue.size(1));
			RocketForge::LaunchReadCurvature(read, c10::cuda::getCurrentCUDAStream());
			C10_CUDA_KERNEL_LAUNCH_CHECK();

			return result;
		}
	};

	class SingleQueryAttention : public torch::autograd::Function<SingleQueryAttention> {
	public:
		static Tensor forward(torch::autograd::AutogradContext* ctx, Tensor query, Tensor keyValue, Tensor present, int64_t heads) {
			// Reads longer than the register path recompute their weights in backward from each head's saved normalizer.
			Tensor logSumExp;
			if (keyValue.size(1) > REGISTER_TOKENS)
				logSumExp = torch::empty({query.size(0) * heads}, query.options().dtype(torch::kFloat));
			Tensor unused;
			Tensor result = Run(query, keyValue, present, static_cast<int>(heads), {}, logSumExp, unused);
			ctx->save_for_backward({query, keyValue, present, logSumExp});
			ctx->saved_data["heads"] = heads;
			return result;
		}

		static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list gradients) {
			const auto saved = ctx->get_saved_variables();
			const Tensor& query = saved[0];
			const Tensor& keyValue = saved[1];
			const Tensor& present = saved[2];
			const int heads = static_cast<int>(ctx->saved_data["heads"].toInt());
			const Tensor outputGrad = gradients[0].contiguous();

			if (!torch::GradMode::is_enabled()) {
				Tensor keyValueGrad;
				const Tensor queryGrad = Run(query, keyValue, present, heads, outputGrad, saved[3], keyValueGrad);
				return {queryGrad, keyValueGrad, Tensor(), Tensor()};
			}

			// A caller requesting another derivative needs a backward graph it can differentiate.
			if (query.scalar_type() == at::kFloat && keyValue.size(1) <= RocketForge::CURVATURE_MAX_READ_TOKENS &&
				RocketForge::CudaModelKernelAvailable<RocketForge::CurvatureKernelStatus>(query.device(), "second derivatives")) {
				// A custom autograd function takes a tensor that may be undefined only as an optional.
				const std::optional<Tensor> logSumExp = saved[3].defined() ? std::optional(saved[3]) : std::nullopt;
				const torch::autograd::variable_list inputGrads =
					ReadInputGradients::apply(query, keyValue, outputGrad, present, logSumExp, int64_t(heads));
				return {inputGrads[0], inputGrads[1], Tensor(), Tensor()};
			}

			const auto batch = query.size(0), tokens = keyValue.size(1), width = query.size(2) / heads;
			const double scale = 1. / std::sqrt(double(width));
			auto q = query.to(at::kFloat).reshape({batch, 1, heads, width});
			auto pair = keyValue.to(at::kFloat).reshape({batch, tokens, 2, heads, width}).unbind(2);
			auto k = pair[0], v = pair[1];
			auto valid = present.narrow(1, 0, tokens).unsqueeze(-1);
			auto scores = ((q * k).sum(-1) * scale).masked_fill(valid.logical_not(), -std::numeric_limits<float>::infinity());
			auto weights = torch::where(valid.any(1, true), scores, 0.).softmax(1).masked_fill(valid.logical_not(), 0);
			auto grad = outputGrad.to(at::kFloat).reshape_as(q);
			auto weightGrad = (grad * v).sum(-1);
			auto scoreGrad = (scale * weights * (weightGrad - (weightGrad * weights).sum(1, true))).unsqueeze(-1);
			auto queryGrad = (scoreGrad * k).sum(1).reshape_as(query);
			auto keyValueGrad = torch::stack({scoreGrad * q, weights.unsqueeze(-1) * grad}, 2).reshape_as(keyValue);
			return {queryGrad.to(query.scalar_type()), keyValueGrad.to(keyValue.scalar_type()), Tensor(), Tensor()};
		}
	};

	bool Supported(const Tensor& query, const Tensor& keyValue, const Tensor& present, int heads) {
		const auto type = query.scalar_type();
		if (!query.is_cuda() || query.dim() != 3 || keyValue.dim() != 3 || present.dim() != 2 || heads <= 0)
			return false;

		const int64_t batch = query.size(0), width = query.size(2), tokens = keyValue.size(1);
		return batch > 0 && query.size(1) == 1 && width > 0 && width % heads == 0 &&
			width / heads <= RocketForge::SINGLE_QUERY_ATTENTION_MAX_HEAD_WIDTH && keyValue.size(0) == batch &&
			keyValue.size(2) == 2 * width && tokens > 0 && tokens <= INT_MAX &&
			(type == at::kFloat || type == at::kHalf || type == at::kBFloat16) && keyValue.scalar_type() == type && query.is_contiguous() &&
			keyValue.is_contiguous() && keyValue.device() == query.device() && present.scalar_type() == at::kBool &&
			present.device() == query.device() && present.size(0) == batch && present.size(1) >= tokens && present.stride(1) == 1 &&
			batch * heads <= INT_MAX;
	}

	bool BiasSupported(const Tensor& bias, const Tensor& projection) {
		return !bias.defined() ||
			(bias.dim() == 1 && bias.size(0) == projection.size(2) && bias.is_contiguous() &&
			 bias.scalar_type() == projection.scalar_type() && bias.device() == projection.device());
	}
}

Tensor RocketForge::TrySingleQueryAttention(
	const Tensor& query,
	const Tensor& keyValue,
	const Tensor& present,
	int heads,
	const Tensor& queryBias,
	const Tensor& keyValueBias
) {
	if (!Supported(query, keyValue, present, heads) || !BiasSupported(queryBias, query) || !BiasSupported(keyValueBias, keyValue) ||
		!CudaModelKernelAvailable<SingleQueryAttentionKernelStatus>(query.device(), "single-query attention"))
		return {};

	if (torch::GradMode::is_enabled()) {
		// Backward needs already biased projections, including when only the bias requires a gradient.
		if (queryBias.defined() || keyValueBias.defined())
			return {};

		if (query.requires_grad() || keyValue.requires_grad())
			return SingleQueryAttention::apply(query, keyValue, present, int64_t(heads));
	}

	Tensor unused;
	return Run(query, keyValue, present, heads, {}, {}, unused, queryBias, keyValueBias);
}
#endif
