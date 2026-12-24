#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>
#include <cstdint>

namespace RocketForge {
	/** The widest row the fused layer norm handles; its backward pass keeps three sums per channel in shared memory. */
	constexpr int ROW_NORM_MAX_WIDTH = 1024;

	/** Rows of `width` contiguous channels. Row `r` starts at `(r / tokens) * batchStride + (r % tokens) * tokenStride`. */
	struct NormRows {
		const void* data;
		int64_t rows, tokens, batchStride, tokenStride;
		int width;
	};

	/** Token groups that make up each row's tokens, in order. */
	struct TokenGroups {
		static constexpr int MAX_GROUPS = 8;

		struct Group {
			// [batch, tokens, width], and where the backward pass writes its gradient.
			const void* data;
			void* grad;
			int tokens;
		};

		Group groups[MAX_GROUPS];
		int count, width;
		int64_t batch;

		// Added to the first group's gradient when it isn't null.
		const void* firstResidualGrad;
	};

	/** Checks that the active device's driver can load the compiled kernel image. */
	cudaError_t RowNormKernelStatus();

	/**
	 * Writes each row's layer norm into the contiguous `result`, computing in FP32 and rounding once to the rows' type.
	 * `scale` and `shift` are the FP32 affine parameters, or both null.
	 */
	void LaunchRowNorm(
		const NormRows& input,
		const float* scale,
		const float* shift,
		float epsilon,
		void* result,
		cudaDataType type,
		cudaStream_t stream
	);

	/** Writes the layer norm of every token, without affine parameters, into the contiguous [batch, all tokens, width] `result`. */
	void LaunchTokenNorm(const TokenGroups& groups, float epsilon, void* result, cudaDataType type, cudaStream_t stream);

	/** Writes the groups' gradients, given the contiguous gradient of `LaunchTokenNorm`'s result. */
	void LaunchTokenNormBackward(const TokenGroups& groups, const void* outputGrad, float epsilon, cudaDataType type, cudaStream_t stream);

	/** How many groups the backward pass splits `rows` into, each with its own partial parameter gradients. */
	int RowNormGroups(int64_t rows);

	/**
	 * Writes the gradient of the rows `LaunchRowNorm` read into the contiguous `result`,
	 * adding the contiguous `residualGrad` when it isn't null.
	 * A non-null `partials` receives [groups, 3, width] sums of the scale gradients, the shift gradients, and `residualGrad`;
	 * adding up the groups gives the gradients of the parameters and of a bias that was added to the residual.
	 */
	void LaunchRowNormBackward(
		const NormRows& input,
		const void* outputGrad,
		const void* residualGrad,
		const float* scale,
		float epsilon,
		void* result,
		float* partials,
		cudaDataType type,
		cudaStream_t stream
	);
}
