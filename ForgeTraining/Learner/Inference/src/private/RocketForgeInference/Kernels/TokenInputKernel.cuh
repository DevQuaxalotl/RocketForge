#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>
#include <cstdint>

namespace RocketForge {
	constexpr int TOKEN_INPUT_MAX_GROUPS = 8, TOKEN_INPUT_MAX_FEATURES = 128, TOKEN_INPUT_MAX_WIDTH = 256, TOKEN_INPUT_WIDTH_MULTIPLE = 32;

	/** Tokens that share an embedding. */
	struct TokenInputGroup {
		// [width, features] weights, and a [width] FP32 bias.
		const void* weight;
		const float* bias;
		int features, tokens;

		// The first token's first column in the observations. The other tokens follow without gaps.
		int firstColumn;

		// The column that says whether the first token is present, or -1 when all of them always are.
		int presenceColumn;

		// The last features of each token, which are the same in every row: [tokens, constantFeatures].
		const float* constants;
		int constantFeatures;
	};

	/**
	 * Turns observations into token embeddings, and those into a memory for attention by a layer norm without parameters.
	 * Absent tokens become zeros, whatever their features hold.
	 */
	struct TokenInput {
		TokenInputGroup groups[TOKEN_INPUT_MAX_GROUPS];
		int count, width, tokens;

		// [batch, rowStride] FP32.
		const float* observations;
		int64_t batch, rowStride;
		float epsilon;

		// [batch, tokens, width], and the first token's embedding: [batch, width].
		void *memory, *first;

		// [batch, tokens], set by the forward pass.
		bool* present;

		// [batch, tokens] inverse deviations, which the backward pass reads. The forward pass leaves them out when it's null.
		float* inverse;

		// The gradients of `memory` and `first`. Either can be null.
		const void *memoryGrad, *firstGrad;
	};

	/** Checks that the active device's driver can load the compiled kernel image. The kernels need compute capability 8.0. */
	cudaError_t TokenInputKernelStatus();

	/** Types are CUDA_R_16F and CUDA_R_16BF. The weights are FP32 when `fullPrecision` is set, and otherwise of that type. */
	void LaunchTokenInput(const TokenInput& input, bool fullPrecision, cudaDataType type, cudaStream_t stream);

	/** How many row groups the backward pass sums the parameter gradients over. */
	int TokenInputRowGroups(int64_t batch);

	/** The floats of one row group: for each token group its [width, features] weight gradient and then its [width] bias gradient. */
	int64_t TokenInputPartials(const TokenInput& input);

	/** Writes [TokenInputRowGroups, TokenInputPartials] sums. */
	void LaunchTokenInputGrad(const TokenInput& input, float* partials, cudaDataType type, cudaStream_t stream);
}
