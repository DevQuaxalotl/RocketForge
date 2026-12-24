#pragma once

#include <torch/types.h>
#include <memory>
#include <vector>

/**
 * Encoder layers whose forward and backward passes run on fused CUDA kernels.
 * Each gives the same result as its LibTorch operators within the compute type's rounding:
 * the autocast type when autocast is on, and otherwise the input's type.
 * Asking for a graph of a layer's gradient switches its backward pass to differentiable operators.
 */
namespace RocketForge::FusedLayers {
	struct Linear {
		torch::Tensor weight, bias;

		// The weight's contiguous transpose in the compute type. Undefined when the caller has none.
		torch::Tensor transposed;
	};

	/** A layer norm over the last dimension. Both tensors are undefined when it has no affine parameters. */
	struct Norm {
		torch::Tensor scale, shift;
		double epsilon = 1e-5;
	};

	/**
	 * Converts FP32 `sources`, or their transposes, into contiguous FP16 or BF16 `copies` with one kernel.
	 * Returns false without copying anything when the kernel can't run on them.
	 */
	bool ConvertWeights(at::TensorList sources, const std::vector<bool>& transposed, at::TensorList copies);

	/** What the reads of one shared memory leave for its backward pass. */
	class PendingReads;

	/** Tokens that any number of reads attend to. Their backward pass computes the gradient of every read at once. */
	struct SharedMemory {
		torch::Tensor tokens;
		std::shared_ptr<PendingReads> pending;
	};

	/**
	 * Whether the fused kernels can run on [rows, tokens, width] `tokens`.
	 * `parameter` is any parameter of the encoder, whose parameters are all FP32 or all the tokens' type.
	 */
	bool Available(const torch::Tensor& tokens, const torch::Tensor& parameter);

	/** Whether ReadLayer can read [rows, tokens, width] FP16 or BF16 `memory` with this many heads. */
	bool ReadAvailable(const torch::Tensor& memory, int heads);

	/** Whether DenseLayer can run on [rows, width] `input` with this projection weight. */
	bool DenseAvailable(const torch::Tensor& input, const torch::Tensor& weight);

	/** Returns `SwiGLU(norm(projection(input)))`. The weight may be a copy in the compute type; the other parameters are read in FP32. */
	torch::Tensor DenseLayer(const torch::Tensor& input, const Linear& projection, const Norm& norm);

	torch::Tensor Normalize(const torch::Tensor& tokens, const Norm& norm);

	/** Prepares [rows, tokens, width] `memory` for reads. */
	SharedMemory ShareMemory(const torch::Tensor& memory);

	struct SharedTokens {
		SharedMemory memory;

		// The first group's tokens as they were. Using them instead of the group itself lets one kernel add up both of its gradients.
		torch::Tensor first;
	};

	/** Whether ShareTokens can run on this many groups. */
	bool ShareTokensAvailable(size_t groups);

	/**
	 * Prepares [rows, tokens, width] `groups` of tokens for reads as one memory, after a layer norm with no parameters.
	 * Reading the groups directly saves concatenating them.
	 */
	SharedTokens ShareTokens(const std::vector<torch::Tensor>& groups);

	/** Tokens that share an embedding. */
	struct EmbeddedGroup {
		Linear embedding;
		int tokens = 1;

		// Where the observations hold the first token's features and whether it is present, which is -1 for tokens that always are.
		int firstColumn = 0, presenceColumn = -1;

		// [tokens, count] features that follow the observed ones and are the same in every row. Undefined when there are none.
		torch::Tensor constants;
	};

	struct EmbeddedTokens {
		SharedTokens tokens;

		// A boolean [rows, tokens] mask.
		torch::Tensor present;
	};

	/** Whether EmbedTokens can run on [rows, columns] `observations` in this pass's compute type. It gives them no gradient. */
	bool EmbedTokensAvailable(const torch::Tensor& observations, const std::vector<EmbeddedGroup>& groups);

	/** Embeds every group's tokens, with zeros for absent ones, and prepares them for reads as ShareTokens does. */
	EmbeddedTokens EmbedTokens(const torch::Tensor& observations, const std::vector<EmbeddedGroup>& groups);

	/**
	 * Returns `target + output(attention(query(norm(target)), keyValue(memory)))` for a [rows, 1, width] `target` of the memory's type.
	 * `present` is a boolean [rows, count] mask, and the layer reads the memory's first `count` tokens, or all of them if it has fewer.
	 * A row that can't read any token reads zeros.
	 * The key bias shifts all of a head's scores equally, so it has no effect and its gradient is exactly zero.
	 */
	torch::Tensor ReadLayer(
		const torch::Tensor& target,
		const SharedMemory& memory,
		const torch::Tensor& present,
		int heads,
		const Norm& norm,
		const Linear& query,
		const Linear& keyValue,
		const Linear& output
	);

	/** Returns `target + down(SwiGLU(up(norm(target))))` for a [rows, tokens, width] `target`. */
	torch::Tensor SwiGLULayer(const torch::Tensor& target, const Norm& norm, const Linear& up, const Linear& down);
}
