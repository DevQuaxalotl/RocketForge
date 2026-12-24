#pragma once

#include <torch/types.h>

namespace RocketForge {
	/**
	 * Reads packed keys and values with one query per row, on CUDA, for any number of keys.
	 * `query` is [rows, 1, width], `keyValue` is [rows, keys, 2 * width] with every head's keys before its values,
	 * and `present` is a boolean [rows, >= keys] mask whose last dimension is contiguous.
	 * Defined `queryBias` and `keyValueBias` are added to projections that left them out, and are only supported without autograd.
	 * Returns an undefined tensor when the inputs or device need the general attention backend.
	 */
	torch::Tensor TrySingleQueryAttention(
		const torch::Tensor& query,
		const torch::Tensor& keyValue,
		const torch::Tensor& present,
		int heads,
		const torch::Tensor& queryBias = {},
		const torch::Tensor& keyValueBias = {}
	);
}
