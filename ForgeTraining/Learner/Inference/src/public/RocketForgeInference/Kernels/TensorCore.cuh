#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace {
	/** Eight 16-bit channels, the unit the tensor-core kernels move through global memory. */
	template <typename T>
	union alignas(16) Pack {
		static constexpr int SIZE = 8;
		uint4 words;
		T channels[SIZE];

		__device__ Pack() {}

		__device__ explicit Pack(const T* source) : words(*reinterpret_cast<const uint4*>(source)) {}

		__device__ void Store(T* target) const { *reinterpret_cast<uint4*>(target) = words; }

		__device__ static Pack Zero() {
			Pack pack;
			pack.words = make_uint4(0, 0, 0, 0);
			return pack;
		}
	};

	/** Two 16-bit channels, the unit a thread feeds to the tensor cores. */
	template <typename T>
	union Pair {
		uint32_t word;
		T channels[2];

		Pair() = default;

		__device__ Pair(T first, T second) {
			channels[0] = first;
			channels[1] = second;
		}
	};

	/**
	 * One warp's share of a tensor-core multiply: ROWS x COLUMNS outputs summed over DEPTH inner channels.
	 * Both operands are stored with their inner channels contiguous.
	 * A thread holds the outputs at (row, Column()), (row, Column() + 1), (row + 8, Column()) and (row + 8, Column() + 1).
	 * It reads inner channels in pairs, from the 32-bit words at Near(step) and Far(step) of a row.
	 */
	struct Fragment {
		static constexpr int ROWS = 16, COLUMNS = 8, DEPTH = 16;
		int row, word;

		__device__ Fragment() : row(threadIdx.x % 32 / 4), word(threadIdx.x % 4) {}

		__device__ int Near(int step) const { return step * DEPTH / 2 + word; }

		__device__ int Far(int step) const { return Near(step) + 4; }

		__device__ int Column() const { return 2 * word; }

		template <typename T>
		__device__ static void MultiplyAdd(float (&sum)[4], const uint32_t (&left)[4], const uint32_t (&right)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
			if constexpr (std::is_same_v<T, __half>)
				asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
							 : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
							 : "r"(left[0]), "r"(left[1]), "r"(left[2]), "r"(left[3]), "r"(right[0]), "r"(right[1]));
			else
				asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
							 : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
							 : "r"(left[0]), "r"(left[1]), "r"(left[2]), "r"(left[3]), "r"(right[0]), "r"(right[1]));
#endif
		}
	};

	/** The 32-bit words per row that keep the eight rows a warp reads together in different shared memory banks. */
	__host__ __device__ constexpr int BankedWords(int channels) {
		const int words = (channels + 1) / 2;
		return words + (12 - words % 8) % 8;
	}
}
