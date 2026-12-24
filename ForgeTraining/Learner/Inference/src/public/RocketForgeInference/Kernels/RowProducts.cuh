#pragma once

#include "TensorCore.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

/** Chains of products over a tile of rows, whose weights stream through shared memory and whose outputs can stay in registers. */
namespace {
	// Every operand is read as CHUNK contiguous inner channels, of which each thread takes one pack of eight.
	// That is one 16-byte load for two multiplies, and rows without gaps load at the full shared memory rate.
	constexpr int WARP = 32, CHUNK = 32, CHUNK_PACKS = CHUNK / 8, CHUNK_FRAGMENTS = CHUNK / Fragment::COLUMNS;

	// Seven warps fill the register file of a current GPU core, which then runs one block at a time.
	constexpr int ROW_WARPS = 7, BLOCK_ROWS = ROW_WARPS * Fragment::ROWS;

	/**
	 * The channel that a product computes in its column `slot`.
	 * A thread's outputs in four neighbouring fragments are then eight neighbouring channels,
	 * which is the pack it needs when the outputs become the left operand of the next product.
	 */
	__host__ __device__ constexpr int ChannelOfSlot(int slot) {
		return slot / CHUNK * CHUNK + slot % 8 / 2 * 8 + slot % CHUNK / 8 * 2 + slot % 2;
	}

	/** The block's dynamic shared memory. */
	template <typename Memory>
	__device__ Memory& SharedAs() {
		extern __shared__ uint4 shared[];
		return *reinterpret_cast<Memory*>(shared);
	}

	/** Starts copying a pack to shared memory. */
	__device__ void CopyToShared(uint4* target, const uint4* source) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
		asm volatile(
			"cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(target))),
			"l"(source)
		);
#endif
	}

	__device__ void CommitCopies() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
		asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
	}

	/** Waits until at most PENDING of the thread's committed groups of copies are unfinished. */
	template <int PENDING>
	__device__ void WaitForCopies() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
		asm volatile("cp.async.wait_group %0;\n" ::"n"(PENDING) : "memory");
#endif
	}

	/** The block's threads together copy PACKS packs. */
	template <int PACKS, int THREADS>
	__device__ void CopyBlockToShared(uint4* target, const uint4* source) {
		const int thread = threadIdx.x;
#pragma unroll
		for (int first = 0; first < PACKS; first += THREADS)
			if (first + THREADS <= PACKS || first + thread < PACKS)
				CopyToShared(target + first + thread, source + first + thread);
	}

	/**
	 * One fragment's sums over one chunk.
	 * FP16 products are summed in FP16, which runs at twice the speed of FP32 sums on GeForce cards.
	 * They join the FP32 total after each chunk.
	 */
	template <typename T>
	struct ChunkSum {
		float sums[4] = {};

		__device__ void MultiplyAdd(const uint32_t (&left)[4], const uint32_t (&right)[2]) { Fragment::MultiplyAdd<T>(sums, left, right); }

		__device__ void AddTo(float (&total)[4]) const {
#pragma unroll
			for (int i = 0; i < 4; ++i)
				total[i] += sums[i];
		}
	};

	template <>
	struct ChunkSum<__half> {
		uint32_t pairs[2] = {0, 0};

		__device__ void MultiplyAdd(const uint32_t (&left)[4], const uint32_t (&right)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
			asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
						 : "+r"(pairs[0]), "+r"(pairs[1])
						 : "r"(left[0]), "r"(left[1]), "r"(left[2]), "r"(left[3]), "r"(right[0]), "r"(right[1]));
#endif
		}

		__device__ void AddTo(float (&total)[4]) const {
#pragma unroll
			for (int i = 0; i < 2; ++i) {
				const __half2 pair = *reinterpret_cast<const __half2*>(&pairs[i]);
				total[2 * i] += __low2float(pair);
				total[2 * i + 1] += __high2float(pair);
			}
		}
	};

	/** A thread's share of sixteen rows of a left operand: one pack of row `fragment.row` and one of the row eight below it. */
	struct LeftPacks {
		uint4 upper, lower;

		template <int STEP>
		__device__ void Get(uint32_t (&words)[4]) const {
			words[0] = STEP ? upper.z : upper.x;
			words[1] = STEP ? lower.z : lower.x;
			words[2] = STEP ? upper.w : upper.y;
			words[3] = STEP ? lower.w : lower.y;
		}
	};

	__device__ LeftPacks LoadLeft(const uint4 (*rows)[CHUNK_PACKS], const Fragment& fragment) {
		return {rows[fragment.row][fragment.word], rows[fragment.row + 8][fragment.word]};
	}

	/**
	 * Adds one chunk of COUNT fragments' products.
	 * `sums(f)`, `left(f)` and `right(f)` return a fragment's totals and operands.
	 * INTERLEAVED fragments are in flight together, so that a multiply rarely waits for its operands or for the one it adds to.
	 */
	template <typename T, int COUNT, int INTERLEAVED = 8, typename Sums, typename Left, typename Right>
	__device__ void MultiplyFragments(Sums sums, Left left, Right right) {
#pragma unroll
		for (int first = 0; first < COUNT; first += INTERLEAVED) {
			constexpr int GROUP = INTERLEAVED < COUNT ? INTERLEAVED : COUNT;
			ChunkSum<T> chunk[GROUP];
			LeftPacks lefts[GROUP];
			uint4 rights[GROUP];
#pragma unroll
			for (int f = 0; f < GROUP; ++f) {
				if (first + f < COUNT) {
					lefts[f] = left(first + f);
					rights[f] = right(first + f);
				}
			}
#pragma unroll
			for (int f = 0; f < GROUP; ++f) {
				if (first + f < COUNT) {
					uint32_t near[4];
					lefts[f].Get<0>(near);
					chunk[f].MultiplyAdd(near, {rights[f].x, rights[f].y});
				}
			}
#pragma unroll
			for (int f = 0; f < GROUP; ++f) {
				if (first + f < COUNT) {
					uint32_t far[4];
					lefts[f].Get<1>(far);
					chunk[f].MultiplyAdd(far, {rights[f].z, rights[f].w});
				}
			}
#pragma unroll
			for (int f = 0; f < GROUP; ++f)
				if (first + f < COUNT)
					chunk[f].AddTo(sums(first + f));
		}
	}

	using Totals = float (&)[4];

	/** Adds one chunk of the product of sixteen rows and COUNT * 8 columns. */
	template <typename T, int COUNT>
	__device__ void Project(float (&sums)[COUNT][4], const LeftPacks& left, const uint4 (*columns)[CHUNK_PACKS], const Fragment& fragment) {
		MultiplyFragments<T, COUNT>(
			[&](int f) -> Totals { return sums[f]; },
			[&](int) { return left; },
			[&](int f) { return columns[f * Fragment::COLUMNS + fragment.row][fragment.word]; }
		);
	}

	template <typename T>
	__device__ uint32_t Join(float first, float second) {
		return Pair<T>(T(first), T(second)).word;
	}

	/** Four fragments' outputs, converted to 16 bits, as the left operand of a product over their columns. */
	__device__ LeftPacks LeftFromOutputs(const uint32_t (*fragments)[2]) {
		return {
			make_uint4(fragments[0][0], fragments[1][0], fragments[2][0], fragments[3][0]),
			make_uint4(fragments[0][1], fragments[1][1], fragments[2][1], fragments[3][1])
		};
	}

	/** Keeps the block's weight buffers filled while it multiplies them in order. */
	template <typename Memory, int COLUMNS, int THREADS>
	struct WeightStream {
		static constexpr int AHEAD = Memory::BUFFERS - 1, PACKS = COLUMNS * CHUNK_PACKS;
		Memory& memory;
		const uint4* source;
		int stages, stage = 0;

		__device__ WeightStream(Memory& memory, const void* weights, int stages) :
				memory(memory),
				source(static_cast<const uint4*>(weights)),
				stages(stages) {
#pragma unroll
			for (int ahead = 0; ahead < AHEAD; ++ahead)
				Request(ahead);
		}

		__device__ void Request(int requested) {
			if (requested < stages)
				CopyBlockToShared<PACKS, THREADS>(&memory.weights[requested % Memory::BUFFERS][0][0], source + int64_t(requested) * PACKS);
			CommitCopies();
		}

		/** Returns the next stage's weights. The previous stage's buffer starts to be overwritten. */
		__device__ const uint4 (*Next())[CHUNK_PACKS] {
			WaitForCopies<AHEAD - 1>();
			__syncthreads();
			Request(stage + AHEAD);
			return memory.weights[stage++ % Memory::BUFFERS];
		}
	};

	/** A thread's share of a warp's sixteen rows: the packs at its word of every chunk, in the two rows that it multiplies. */
	template <typename T, int CHUNKS>
	struct Share {
		Pack<T> packs[2][CHUNKS];

		__device__ static int Channel(int chunk, const Fragment& fragment) { return chunk * CHUNK + fragment.word * Pack<T>::SIZE; }

		/** `firstRow` is the warp's first row, and rows that don't exist become zeros. */
		__device__ void Load(const void* matrix, int64_t stride, int64_t firstRow, int64_t rows, const Fragment& fragment) {
#pragma unroll
			for (int half = 0; half < 2; ++half) {
				const int64_t row = firstRow + fragment.row + 8 * half;
#pragma unroll
				for (int chunk = 0; chunk < CHUNKS; ++chunk)
					packs[half][chunk] =
						row < rows ? Pack<T>(static_cast<const T*>(matrix) + row * stride + Channel(chunk, fragment)) : Pack<T>::Zero();
			}
		}

		/** Writes the rows that exist to a [rows, CHUNKS * CHUNK] matrix. */
		__device__ void Store(void* matrix, int64_t firstRow, int64_t rows, const Fragment& fragment) const {
#pragma unroll
			for (int half = 0; half < 2; ++half) {
				const int64_t row = firstRow + fragment.row + 8 * half;
				if (row >= rows)
					break;
#pragma unroll
				for (int chunk = 0; chunk < CHUNKS; ++chunk)
					packs[half][chunk].Store(static_cast<T*>(matrix) + row * CHUNKS * CHUNK + Channel(chunk, fragment));
			}
		}

		template <int ROWS>
		__device__ void ToShared(uint4 (*shared)[ROWS][CHUNK_PACKS], int warpRow, const Fragment& fragment) const {
#pragma unroll
			for (int half = 0; half < 2; ++half)
#pragma unroll
				for (int chunk = 0; chunk < CHUNKS; ++chunk)
					shared[chunk][warpRow + fragment.row + 8 * half][fragment.word] = packs[half][chunk].words;
		}
	};

	/** Sums over the four threads that share a row. */
	__device__ float RowSum(float value) {
		value += __shfl_xor_sync(0xffffffffu, value, 1);
		return value + __shfl_xor_sync(0xffffffffu, value, 2);
	}

	/**
	 * Layer norm statistics of a thread's two rows.
	 * Deviations are measured from the mean, so a large shared offset doesn't cost precision.
	 */
	struct Statistics {
		float mean[2], inverse[2];

		template <typename T, int CHUNKS>
		__device__ Statistics(const Share<T, CHUNKS>& rows, float epsilon) {
			constexpr float WIDTH = CHUNKS * CHUNK;
#pragma unroll
			for (int half = 0; half < 2; ++half) {
				float sum = 0.f, squares = 0.f;
#pragma unroll
				for (int i = 0; i < CHUNKS * 8; ++i)
					sum += float(rows.packs[half][i / 8].channels[i % 8]);
				mean[half] = RowSum(sum) / WIDTH;
#pragma unroll
				for (int i = 0; i < CHUNKS * 8; ++i) {
					const float deviation = float(rows.packs[half][i / 8].channels[i % 8]) - mean[half];
					squares += deviation * deviation;
				}

				inverse[half] = 1.f / sqrtf(RowSum(squares) / WIDTH + epsilon);
			}
		}

		__device__ float Normalize(float value, int half) const { return (value - mean[half]) * inverse[half]; }
	};

	/** The outputs of four neighbouring fragments in one of their two rows, which are neighbouring channels. */
	template <typename T>
	__device__ float ProductOutput(const float (*products)[4], int half, int channel) {
		return products[channel / 2][2 * half + channel % 2];
	}

	/** Calls `run` with width / CHUNK as a compile-time value. The width must be a multiple of CHUNK, up to 256. */
	template <typename Run>
	void ForChunks(int width, Run run) {
		switch (width / CHUNK) {
		case 1:
			return run(std::integral_constant<int, 1>());
		case 2:
			return run(std::integral_constant<int, 2>());
		case 3:
			return run(std::integral_constant<int, 3>());
		case 4:
			return run(std::integral_constant<int, 4>());
		case 5:
			return run(std::integral_constant<int, 5>());
		case 6:
			return run(std::integral_constant<int, 6>());
		case 7:
			return run(std::integral_constant<int, 7>());
		default:
			return run(std::integral_constant<int, 8>());
		}
	}

	/**
	 * Lets a kernel's blocks use a Memory.
	 * They get more than 48 KB of shared memory only when the kernel asks for it, and never more than 99 KB.
	 */
	template <typename Memory, typename Kernel>
	void AllowShared(Kernel kernel) {
		static_assert(sizeof(Memory) <= 99 * 1024);
		cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Memory)));
	}
}
