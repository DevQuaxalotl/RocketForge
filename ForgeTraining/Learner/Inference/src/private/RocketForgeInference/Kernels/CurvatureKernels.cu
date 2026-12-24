#include "CurvatureKernels.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <math_constants.h>

namespace {
	constexpr int WARP = 32, WARPS_PER_BLOCK = 4, THREADS = WARP * WARPS_PER_BLOCK;

	__device__ float WarpSum(float value) {
#pragma unroll
		for (int offset = WARP / 2; offset; offset /= 2)
			value += __shfl_xor_sync(0xffffffffu, value, offset);
		return value;
	}

	int BlocksFor(int64_t warps) {
		return static_cast<int>((warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
	}

	/** One warp owns a group of rows and keeps their sums for the scale in shared memory. */
	__global__ void Norm(RocketForge::NormCurvature norm, int64_t groups, int64_t rowsPerGroup) {
		extern __shared__ float blockSums[];
		const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP, width = norm.width;
		const int64_t group = int64_t(blockIdx.x) * WARPS_PER_BLOCK + warp;
		if (group >= groups)
			return;

		// Rounding up the rows per group can leave the last groups empty. They still write their zero sums.
		const int64_t firstRow = group * rowsPerGroup;
		const int64_t lastRow = firstRow + rowsPerGroup < norm.rows ? firstRow + rowsPerGroup : norm.rows;

		float* sums = blockSums + warp * width;

		if (norm.scale) {
			for (int channel = lane; channel < width; channel += WARP)
				sums[channel] = 0.f;
		}

		for (int64_t row = firstRow; row < lastRow; ++row) {
			const float* input = norm.input + row * width;
			const float* outputGrad = norm.outputGrad + row * width;
			const float* cotangent = norm.cotangent + row * width;
			const auto upstream = [&](int channel) { return outputGrad[channel] * (norm.scale ? norm.scale[channel] : 1.f); };

			float inputMean = 0.f, upstreamMean = 0.f, cotangentMean = 0.f;

			for (int channel = lane; channel < width; channel += WARP) {
				inputMean += input[channel];
				upstreamMean += upstream(channel);
				cotangentMean += cotangent[channel];
			}

			inputMean = WarpSum(inputMean) / width;
			upstreamMean = WarpSum(upstreamMean) / width;
			cotangentMean = WarpSum(cotangentMean) / width;

			// The deviation's products come first, because the deviation divides them.
			float variance = 0.f, upstreamDot = 0.f, cotangentDot = 0.f;

			for (int channel = lane; channel < width; channel += WARP) {
				const float centered = input[channel] - inputMean;
				variance += centered * centered;
				upstreamDot += centered * upstream(channel);
				cotangentDot += centered * cotangent[channel];
			}

			const float inverse = 1.f / sqrtf(WarpSum(variance) / width + norm.epsilon);

			// How the output gradient moves along the normalized row, and the rate of change of the row's deviation.
			const float along = WarpSum(upstreamDot) * inverse / width, deviationRate = WarpSum(cotangentDot) * inverse / width;
			const auto normalized = [&](int channel) { return (input[channel] - inputMean) * inverse; };
			const auto normalizedRate = [&](int channel) {
				return (cotangent[channel] - cotangentMean - normalized(channel) * deviationRate) * inverse;
			};

			float alongRate = 0.f;
			for (int channel = lane; channel < width; channel += WARP)
				alongRate += upstream(channel) * normalizedRate(channel);
			alongRate = WarpSum(alongRate) / width;

			for (int channel = lane; channel < width; channel += WARP) {
				const float value = normalized(channel), rate = normalizedRate(channel);
				const float gradient = (upstream(channel) - upstreamMean - value * along) * inverse;
				norm.inputGrad[row * width + channel] = -(rate * along + value * alongRate + gradient * deviationRate) * inverse;
				norm.outputGradGrad[row * width + channel] = norm.scale ? rate * norm.scale[channel] : rate;
				if (norm.scale)
					sums[channel] += outputGrad[channel] * rate;
			}
		}

		if (norm.scale) {
			for (int channel = lane; channel < width; channel += WARP)
				norm.scalePartials[group * width + channel] = sums[channel];
		}
	}

	__global__ void Gate(RocketForge::GateCurvature gate) {
		const int64_t count = gate.rows * gate.width;

		for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < count; index += int64_t(gridDim.x) * blockDim.x) {
			const int64_t row = index / gate.width, gateIndex = index + row * gate.width, valueIndex = gateIndex + gate.width;
			const float input = gate.input[gateIndex], value = gate.input[valueIndex], upstream = gate.outputGrad[index];
			const float gateRate = gate.cotangent[gateIndex], valueRate = gate.cotangent[valueIndex];

			// SiLU and its first two derivatives.
			const float sigmoid = 1.f / (1.f + expf(-input)), rest = 1.f - sigmoid;
			const float activation = input * sigmoid, slope = sigmoid * (1.f + input * rest);
			const float bend = sigmoid * rest * (2.f + input * (rest - sigmoid));

			gate.outputGradGrad[index] = gateRate * slope * value + activation * valueRate;
			gate.inputGrad[gateIndex] = upstream * (gateRate * bend * value + slope * valueRate);
			gate.inputGrad[valueIndex] = upstream * gateRate * slope;
		}
	}

	/** What a warp keeps for each token that its head reads. */
	struct TokenScore {
		// The attention weight, the output gradient's product with the value, and their rates of change.
		float weight, weightRate, match, matchRate;
	};

	/** One warp owns one head of one row. */
	__global__ void Read(RocketForge::ReadCurvature read) {
		extern __shared__ TokenScore blockScores[];
		const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP, width = read.headWidth, tokens = read.tokens;
		const int64_t head = int64_t(blockIdx.x) * WARPS_PER_BLOCK + warp;
		if (head >= read.rows * read.heads)
			return;

		TokenScore* scores = blockScores + warp * tokens;
		const int64_t row = head / read.heads, valueOffset = int64_t(read.heads) * width, tokenStride = 2 * valueOffset;
		const int64_t firstKey = row * tokens * tokenStride + head % read.heads * width;
		const bool* present = read.present + row * read.presentStride;
		const float* query = read.query + head * width;
		const float* outputGrad = read.outputGrad + head * width;
		const float* queryRate = read.queryCotangent ? read.queryCotangent + head * width : nullptr;
		const float scale = 1.f / sqrtf(float(width));
		float highest = -CUDART_INF_F;

		// Each token's score, before the softmax turns it into a weight, and its rate of change.
		for (int token = 0; token < tokens; ++token) {
			if (!present[token])
				continue;

			const float* key = read.keyValue + firstKey + token * tokenStride;
			const float* keyRate = read.keyValueCotangent ? read.keyValueCotangent + firstKey + token * tokenStride : nullptr;
			float score = 0.f, scoreRate = 0.f, match = 0.f, matchRate = 0.f;

			for (int channel = lane; channel < width; channel += WARP) {
				score += query[channel] * key[channel];
				match += outputGrad[channel] * key[valueOffset + channel];
				if (queryRate)
					scoreRate += queryRate[channel] * key[channel];

				if (keyRate) {
					scoreRate += query[channel] * keyRate[channel];
					matchRate += outputGrad[channel] * keyRate[valueOffset + channel];
				}
			}

			score = WarpSum(score) * scale;
			scoreRate = WarpSum(scoreRate) * scale;
			match = WarpSum(match);
			matchRate = WarpSum(matchRate);
			highest = fmaxf(highest, score);
			if (lane == 0)
				scores[token] = {score, scoreRate, match, matchRate};
		}

		__syncwarp();

		// Every lane sums the same scalars, which needs no exchange between them.
		float total = 0.f, meanScoreRate = 0.f, meanMatch = 0.f, meanMatchRate = 0.f;

		for (int token = 0; token < tokens; ++token) {
			if (!present[token])
				continue;
			const float weight = expf(scores[token].weight - highest);
			total += weight;
			meanScoreRate += weight * scores[token].weightRate;
			meanMatch += weight * scores[token].match;
		}

		// A row without tokens writes only zeros, so nothing divides by its empty total.
		meanScoreRate /= total;
		meanMatch /= total;

		for (int token = 0; token < tokens; ++token) {
			if (!present[token])
				continue;
			const float weight = expf(scores[token].weight - highest) / total;
			meanMatchRate += weight * ((scores[token].weightRate - meanScoreRate) * scores[token].match + scores[token].matchRate);
		}

		__syncwarp();

		for (int token = lane; token < tokens; token += WARP) {
			if (!present[token])
				continue;
			TokenScore& score = scores[token];
			score.weight = expf(score.weight - highest) / total;
			score.weightRate = score.weight * (score.weightRate - meanScoreRate);
		}

		__syncwarp();

		for (int channel = lane; channel < width; channel += WARP) {
			float outputRate = 0.f, queryGrad = 0.f;

			for (int token = 0; token < tokens; ++token) {
				const int64_t keyIndex = firstKey + token * tokenStride + channel, valueIndex = keyIndex + valueOffset;

				if (!present[token]) {
					read.keyValueGrad[keyIndex] = 0.f;
					read.keyValueGrad[valueIndex] = 0.f;
					continue;
				}

				const TokenScore score = scores[token];
				const float scoreGrad = scale * score.weight * (score.match - meanMatch);
				const float scoreGradRate =
					scale * (score.weightRate * (score.match - meanMatch) + score.weight * (score.matchRate - meanMatchRate));
				outputRate += score.weightRate * read.keyValue[valueIndex];
				queryGrad += scoreGradRate * read.keyValue[keyIndex];
				float keyGrad = scoreGradRate * query[channel];
				if (queryRate)
					keyGrad += scoreGrad * queryRate[channel];

				if (read.keyValueCotangent) {
					outputRate += score.weight * read.keyValueCotangent[valueIndex];
					queryGrad += scoreGrad * read.keyValueCotangent[keyIndex];
				}

				read.keyValueGrad[keyIndex] = keyGrad;
				read.keyValueGrad[valueIndex] = score.weightRate * outputGrad[channel];
			}

			read.outputGradGrad[head * width + channel] = outputRate;
			read.queryGrad[head * width + channel] = queryGrad;
		}
	}
}

cudaError_t RocketForge::CurvatureKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, Norm);
}

int RocketForge::NormCurvatureGroups(int64_t rows) {
	// Enough warps to fill a large GPU, with few enough sums that adding them up stays cheap.
	constexpr int64_t MAX_GROUPS = 4096, MIN_ROWS_PER_GROUP = 2;
	const int64_t needed = (rows + MIN_ROWS_PER_GROUP - 1) / MIN_ROWS_PER_GROUP;
	return static_cast<int>(needed < MAX_GROUPS ? needed : MAX_GROUPS);
}

void RocketForge::LaunchNormCurvature(const NormCurvature& norm, cudaStream_t stream) {
	const int64_t groups = norm.scale ? NormCurvatureGroups(norm.rows) : norm.rows, rowsPerGroup = (norm.rows + groups - 1) / groups;
	const size_t sharedBytes = norm.scale ? sizeof(float) * WARPS_PER_BLOCK * norm.width : 0;
	Norm<<<BlocksFor(groups), THREADS, sharedBytes, stream>>>(norm, groups, rowsPerGroup);
}

void RocketForge::LaunchGateCurvature(const GateCurvature& gate, cudaStream_t stream) {
	constexpr int64_t MAX_BLOCKS = 4096;
	const int64_t needed = (gate.rows * gate.width + THREADS - 1) / THREADS;
	Gate<<<static_cast<int>(needed < MAX_BLOCKS ? needed : MAX_BLOCKS), THREADS, 0, stream>>>(gate);
}

void RocketForge::LaunchReadCurvature(const ReadCurvature& read, cudaStream_t stream) {
	const size_t sharedBytes = sizeof(TokenScore) * WARPS_PER_BLOCK * read.tokens;
	Read<<<BlocksFor(read.rows * read.heads), THREADS, sharedBytes, stream>>>(read);
}
