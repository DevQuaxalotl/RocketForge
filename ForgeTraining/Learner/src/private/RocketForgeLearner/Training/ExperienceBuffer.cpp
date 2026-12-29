#include "ExperienceBuffer.h"

#include <algorithm>
#include <bit>

using namespace torch;

RocketForge::ExperienceBuffer::ExperienceBuffer(int seed, torch::Device device) : seed(seed), device(device), rng(seed) {
}

namespace {
	/** Every per-row field, which a gather or a narrow takes together. */
	constexpr torch::Tensor RocketForge::ExperienceTensors::* ROW_FIELDS[] = {
		&RocketForge::ExperienceTensors::states,
		&RocketForge::ExperienceTensors::actions,
		&RocketForge::ExperienceTensors::logProbs,
		&RocketForge::ExperienceTensors::reachGoals,
		&RocketForge::ExperienceTensors::reachBallMoved,
		&RocketForge::ExperienceTensors::reachValid,
		&RocketForge::ExperienceTensors::goalTargets,
		&RocketForge::ExperienceTensors::targetValues,
		&RocketForge::ExperienceTensors::actionMasks,
		&RocketForge::ExperienceTensors::criticLossWeights,
		&RocketForge::ExperienceTensors::arenaIndices,
		&RocketForge::ExperienceTensors::sourceRows,
		&RocketForge::ExperienceTensors::advantages,
		&RocketForge::ExperienceTensors::silWeights,
		&RocketForge::ExperienceTensors::entropyCoefficients,
		&RocketForge::ExperienceTensors::scoringReturns,
		&RocketForge::ExperienceTensors::valid,
	};
}

RocketForge::ExperienceTensors RocketForge::ExperienceTensors::ValidPrefix() const {
	ExperienceTensors result;
	for (auto field : ROW_FIELDS) {
		if ((this->*field).defined())
			result.*field = (this->*field).narrow(0, 0, validRows);
	}

	for (const torch::Tensor& column : addOnColumns)
		result.addOnColumns.push_back(column.narrow(0, 0, validRows));

	result.validCount = validCount;
	result.validRows = result.paddedRows = validRows;
	return result;
}

RocketForge::ExperienceTensors RocketForge::ExperienceBuffer::_GetSamples(const Tensor& indices) const {
	ExperienceTensors result;
	for (auto field : ROW_FIELDS) {
		const Tensor& source = data.*field;
		if (source.defined())
			result.*field = source.index_select(0, indices);
	}

	for (const Tensor& column : data.addOnColumns)
		result.addOnColumns.push_back(column.index_select(0, indices));

	return result;
}

void RocketForge::ExperienceBuffer::TrainOnly(const Tensor& trains) {
	RG_ASSERT(trains.size(0) == (validRowIndices.defined() ? validRowIndices.size(0) : data.states.size(0)));
	const Tensor kept = trains.nonzero().flatten();
	validRowIndices = validRowIndices.defined() ? validRowIndices.index_select(0, kept) : kept;

	const torch::Device dataDevice = data.states.device();
	data.valid = torch::zeros({data.states.size(0)}, torch::TensorOptions(torch::kFloat32).device(dataDevice));
	data.valid.index_fill_(0, validRowIndices.to(dataDevice), 1);
}

std::vector<int64_t> RocketForge::ExperienceBuffer::TrainingRows() const {
	std::vector<int64_t> indices;
	if (data.valid.defined()) {
		const Tensor validIndices = validRowIndices.defined() ? validRowIndices : data.valid.nonzero().flatten().cpu();
		indices.assign(validIndices.data_ptr<int64_t>(), validIndices.data_ptr<int64_t>() + validIndices.numel());
	} else if (data.states.defined()) {
		indices.resize((size_t)data.states.size(0));
		std::iota(indices.begin(), indices.end(), int64_t{ 0 });
	}

	return indices;
}

std::vector<RocketForge::ExperienceTensors> RocketForge::ExperienceBuffer::GetPackedBatches(int64_t batchSize, int64_t maxChunkRows) {
	RG_ASSERT(batchSize > 0 && maxChunkRows > 0);

	std::vector<int64_t> rows = TrainingRows();
	if (rows.empty())
		return {};

	// The whole number of batches nearest to batchSize rows each.
	// Fixed-T collection overshoots its target by up to a row per column, which must not become a batch of its own.
	const int64_t batchCount = std::max<int64_t>(1, ((int64_t)rows.size() + batchSize / 2) / batchSize);

	return PackBatches(std::move(rows), batchCount, maxChunkRows);
}

std::vector<RocketForge::ExperienceTensors> RocketForge::ExperienceBuffer::SplitIntoBatches(int64_t batchCount, int64_t maxChunkRows) {
	RG_ASSERT(batchCount > 0 && maxChunkRows > 0);

	std::vector<int64_t> rows = TrainingRows();
	if (rows.empty())
		return {};

	batchCount = std::min(batchCount, (int64_t)rows.size());

	return PackBatches(std::move(rows), batchCount, maxChunkRows);
}

std::vector<RocketForge::ExperienceTensors> RocketForge::ExperienceBuffer::PackBatches(
	std::vector<int64_t> indices,
	int64_t batchCount,
	int64_t maxChunkRows
) {
	RG_NO_GRAD;

	// Padding must use a learner row so the repeated action is legal under its mask.
	const int64_t paddingRow = indices.front();
	std::shuffle(indices.begin(), indices.end(), rng);

	// The rows split as evenly as they allow.
	const int64_t validRows = (int64_t)indices.size();
	const int64_t smallBatchRows = validRows / batchCount;
	const int64_t largeBatches = validRows % batchCount;
	const int64_t largestBatchRows = smallBatchRows + (largeBatches > 0 ? 1 : 0);

	// Every batch runs as the same number of equal chunks, the fewest that fit in maxChunkRows.
	// The chunk rounds up to a power-of-two step near 1/64 of it, so rollouts that differ by a few rows share a layout.
	int64_t chunkCount = largestBatchRows / maxChunkRows + (largestBatchRows % maxChunkRows != 0 ? 1 : 0);
	const int64_t neededChunkRows = largestBatchRows / chunkCount + (largestBatchRows % chunkCount != 0 ? 1 : 0);
	const int64_t chunkStep = std::bit_floor((uint64_t)std::max<int64_t>(1, neededChunkRows / 64));
	int64_t chunkRows = std::min(maxChunkRows, (neededChunkRows + chunkStep - 1) / chunkStep * chunkStep);

	// A layout change recaptures the update, so the last layout stays while it holds every row for at most 1/32 more padding.
	const int64_t lastPaddedRows = _chunkCount * _chunkRows;
	const int64_t freshPaddedRows = chunkCount * chunkRows;

	if (_chunkRows <= maxChunkRows && lastPaddedRows >= largestBatchRows && lastPaddedRows <= freshPaddedRows + freshPaddedRows / 32) {
		chunkCount = _chunkCount;
		chunkRows = _chunkRows;
	}

	_chunkCount = chunkCount;
	_chunkRows = chunkRows;
	const int64_t paddedRows = chunkCount * chunkRows;

	// Padding gathers a valid row again; its valid of 0 keeps it out of every loss and metric.
	// Packed CPU batches keep views of these indices for the entropy probe, so the tensor must own its storage.
	const Tensor packedIndices = torch::empty({batchCount * paddedRows}, torch::kInt64);
	int64_t* destination = packedIndices.data_ptr<int64_t>();
	int64_t next = 0;
	for (int64_t batchIdx = 0; batchIdx < batchCount; batchIdx++) {
		const int64_t rows = smallBatchRows + (batchIdx < largeBatches ? 1 : 0);
		std::copy_n(indices.data() + next, rows, destination);
		std::fill_n(destination + rows, paddedRows - rows, paddingRow);
		destination += paddedRows;
		next += rows;
	}

	const torch::Device rowDevice = data.states.device();
	const bool nonBlockingTransfer = true;
	const Tensor tIndices = packedIndices.to(rowDevice, nonBlockingTransfer);
	const torch::TensorOptions floatOptions = torch::TensorOptions().dtype(torch::kFloat32).device(rowDevice);

	std::vector<ExperienceTensors> result;
	for (int64_t batchIdx = 0; batchIdx < batchCount; batchIdx++) {
		const int64_t rows = smallBatchRows + (batchIdx < largeBatches ? 1 : 0);
		const Tensor sourceRows = tIndices.narrow(0, batchIdx * paddedRows, paddedRows);
		ExperienceTensors batch = _GetSamples(sourceRows);
		if (data.arenaIndices.defined())
			batch.sourceRows = sourceRows;

		batch.valid = torch::ones({ paddedRows }, floatOptions);
		if (rows < paddedRows)
			batch.valid.slice(0, rows).zero_();
		batch.validCount = torch::scalar_tensor((float)rows, floatOptions);
		batch.validRows = rows;
		batch.chunkRows = chunkRows;
		batch.paddedRows = paddedRows;
		result.push_back(std::move(batch));
	}

	return result;
}
