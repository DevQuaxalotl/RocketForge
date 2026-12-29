#include <gtest/gtest.h>

#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/Training/PolicyObjective.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <vector>

using namespace RocketForge;

namespace {
	constexpr int SEED = 3;

	/** A buffer of rows whose state is the row's index, so a batch's states name its rows. */
	ExperienceBuffer MakeBuffer(int64_t rows) {
		ExperienceBuffer experience(SEED, torch::Device(torch::kCPU));
		experience.data.states = torch::arange(rows, torch::kFloat32).unsqueeze(1);
		experience.data.actions = torch::zeros({ rows }, torch::kInt64);
		experience.data.logProbs = torch::zeros({ rows });
		experience.data.targetValues = torch::zeros({ rows });
		experience.data.actionMasks = torch::ones({ rows, 3 }, torch::kUInt8);
		experience.data.advantages = torch::zeros({ rows });
		return experience;
	}

	std::vector<int64_t> RowsOf(const ExperienceTensors& batch) {
		const torch::Tensor rows = batch.states.squeeze(1).to(torch::kInt64).contiguous();
		return std::vector<int64_t>(rows.data_ptr<int64_t>(), rows.data_ptr<int64_t>() + rows.numel());
	}
}

TEST(ExperienceBuffer, AllValidRowsKeepTodaysShuffle) {
	ExperienceBuffer experience = MakeBuffer(100);
	const std::vector<ExperienceTensors> batches = experience.GetPackedBatches(25, 1);
	ASSERT_EQ(batches.size(), 4u);

	std::vector<int64_t> expected(100);
	std::iota(expected.begin(), expected.end(), int64_t{ 0 });
	std::default_random_engine rng(SEED);
	std::shuffle(expected.begin(), expected.end(), rng);

	std::vector<int64_t> packed;
	for (const ExperienceTensors& batch : batches) {
		EXPECT_EQ(batch.validRows, 25);
		EXPECT_TRUE(torch::equal(batch.valid, torch::ones({ 25 })));
		EXPECT_EQ(batch.validCount.item<float>(), 25.f);
		const std::vector<int64_t> rows = RowsOf(batch);
		packed.insert(packed.end(), rows.begin(), rows.end());
	}
	EXPECT_EQ(packed, expected);
}

TEST(ExperienceBuffer, InvalidRowsAreNeverPacked) {
	ExperienceBuffer experience = MakeBuffer(100);
	experience.data.valid = (torch::arange(100) % 2).to(torch::kFloat32);

	std::multiset<int64_t> validRows;
	for (const ExperienceTensors& batch : experience.GetPackedBatches(16, 1)) {
		const std::vector<int64_t> rows = RowsOf(batch);
		for (size_t i = 0; i < rows.size(); i++) {
			if (batch.valid[(int64_t)i].item<float>() > 0)
				validRows.insert(rows[i]);
		}
	}

	std::multiset<int64_t> oddRows;
	for (int64_t row = 1; row < 100; row += 2)
		oddRows.insert(row);
	EXPECT_EQ(validRows, oddRows);
}

TEST(ExperienceBuffer, RowsLeftOutTrainAsIfTheyWereNeverCollected) {
	constexpr int64_t ROWS = 12, BATCH_ROWS = 3, CHUNK_ROWS = 2;
	const torch::Tensor collectedForLearner = torch::tensor({1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0}, torch::kFloat32);

	// One flag per row that would otherwise train, and the physical rows that leaves.
	struct Case {
		const char* name;
		bool gridHasOtherRows;
		std::vector<int> trains;
		std::vector<int64_t> keptRows;
	};

	const Case cases[] = {
		{"every row is the learner's", false, {0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1}, {1, 4, 5, 7, 10, 11}},
		{"some rows aren't the learner's", true, {1, 0, 1, 0, 1, 1, 0, 1}, {0, 3, 6, 7, 10}},
	};

	for (const Case& test : cases) {
		SCOPED_TRACE(test.name);
		ExperienceBuffer experience = MakeBuffer(ROWS);

		if (test.gridHasOtherRows) {
			experience.data.valid = collectedForLearner.clone();
			experience.validRowIndices = experience.data.valid.nonzero().flatten();
		}

		experience.TrainOnly(torch::tensor(test.trains).to(torch::kBool));
		EXPECT_TRUE(experience.data.valid.nonzero().flatten().equal(torch::tensor(test.keptRows)));

		// The same rows alone in a buffer, which shuffles them in the same order.
		ExperienceBuffer alone = MakeBuffer(ROWS);
		alone.data = alone._GetSamples(torch::tensor(test.keptRows));

		const std::vector<ExperienceTensors> batches = experience.GetPackedBatches(BATCH_ROWS, CHUNK_ROWS);
		const std::vector<ExperienceTensors> expected = alone.GetPackedBatches(BATCH_ROWS, CHUNK_ROWS);
		ASSERT_EQ(batches.size(), expected.size());

		for (size_t index = 0; index < batches.size(); ++index) {
			EXPECT_EQ(RowsOf(batches[index]), RowsOf(expected[index]));
			EXPECT_TRUE(batches[index].valid.equal(expected[index].valid));
			EXPECT_EQ(batches[index].validRows, expected[index].validRows);
		}
	}
}

TEST(ExperienceBuffer, RowsSplitEvenlyIntoBatches) {
	// 103 rows at a batch size of 25 make 4 batches of 26, 26, 26 and 25 rows, not 4 of 25 and a batch of 3.
	ExperienceBuffer experience = MakeBuffer(103);
	const std::vector<ExperienceTensors> batches = experience.GetPackedBatches(25, 1);
	ASSERT_EQ(batches.size(), 4u);

	const int64_t validRows[] = { 26, 26, 26, 25 };
	std::set<int64_t> packed;
	for (size_t index = 0; index < batches.size(); index++) {
		SCOPED_TRACE(index);
		EXPECT_EQ(batches[index].states.size(0), 26);
		EXPECT_EQ(batches[index].validRows, validRows[index]);
		EXPECT_EQ(batches[index].validCount.item<float>(), (float)validRows[index]);
		EXPECT_EQ(batches[index].valid.sum().item<float>(), (float)validRows[index]);
		const std::vector<int64_t> rows = RowsOf(batches[index]);
		packed.insert(rows.begin(), rows.begin() + validRows[index]);
	}
	EXPECT_EQ(packed.size(), 103u);
}

TEST(ExperienceBuffer, PaddingUsesALearnerControlledRow) {
	ExperienceBuffer experience = MakeBuffer(8);
	experience.data.valid = torch::tensor({0.f, 1.f, 1.f, 0.f, 1.f, 0.f, 1.f, 1.f});
	experience.validRowIndices = experience.data.valid.nonzero().flatten();
	experience.data.actionMasks[0].zero_();

	const auto batches = experience.GetPackedBatches(5, 3);
	ASSERT_EQ(batches.size(), 1u);
	const auto& batch = batches.front();

	ASSERT_EQ(batch.validRows, 5);
	ASSERT_EQ(batch.states.size(0), 6);
	EXPECT_EQ(batch.valid[5].item<float>(), 0.f);
	EXPECT_EQ(batch.states[5].item<float>(), 1.f);
	EXPECT_TRUE(batch.actionMasks[5].any().item<bool>());
}

TEST(ExperienceBuffer, SmallOvershootStaysOneBatch) {
	// Fixed-T collection rounds T up, so an iteration often holds a few rows more than its batch size.
	ExperienceBuffer experience = MakeBuffer(102);
	const std::vector<ExperienceTensors> batches = experience.GetPackedBatches(100, 1);
	ASSERT_EQ(batches.size(), 1u);
	EXPECT_EQ(batches[0].validRows, 102);
	EXPECT_EQ(batches[0].states.size(0), 102);
}

TEST(ExperienceBuffer, BatchesSplitIntoEvenChunks) {
	// 103 rows at a batch of 100 and chunks of at most 25 run as 5 chunks of 21 rows, 2 of them padding, not 5 chunks of 25.
	ExperienceBuffer experience = MakeBuffer(103);
	const std::vector<ExperienceTensors> batches = experience.GetPackedBatches(100, 25);
	ASSERT_EQ(batches.size(), 1u);
	EXPECT_EQ(batches[0].chunkRows, 21);
	EXPECT_EQ(batches[0].states.size(0), 105);
	EXPECT_EQ(batches[0].paddedRows, 105);
	EXPECT_EQ(batches[0].validRows, 103);
	EXPECT_TRUE(torch::equal(batches[0].valid, torch::cat({ torch::ones({ 103 }), torch::zeros({ 2 }) })));
}

TEST(ExperienceBuffer, EveryBatchHasTheSameChunks) {
	ExperienceBuffer experience = MakeBuffer(60);
	experience.data.valid = torch::ones({ 60 });
	experience.data.valid.slice(0, 55).zero_();

	// 55 valid rows at a batch size of 25 make batches of 28 and 27; chunks of at most 20 make each 2 chunks of 14.
	const std::vector<ExperienceTensors> batches = experience.GetPackedBatches(25, 20);
	ASSERT_EQ(batches.size(), 2u);
	for (const ExperienceTensors& batch : batches) {
		EXPECT_EQ(batch.chunkRows, 14);
		EXPECT_EQ(batch.states.size(0), 28);
	}
	EXPECT_EQ(batches[0].validRows, 28);
	EXPECT_EQ(batches[1].validRows, 27);
	EXPECT_EQ(batches[1].validCount.item<float>(), 27.f);
	EXPECT_TRUE(torch::equal(batches[1].valid, torch::cat({ torch::ones({ 27 }), torch::zeros({ 1 }) })));

	// With no chunk limit, each batch is one chunk of the largest batch's rows.
	ExperienceBuffer whole = MakeBuffer(60);
	whole.data.valid = experience.data.valid;
	const std::vector<ExperienceTensors> wholeBatches = whole.GetPackedBatches(25, std::numeric_limits<int64_t>::max());
	ASSERT_EQ(wholeBatches.size(), 2u);
	EXPECT_EQ(wholeBatches[0].chunkRows, 28);
	EXPECT_EQ(wholeBatches[1].states.size(0), 28);
	EXPECT_EQ(wholeBatches[1].validRows, 27);
}

TEST(ExperienceBuffer, RolloutsAFewHundredRowsApartShareOneChunkLayout) {
	// Fixed-T collection overshoots a 250k target by a varying few hundred rows; a new layout recaptures the training graphs.
	constexpr int64_t BATCH_SIZE = 250000;
	constexpr int64_t MAX_CHUNK_ROWS = BATCH_SIZE / 5;
	const int64_t validRowCounts[] = {250166, 250506, 250300};
	const int64_t rows = *std::max_element(std::begin(validRowCounts), std::end(validRowCounts));
	ExperienceBuffer experience = MakeBuffer(rows);

	int64_t firstChunkRows = 0, firstPaddedRows = 0;
	for (int64_t validRows : validRowCounts) {
		SCOPED_TRACE(validRows);
		const torch::Tensor valid = (torch::arange(rows) < validRows).to(torch::kFloat32);
		experience.data.valid = valid;
		const std::vector<ExperienceTensors> batches = experience.GetPackedBatches(BATCH_SIZE, MAX_CHUNK_ROWS);
		ASSERT_EQ(batches.size(), 1u);
		const ExperienceTensors& batch = batches[0];
		EXPECT_EQ(batch.validRows, validRows);
		EXPECT_EQ(batch.valid.sum().item<float>(), (float)validRows);
		EXPECT_LE(batch.chunkRows, MAX_CHUNK_ROWS);
		EXPECT_EQ(batch.states.size(0) % batch.chunkRows, 0);

		// The layout comes from the coarse step, not from the previous shuffle: a fresh buffer packs the same way.
		ExperienceBuffer fresh = MakeBuffer(rows);
		fresh.data.valid = valid;
		EXPECT_EQ(fresh.GetPackedBatches(BATCH_SIZE, MAX_CHUNK_ROWS)[0].chunkRows, batch.chunkRows);

		if (firstChunkRows == 0) {
			firstChunkRows = batch.chunkRows;
			firstPaddedRows = batch.states.size(0);
		}
		EXPECT_EQ(batch.chunkRows, firstChunkRows);
		EXPECT_EQ(batch.states.size(0), firstPaddedRows);
	}
}

TEST(ExperienceBuffer, ChunkLayoutStaysUntilItWastesTooMuchPadding) {
	constexpr int64_t BATCH_SIZE = 250000;
	constexpr int64_t MAX_CHUNK_ROWS = BATCH_SIZE / 5;
	constexpr int64_t ROWS = 250506;
	ExperienceBuffer experience = MakeBuffer(ROWS);
	auto pack = [&](int64_t validRows) {
		experience.data.valid = (torch::arange(ROWS) < validRows).to(torch::kFloat32);
		const std::vector<ExperienceTensors> batches = experience.GetPackedBatches(BATCH_SIZE, MAX_CHUNK_ROWS);
		EXPECT_EQ(batches.size(), 1u);
		return batches[0].states.size(0) / batches[0].chunkRows;
	};

	// Just over the target needs six chunks; just under fits five, but the six-chunk layout still holds it with little padding.
	EXPECT_EQ(pack(ROWS), 6);
	EXPECT_EQ(pack(BATCH_SIZE - 100), 6);

	// A much smaller rollout would pad a sixth chunk, so it packs afresh.
	EXPECT_EQ(pack(BATCH_SIZE * 4 / 5), 4);
}

TEST(ExperienceBuffer, SplitIntoBatchesPacksEveryRowIntoTheAskedCount) {
	constexpr int64_t ROWS = 43, BATCHES = 8, CHUNK_ROWS = 4;
	ExperienceBuffer experience = MakeBuffer(ROWS);
	const std::vector<ExperienceTensors> batches = experience.SplitIntoBatches(BATCHES, CHUNK_ROWS);
	ASSERT_EQ(batches.size(), BATCHES);

	std::vector<int64_t> packed;

	for (const ExperienceTensors& batch : batches) {
		EXPECT_LE(batch.chunkRows, CHUNK_ROWS);
		const std::vector<int64_t> rows = RowsOf(batch);
		packed.insert(packed.end(), rows.begin(), rows.begin() + batch.validRows);
	}

	std::sort(packed.begin(), packed.end());

	std::vector<int64_t> expected(ROWS);
	std::iota(expected.begin(), expected.end(), int64_t{0});
	EXPECT_EQ(packed, expected);
}

TEST(ExperienceBuffer, SplitIntoBatchesNeverMakesAnEmptyBatch) {
	constexpr int64_t ROWS = 3, BATCHES = 8, CHUNK_ROWS = 4;
	ExperienceBuffer experience = MakeBuffer(ROWS);
	const std::vector<ExperienceTensors> batches = experience.SplitIntoBatches(BATCHES, CHUNK_ROWS);
	ASSERT_EQ(batches.size(), ROWS);

	for (const ExperienceTensors& batch : batches)
		EXPECT_EQ(batch.validRows, 1);
}

TEST(ExperienceBuffer, ShortRolloutIsOneBatch) {
	ExperienceBuffer experience = MakeBuffer(100);
	const std::vector<ExperienceTensors> batches = experience.GetPackedBatches(256, 1);
	ASSERT_EQ(batches.size(), 1u);

	// Fisher samples each batch's prefix and the critic networks split each batch by offset, so the one batch stays shuffled.
	const torch::Tensor rows = batches[0].states.squeeze(1);
	ASSERT_EQ(rows.size(0), 100);
	EXPECT_EQ(batches[0].validRows, 100);
	EXPECT_TRUE(torch::equal(std::get<0>(rows.sort()), torch::arange(100, torch::kFloat32)));
	EXPECT_FALSE(torch::equal(rows, torch::arange(100, torch::kFloat32)));
}

TEST(ExperienceBuffer, NoValidRowsNoBatches) {
	ExperienceBuffer empty = MakeBuffer(0);
	EXPECT_TRUE(empty.GetPackedBatches(256, 1).empty());

	ExperienceBuffer allInvalid = MakeBuffer(10);
	allInvalid.data.valid = torch::zeros({ 10 });
	EXPECT_TRUE(allInvalid.GetPackedBatches(4, 1).empty());
}

TEST(PolicyObjective, ValidMeanMatchesTheValidRowsMean) {
	torch::manual_seed(5);
	const torch::Tensor terms = torch::randn({ 40 });
	const torch::Tensor valid = (torch::rand({ 40 }) > 0.3).to(torch::kFloat32);
	const torch::Tensor validCount = valid.sum().clamp_min(1);

	const torch::Tensor expected = terms.masked_select(valid > 0).mean();
	EXPECT_NEAR(ValidMean(terms, valid, validCount).item<float>(), expected.item<float>(), 1e-6);

	// A microbatch's share of the batch mean uses the whole batch's count, so the shares add up to the mean.
	const torch::Tensor first = ValidMean(terms.slice(0, 0, 16), valid.slice(0, 0, 16), validCount);
	const torch::Tensor second = ValidMean(terms.slice(0, 16), valid.slice(0, 16), validCount);
	EXPECT_NEAR((first + second).item<float>(), expected.item<float>(), 1e-6);
}
