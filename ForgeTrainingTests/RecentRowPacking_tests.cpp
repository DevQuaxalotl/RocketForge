#include <gtest/gtest.h>
#include <RocketForgeLearner/Opponents/RecentRowPacking.h>

#include <vector>

using namespace RocketForge;

TEST(RecentRowPacking, CapacityChangesOnlyWhenTheRowsOutgrowItOrLeaveItMostlyEmpty) {
	struct Case {
		const char* name;
		int64_t busiestSlotRows, maxRows, previousCapacity, expected;
	};

	const std::vector<Case> cases = {
		{"fresh capacity adds the least headroom and rounds up", 10, 1000, 0, 32},
		{"large slots get a sixth as headroom", 120, 1000, 0, 144},
		{"the most possible rows cap it", 3, 4, 0, 4},
		{"a full slot still fits under the cap", 4, 4, 0, 4},
		{"rows that exactly fill the previous capacity keep it", 32, 1000, 32, 32},
		{"one row too many grows it", 33, 1000, 32, 48},
		{"a dip above half keeps it", 65, 1000, 128, 128},
		{"half empty shrinks it", 64, 1000, 128, 80},
		{"a saving below two quanta keeps it", 16, 1000, 48, 48},
		{"a saving of two quanta shrinks it", 8, 1000, 48, 16},
	};

	for (const Case& test : cases) {
		SCOPED_TRACE(test.name);
		EXPECT_EQ(PackedRowCapacity(test.busiestSlotRows, test.maxRows, test.previousCapacity), test.expected);
	}
}

TEST(RecentRowPacking, PacksEachSlotsRowsInAscendingSlotOrderAndPadsWithItsFirstRow) {
	// Slot 31 is the highest a mask can hold, and the slots between the used ones get no slice.
	const std::vector<int64_t> rows = {2, 3, 6, 7, 10, 11};
	const std::vector<int64_t> slots = {31, -1, 1, 1, -1, 31};
	const uint32_t usedSlots = (uint32_t{1} << 31) | (uint32_t{1} << 1);
	const int64_t maxRows = 3;
	const int64_t noPrevious = 0;
	const int64_t untouched = -7;

	std::vector<int64_t> packedRows(3 * maxRows, untouched);
	std::vector<int64_t> positions(rows.size(), untouched);
	ASSERT_EQ(PackRecentRows({rows, slots, usedSlots}, maxRows, noPrevious, packedRows, positions), maxRows);

	EXPECT_EQ(packedRows, (std::vector<int64_t>{6, 7, 6, 2, 11, 2, untouched, untouched, untouched}));
	EXPECT_EQ(positions, (std::vector<int64_t>{3, -1, 0, 1, -1, 4}));
}

TEST(RecentRowPacking, KeepsThePreviousCapacityAsTheSliceLength) {
	const std::vector<int64_t> rows = {0, 1, 2};
	const std::vector<int64_t> slots = {0, 0, 1};
	const uint32_t usedSlots = 0b11;
	const int64_t maxRows = 100;
	const int64_t previousCapacity = 20;

	std::vector<int64_t> packedRows(2 * maxRows);
	std::vector<int64_t> positions(rows.size());
	ASSERT_EQ(PackRecentRows({rows, slots, usedSlots}, maxRows, previousCapacity, packedRows, positions), previousCapacity);
	EXPECT_EQ(positions, (std::vector<int64_t>{0, 1, previousCapacity}));
}
