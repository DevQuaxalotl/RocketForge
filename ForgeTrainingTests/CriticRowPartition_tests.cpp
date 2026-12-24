#include <gtest/gtest.h>

#include <RocketForgeLearner/Critic/Critic.h>

#include <string>
#include <utility>
#include <vector>

using namespace RocketForge;

namespace {
	using Slices = std::vector<std::pair<int64_t, int64_t>>;

	Slices AllSlices(const CriticRowPartition& partition) {
		Slices slices;
		for (int i = 0; i < partition.networks; ++i)
			slices.push_back(partition.Slice(i));
		return slices;
	}
}

TEST(CriticRowPartition, SplitsThePaddedRowsUnlessTheLastMemberLosesTooMany) {
	struct Case {
		std::string label;
		CriticRowPartition partition;
		bool splitsPaddedRows;
		Slices slices;
	};

	// The sizes come from real chunk layouts; 4.5% is about the most padding a layout keeps.
	const Case cases[] = {
		{"one critic trains every row", {1, 100, 105, 0, 105}, false, {{0, 105}}},
		{"unpadded batch splits its valid rows", {2, 64, 64, 0, 64}, false, {{0, 32}, {32, 32}}},
		{"two critics under 1% padding", {2, 250166, 251904, 0, 251904}, true, {{0, 125952}, {125952, 125952}}},
		{"two critics at 4.5% padding keep 95.3%", {2, 262147, 274432, 0, 274432}, true, {{0, 137216}, {137216, 137216}}},
		{"four critics at 4.5% padding would keep 86%",
		 {4, 262147, 274432, 0, 274432},
		 false,
		 {{0, 65536}, {65536, 65537}, {131073, 65537}, {196610, 65537}}},
		{"three critics in a short padded batch would keep 84%", {3, 32, 35, 0, 35}, false, {{0, 10}, {10, 11}, {21, 11}}},
		{"a later chunk holds only its share of the split", {2, 100, 102, 51, 51}, true, {{0, 0}, {0, 51}}},
		{"one valid row trains every member", {2, 1, 64, 0, 64}, false, {{0, 64}, {0, 64}}},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		EXPECT_EQ(testCase.partition.SplitsPaddedRows(), testCase.splitsPaddedRows);
		EXPECT_EQ(AllSlices(testCase.partition), testCase.slices);
	}
}
