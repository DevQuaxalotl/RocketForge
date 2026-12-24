#include <gtest/gtest.h>
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>

#include "TestSupport.h"

#include <fstream>
#include <iterator>
#include <optional>
#include <set>

TEST(CheckpointFolders, FindNumberedDirsSkipsNamesThatOverflow) {
    const std::filesystem::path folder = RocketForgeTests::TestTempDir("numbered-dirs-overflow");
    std::filesystem::create_directories(folder / "1200");
    std::filesystem::create_directories(folder / "99999999999999999999999");
    std::filesystem::create_directories(folder / "v1.00_1200");

    EXPECT_EQ(RocketForge::CheckpointFolders::FindNumberedDirs(folder), std::set<int64_t>({1200}));
    EXPECT_FALSE(RocketForge::CheckpointFolders::TryParseFolderNumber("99999999999999999999999").has_value());
    EXPECT_EQ(RocketForge::CheckpointFolders::TryParseFolderNumber("1200"), std::optional<uint64_t>(1200));
}

TEST(CheckpointFolders, CheckpointCriticNetworksPrefersTheRecordedCount) {
    const std::filesystem::path folder = RocketForgeTests::TestTempDir("checkpoint-critic-networks");
    const std::filesystem::path path = folder / "RUNNING_STATS.json";

    // Without running stats, the count comes from the numbered critic files, model or optimizer.
    std::ofstream(folder / "CRITIC2.lt").close();
    std::ofstream(folder / "CRITIC3_OPTIM.lt").close();
    EXPECT_EQ(RocketForge::CheckpointFolders::CheckpointCriticNetworks(folder), 3);

    // Running stats record the count, which takes precedence over the files.
    std::ofstream(path) << R"({"critic_networks":2})";
    EXPECT_EQ(RocketForge::CheckpointFolders::CheckpointCriticNetworks(folder), 2);
    std::ofstream(path) << R"({})";
    EXPECT_EQ(RocketForge::CheckpointFolders::CheckpointCriticNetworks(folder), 1);
}

TEST(CheckpointFolders, MostRecentCheckpointSkipsEmptyFolders) {
    const std::filesystem::path root = RocketForgeTests::TestTempDir("most-recent-skips-empty");
    std::filesystem::create_directories(root / "512");
    std::filesystem::create_directories(root / "256");
    std::ofstream(root / "256" / "RUNNING_STATS.json") << "{}";

    // An empty folder, as an interrupted save left before saves were staged, is never resumed from.
    EXPECT_EQ(RocketForge::CheckpointFolders::GetMostRecentCheckpointIn(root), (root / "256").make_preferred());
    EXPECT_FALSE(RocketForge::CheckpointFolders::HoldsCheckpoint(root / "512"));
}

TEST(CheckpointFolders, PublishReplacesAnExistingCheckpoint) {
    const std::filesystem::path root = RocketForgeTests::TestTempDir("publish-checkpoint");
    const std::filesystem::path checkpoint = root / "256";
    std::filesystem::create_directories(checkpoint);
    std::ofstream(checkpoint / "OLD.lt").close();

    const std::filesystem::path staging = RocketForge::CheckpointFolders::StagingFolderFor(checkpoint);
    std::filesystem::create_directories(staging);
    std::ofstream(staging / "RUNNING_STATS.json") << "{}";

    // The staging folder is invisible to scans until it's published.
    EXPECT_EQ(RocketForge::CheckpointFolders::FindNumberedDirs(root), std::set<int64_t>({256}));

    RocketForge::CheckpointFolders::PublishCheckpoint(staging, checkpoint);
    EXPECT_TRUE(std::filesystem::exists(checkpoint / "RUNNING_STATS.json"));
    EXPECT_FALSE(std::filesystem::exists(checkpoint / "OLD.lt"));
    EXPECT_FALSE(std::filesystem::exists(staging));
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(root), std::filesystem::directory_iterator()), 1);
}

TEST(CheckpointFolders, PruneKeepsCheckpointsOverEmptyFolders) {
    const std::filesystem::path root = RocketForgeTests::TestTempDir("prune-skips-empty");
    RocketForgeTests::MakeCheckpointFolder(root / "100");
    RocketForgeTests::MakeCheckpointFolder(root / "200");
    std::filesystem::create_directories(root / "900");

    // An empty folder never counts as the newest checkpoint, so it can't push real ones out.
    const std::vector<std::filesystem::path> pruned = RocketForge::CheckpointFolders::GetCheckpointFoldersToPrune(root, 1);
    ASSERT_EQ(pruned.size(), 1u);
    EXPECT_EQ(pruned.front(), (root / "100").make_preferred());
}

TEST(CheckpointFolders, CleanUpRestoresACheckpointAPublishMovedAside) {
    const std::filesystem::path root = RocketForgeTests::TestTempDir("clean-up-interrupted");
    const std::filesystem::path checkpoint = root / "256";

    // A publish stopped between its renames: the old copy is aside and the new one still staged.
    RocketForgeTests::MakeCheckpointFolder(root / "256.replaced");
    RocketForgeTests::MakeCheckpointFolder(RocketForge::CheckpointFolders::StagingFolderFor(checkpoint));
    RocketForgeTests::MakeCheckpointFolder(RocketForge::CheckpointFolders::StagingFolderFor(root / "512"));

    RocketForge::CheckpointFolders::CleanUpInterruptedSaves(root);
    EXPECT_TRUE(RocketForge::CheckpointFolders::HoldsCheckpoint(checkpoint));
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(root), std::filesystem::directory_iterator()), 1);
}
