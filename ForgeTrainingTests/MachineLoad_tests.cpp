#include <gtest/gtest.h>

#include <Utils/MachineLoad.h>

#include <chrono>

using namespace RocketForge;
using namespace std::chrono_literals;

TEST(MachineLoad, WarnsOnlyAboveEachLimit) {
	EXPECT_TRUE(DescribeHighLoad({.cpu = 0.15, .memory = 0.80, .gpu = 0.20, .gpuMemory = 0.30}).empty());
	EXPECT_TRUE(DescribeHighLoad({}).empty());

	const std::vector<std::string> warnings = DescribeHighLoad({.cpu = 0.42, .memory = 0.5, .gpu = 0.91, .gpuMemory = 0.1});
	ASSERT_EQ(warnings.size(), size_t(2));
	EXPECT_NE(warnings[0].find("CPU 42%"), std::string::npos) << warnings[0];
	EXPECT_NE(warnings[1].find("GPU 91%"), std::string::npos) << warnings[1];

	const std::vector<std::string> memoryWarnings = DescribeHighLoad({.memory = 0.81, .gpuMemory = 0.31});
	ASSERT_EQ(memoryWarnings.size(), size_t(2));
	EXPECT_NE(memoryWarnings[0].find("memory 81%"), std::string::npos) << memoryWarnings[0];
	EXPECT_NE(memoryWarnings[1].find("GPU memory 31%"), std::string::npos) << memoryWarnings[1];
}

TEST(MachineLoad, SaysWhenTheGpuWasNotChecked) {
	EXPECT_EQ(FormatMachineLoad({.cpu = 0.04, .memory = 0.41}), "CPU 4%, memory 41%, GPU load wasn't checked");
	EXPECT_EQ(
		FormatMachineLoad({.cpu = 0.04, .memory = 0.41, .gpu = 0.03, .gpuMemory = 0.14}),
		"CPU 4%, GPU 3%, memory 41%, GPU memory 14%"
	);
}

TEST(MachineLoad, ReadsLinuxFiles) {
	// user nice system idle iowait irq softirq steal: 100 more ticks, 75 of them idle or iowait.
	const std::optional<double> cpu = CpuLoadBetween("cpu 100 0 100 800 0 0 0 0", "cpu 120 0 105 870 5 0 0 0");
	ASSERT_TRUE(cpu.has_value());
	EXPECT_NEAR(*cpu, 0.25, 1e-9);

	EXPECT_FALSE(CpuLoadBetween("cpu 1 0 1 8 0 0 0 0", "cpu 1 0 1 8 0 0 0 0").has_value());
	EXPECT_FALSE(CpuLoadBetween("", "cpu 1 0 1 8 0 0 0 0").has_value());

	const std::optional<double> memory = MemoryLoadFrom("MemTotal: 1000 kB\nMemFree: 100 kB\nMemAvailable: 400 kB\n");
	ASSERT_TRUE(memory.has_value());
	EXPECT_NEAR(*memory, 0.6, 1e-9);
	EXPECT_FALSE(MemoryLoadFrom("MemFree: 100 kB\n").has_value());
}

TEST(MachineLoad, MeasuresThisMachine) {
	const MachineLoad load = MeasureMachineLoad(200ms);

	ASSERT_TRUE(load.cpu.has_value());
	EXPECT_GE(*load.cpu, 0);
	EXPECT_LE(*load.cpu, 1);
	ASSERT_TRUE(load.memory.has_value());
	EXPECT_GT(*load.memory, 0);
	EXPECT_LE(*load.memory, 1);

	if (load.gpu) {
		EXPECT_LE(*load.gpu, 1);
		EXPECT_FALSE(load.gpuName.empty());
		EXPECT_GT(load.gpuMemoryBytes, uint64_t(0));
	}

	// A stop request ends a long measurement early.
	const auto start = std::chrono::steady_clock::now();
	MeasureMachineLoad(60s, [] { return true; });
	EXPECT_LT(std::chrono::steady_clock::now() - start, 10s);
}
