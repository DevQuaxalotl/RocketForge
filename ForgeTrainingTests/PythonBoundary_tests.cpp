#include <gtest/gtest.h>

#include <ForgePython/PythonOutputLog.h>
#include <ForgePython/RenderSender.h>
#include <ForgePython/WandbMetricSink.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <cstdlib>
#include <future>
#include <mutex>
#include <string>

// Runs first: importing the receivers is what starts Python, and the fixture package prints when it is imported.
TEST(PythonBoundary, OutputIsCopiedToTheRunLog) {
	std::string copied;
	std::mutex copiedMutex;
	std::atomic<float> speed{2.f};

	RocketForge::SetPythonOutputLog([&](std::string_view text) {
		std::lock_guard lock(copiedMutex);
		copied += text;
	});

#if FORGE_TEST_PYTHON
	EXPECT_NO_THROW(RocketForge::OpenRenderSender(speed));
	RocketForge::SetPythonOutputLog({});

	std::lock_guard lock(copiedMutex);
	EXPECT_NE(copied.find("fixture stdout line"), std::string::npos) << copied;
	EXPECT_NE(copied.find("fixture stderr line"), std::string::npos) << copied;
	EXPECT_NE(copied.find("fixture line without a terminal"), std::string::npos) << copied;
#else
	RocketForge::SetPythonOutputLog({});
	SUCCEED();
#endif
}

TEST(PythonBoundary, MetricsAndViewerUseOnlyTheirOwnSession) {
	const RocketForge::MetricRun run{"project", "group", "test", {}};
	std::atomic<float> speed{2.f};
#if FORGE_TEST_PYTHON
	// Direct launches must never reach an installed W&B SDK or start the viewer.
	ASSERT_STREQ(std::getenv("PYTHONPATH"), FORGE_PYTHON_FIXTURE);
	ASSERT_STREQ(std::getenv("WANDB_MODE"), "disabled");

	// A failed login on the first worker must release both the receiver and its interrupt hook.
	auto failed = std::async(std::launch::async, [&] {
		return RocketForge::OpenWandbMetricSink({run.project, run.group, "fail-to-start", {}});
	});

	// The helper's failure on the way out must not replace the reason the run didn't start.
	try {
		failed.get();
		ADD_FAILURE() << "The failed login opened a run";
	} catch (const std::runtime_error& error) {
		EXPECT_NE(std::string(error.what()).find("fixture login failure"), std::string::npos) << error.what();
	}

	EXPECT_NO_THROW(RocketForge::OpenRenderSender(speed));

	auto opener = std::async(std::launch::async, [&] { return RocketForge::OpenWandbMetricSink(run); });
	auto sink = opener.get();
	EXPECT_EQ(sink->RunId(), "fixture-run");
	EXPECT_THROW(RocketForge::OpenWandbMetricSink(run), std::runtime_error);

	RocketForge::Report report;
	report["Skill/Rating 1v1"] = 42;
	report["Skill/Next Run Timestep"] = 100;
	report["Progress/Game Hours"] = 12.5;
	report["Debug/Policy Loss Abs"] = 1;
	EXPECT_FALSE(sink->Send(report));
	EXPECT_TRUE(sink->Send(report));
	sink.reset();

	RocketForge::MetricRun resumedRun = run;
	resumedRun.id = "fixture-run";

	// The fixture's resumed run already has everything up to timestep 1000.
	const auto sendProgress = [](RocketForge::MetricSink& target) {
		std::string output;
		std::mutex outputMutex;
		RocketForge::SetPythonOutputLog([&](std::string_view text) {
			std::lock_guard lock(outputMutex);
			output += text;
		});

		for (const int timestep : {900, 1000, 1100}) {
			RocketForge::Report progress;
			progress["Progress/Total Timesteps"] = timestep;
			EXPECT_FALSE(target.Send(progress));
		}

		RocketForge::SetPythonOutputLog({});
		return output;
	};

	// Going back to an older checkpoint must not hide its training until it catches up.
	resumedRun.maxRepeatedTimesteps = 50;
	auto wentBack = RocketForge::OpenWandbMetricSink(resumedRun);
	const std::string sentAll = sendProgress(*wentBack);
	EXPECT_NE(sentAll.find("fixture logged timestep 900"), std::string::npos) << sentAll;
	wentBack.reset();

	// Training that goes back to its last save repeats steps, which must not reach the run a second time.
	resumedRun.maxRepeatedTimesteps = 100;
	auto resumed = RocketForge::OpenWandbMetricSink(resumedRun);
	EXPECT_EQ(resumed->RunId(), "fixture-run");
	EXPECT_FALSE(resumed->Send(report));

	const std::string sent = sendProgress(*resumed);
	EXPECT_NE(sent.find("fixture logged timestep 1100"), std::string::npos) << sent;
	EXPECT_EQ(sent.find("fixture logged"), sent.rfind("fixture logged")) << sent;

	auto viewer = RocketForge::OpenRenderSender(speed);
	EXPECT_THROW(RocketForge::OpenRenderSender(speed), std::runtime_error);
	RLGC::GameState state{};
	state.deltaTime = 0;
	auto& player = state.players.emplace_back();
	player.carId = 11;
	player.team = RocketSim::Team::BLUE;
	player.prevAction.throttle = 1;

	viewer->Send(state, nullptr, "fixture", {0, true});
	EXPECT_EQ(viewer->PollCommands(), (std::vector<std::string>{"pause"}));
	speed.store(0);
	EXPECT_THROW(viewer->Send(state), std::runtime_error);

	// Losing the helper ends the metrics, not training, and the run ID stays for the checkpoint.
	RocketForge::Report helperGone;
	helperGone["Test/Helper Gone"] = 1;
	testing::internal::CaptureStdout();
	EXPECT_FALSE(resumed->Send(helperGone));
	EXPECT_FALSE(resumed->Send(helperGone));
	const std::string log = testing::internal::GetCapturedStdout();
	const std::string warning = "fixture helper is gone";
	EXPECT_NE(log.find(warning), std::string::npos) << log;
	EXPECT_EQ(log.find("Warning"), log.rfind("Warning")) << log;
	EXPECT_EQ(resumed->RunId(), "fixture-run");
	resumed.reset();
	viewer.reset();
	EXPECT_NO_THROW(RocketForge::OpenRenderSender(speed));
#else
	EXPECT_THROW(RocketForge::OpenWandbMetricSink(run), std::runtime_error);
	EXPECT_THROW(RocketForge::OpenRenderSender(speed), std::runtime_error);
#endif
}
