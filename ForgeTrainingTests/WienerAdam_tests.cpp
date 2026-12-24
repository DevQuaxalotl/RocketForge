#include "TestSupport.h"

#include "SaveConverter/SaveMigrationSteps.h"

#include <RocketForgeLearner/Optimizers/WienerAdam.h>
#include <RocketForgeLearner/Optimizers/WienerAdamStep.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <torch/cuda.h>
#include <torch/optim/adam.h>
#include <torch/serialize.h>

#include <fstream>

using namespace RocketForge;
using torch::Tensor;

namespace {
	/** Steps as on the first pass over a batch when fresh is set, the only pass whose gradient is measured. */
	void Step(WienerAdam& optimizer, bool fresh) {
		optimizer.BeginPass(fresh ? 0 : 1);
		optimizer.StepEagerly();
	}

	std::vector<Tensor> Parameters() {
		std::vector<Tensor> result;
		for (const std::vector<int64_t>& shape : std::vector<std::vector<int64_t>>{{3, 5}, {5, 3}, {3}, {1, 5}})
			result.push_back(torch::zeros(shape, torch::kDouble).requires_grad_());
		return result;
	}

	void SetGradients(std::vector<Tensor>& parameters, int step) {
		for (Tensor& param : parameters) {
			const Tensor i = torch::arange(1, param.numel() + 1, torch::kDouble).reshape_as(param);
			param.mutable_grad() = (i * 0.37 * step).sin() + (i * 0.6).cos() * 0.7;
		}
	}

	/** Copies a WienerAdam archive into the layout saved before the lag queue was persisted, which had no pending_* entries. */
	void WriteArchiveWithoutLagQueue(const std::filesystem::path& source, const std::filesystem::path& target, size_t parameters) {
		torch::serialize::InputArchive saved;
		saved.load_from(source.string());
		torch::serialize::OutputArchive legacy;

		for (const char* key : {"wiener_version", "parameters", "measurements", "horizon", "lag"}) {
			c10::IValue value;
			saved.read(key, value);
			legacy.write(key, value);
		}

		for (size_t i = 0; i < parameters; ++i) {
			torch::serialize::InputArchive entry;
			saved.read(std::to_string(i), entry);
			torch::serialize::OutputArchive legacyEntry;

			for (const char* key : {"shape", "steps", "samples"}) {
				c10::IValue value;
				entry.read(key, value);
				legacyEntry.write(key, value);
			}

			for (const char* key : {"first", "second", "mean_a", "mean_b", "left_noise", "right_noise", "energy", "variance"}) {
				Tensor tensor;
				if (entry.try_read(key, tensor))
					legacyEntry.write(key, tensor);
			}

			legacy.write(std::to_string(i), legacyEntry);
		}

		legacy.save_to(target.string());
	}

	enum class Restart { NONE, NEW_OPTIMIZER, IN_PLACE };

	// Failure messages name the restart in the order of Restart.
	constexpr const char* RESTART_SUFFIXES[] = {"", " after a restart", " after loading in place"};

	// On CUDA a background refresh is pending at the restart, so loading in place must discard it.
	void ExpectReferenceCoordinates(const torch::Device& device, bool replayable) {
		// First coordinates after 144 Adam updates in the reference trainer at revision 1bbaaf79.
		// The reference keeps every pending measurement, including those queued before saving.
		const double expected[] = {-0.3438672102, -0.0114938043, -0.3472636718, -0.3483861516, -0.3259135170, -0.3653250850};
		const auto path = RocketForgeTests::TestTempDir("WienerReference") / "POLICY_OPTIM.lt";

		for (Restart restart : {Restart::NONE, Restart::NEW_OPTIMIZER, Restart::IN_PLACE}) {
			auto params = Parameters();
			params.push_back(torch::zeros({4, 1}, torch::kDouble).requires_grad_());
			params.push_back(torch::zeros({3, 3}, torch::kDouble).requires_grad_());
			for (Tensor& param : params)
				param = param.detach().to(device).requires_grad_();

			ModelOptimizerSettings settings;
			settings.wiener.stepsPerMeasurement = 3;
			auto optimizer = std::make_unique<WienerAdam>(params, settings);
			optimizer->SetLearningRate(0.003f);
			auto generator = at::detail::createCPUGenerator(1783);

			for (int step = 0; step < 144; ++step) {
				if (restart != Restart::NONE && step == 99) {
					optimizer->Save(path);
					if (restart == Restart::NEW_OPTIMIZER)
						optimizer = std::make_unique<WienerAdam>(params, settings);
					ASSERT_TRUE(optimizer->Load(path, device));
					optimizer->SetLearningRate(0.003f);
				}

				for (size_t i = 0; i < params.size(); ++i) {
					const Tensor coordinates = torch::arange(1, params[i].numel() + 1, torch::kDouble).reshape(params[i].sizes());
					const Tensor noise = at::randn(params[i].sizes(), generator, torch::kDouble);
					params[i].mutable_grad() = (i == 1 ? noise : (coordinates * 0.31).cos() * 0.7 + noise * 0.5).to(device);
				}

				if (replayable) {
					optimizer->BeginPass(step % 3 == 0 ? 0 : 1);
					optimizer->BetweenGraphs();
					optimizer->Step();
				} else {
					Step(*optimizer, step % 3 == 0);
				}
			}

			for (size_t i = 0; i < params.size(); ++i)
				EXPECT_NEAR(params[i].flatten()[0].item<double>(), expected[i], 2e-7)
					<< "parameter " << i << RESTART_SUFFIXES[static_cast<size_t>(restart)];
		}
	}

	int64_t PendingMeasurements(const std::filesystem::path& path, size_t parameters) {
		torch::serialize::InputArchive saved;
		saved.load_from(path.string());
		int64_t pending = 0;

		for (size_t i = 0; i < parameters; ++i) {
			torch::serialize::InputArchive entry;
			saved.read(std::to_string(i), entry);
			c10::IValue count;
			if (entry.try_read("pending_count_v1", count))
				pending += count.toInt();
		}

		return pending;
	}
}

TEST(WienerAdam, MatchesTheReferenceWithProductionLagAcrossARestart) {
	ExpectReferenceCoordinates(torch::kCPU, false);
}

TEST(WienerAdam, MatchesTheReferenceOnCudaInBothUpdatePaths) {
	ROCKETFORGE_REQUIRE_CUDA();
	for (bool replayable : {false, true})
		ExpectReferenceCoordinates(torch::kCUDA, replayable);
}

TEST(WienerAdam, FloorBlendsFilteredAndPlainAdamIncludingUnmeasuredSteps) {
	auto hard = Parameters(), soft = Parameters(), identity = Parameters(), adam = Parameters();
	ModelOptimizerSettings settings;
	settings.wiener.warmup = 2;
	settings.wiener.lag = 1;
	settings.wiener.stepsPerMeasurement = 2;
	settings.wiener.floor = 0;
	WienerAdam filtered(hard, settings);
	settings.wiener.floor = 0.3;
	WienerAdam blended(soft, settings);
	settings.wiener.floor = 1;
	WienerAdam unfiltered(identity, settings);
	constexpr float lr = 0.003f;
	torch::optim::Adam reference(adam, torch::optim::AdamOptions(lr).eps(settings.adamEpsilon));
	for (WienerAdam* optimizer : {&filtered, &blended, &unfiltered})
		optimizer->SetLearningRate(lr);
	for (int step = 1; step <= 24; ++step) {
		const bool fresh = step % 2 == 1;
		for (auto* parameters : {&hard, &soft, &identity, &adam})
			SetGradients(*parameters, step);
		Step(filtered, fresh);
		Step(blended, fresh);
		Step(unfiltered, fresh);
		reference.step();
	}
	for (size_t i = 0; i < adam.size(); ++i) {
		EXPECT_TRUE(torch::allclose(identity[i], adam[i], 0, 1e-12));
		EXPECT_TRUE(torch::allclose(soft[i], adam[i] * 0.3 + hard[i] * 0.7, 0, 2e-9));
		EXPECT_FALSE(torch::allclose(hard[i], adam[i], 0, 1e-7));
	}
	Report report;
	blended.ReportMetrics(report);
	EXPECT_EQ(report["Debug/Wiener Measurements"], 12);
	EXPECT_EQ(report["Debug/Wiener Ready Matrices"], 2);
}

namespace {
	/**
	 * Gains a default filter reports after training on a rank-one signal plus unit noise.
	 * The signal turns by turnPerMeasurement radians between measurements.
	 */
	Report TrainOnTurningSignal(double signal, double turnPerMeasurement, uint64_t seed) {
		constexpr int64_t ROWS = 8, COLUMNS = 6, MEASUREMENTS = 300;
		std::vector<Tensor> parameters = {torch::zeros({ROWS, COLUMNS}, torch::kDouble).requires_grad_()};
		ModelOptimizerSettings settings;
		settings.wiener.stepsPerMeasurement = 2;
		WienerAdam optimizer(parameters, settings);
		optimizer.SetLearningRate(1e-3f);
		auto generator = at::detail::createCPUGenerator(seed);

		// The signal's left direction turns in the plane of the first two rows; its right direction stays fixed.
		const Tensor right = torch::ones({COLUMNS}, torch::kDouble) / std::sqrt(double(COLUMNS));

		for (int64_t measurement = 0; measurement < MEASUREMENTS; ++measurement) {
			const double angle = turnPerMeasurement * measurement;
			Tensor left = torch::zeros({ROWS}, torch::kDouble);
			left[0] = std::cos(angle);
			left[1] = std::sin(angle);

			for (int pass = 0; pass < 2; ++pass) {
				const Tensor noise = at::randn({ROWS, COLUMNS}, generator, torch::kDouble);
				parameters[0].mutable_grad() = signal * torch::outer(left, right) + noise;
				Step(optimizer, pass == 0);
			}
		}

		Report report;
		optimizer.ReportMetrics(report);

		return report;
	}
}

TEST(WienerAdam, KeepsAPersistentSignalAndFiltersPureNoise) {
	constexpr double SIGNAL = 2, NO_SIGNAL = 0, NO_TURN = 0;
	constexpr uint64_t SEED = 11;
	const Report signal = TrainOnTurningSignal(SIGNAL, NO_TURN, SEED);
	const Report noise = TrainOnTurningSignal(NO_SIGNAL, NO_TURN, SEED);

	// The signal's direction keeps nearly all of its update.
	EXPECT_GT(signal["Optimizer/Wiener Max Gain"], 0.9);

	// Noise alone still earns some gain, since the estimated signal is clamped at zero before the momentum's averaging scales it up.
	// It stays well below a persistent direction's.
	EXPECT_LT(noise["Optimizer/Wiener Mean Gain"], 0.2);
	EXPECT_LT(noise["Optimizer/Wiener Max Gain"], 0.75);
}

TEST(WienerAdam, LosesItsGainWhenTheSignalTurnsWithinItsHorizon) {
	// Turning one radian per 100 measurements stays persistent; one radian per three measurements looks like noise.
	constexpr double SIGNAL = 2, SLOW_TURN = 0.01, FAST_TURN = 0.3;
	constexpr uint64_t SEED = 11;
	EXPECT_GT(TrainOnTurningSignal(SIGNAL, SLOW_TURN, SEED)["Optimizer/Wiener Max Gain"], 0.9);
	EXPECT_LT(TrainOnTurningSignal(SIGNAL, FAST_TURN, SEED)["Optimizer/Wiener Max Gain"], 0.75);
}

TEST(WienerAdam, CudaLagQueueOwnsReusedGradientsAndCountsOnlyActiveParameters) {
	ROCKETFORGE_REQUIRE_CUDA();
	const auto options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
	std::vector<Tensor> parameters = {torch::zeros({3, 5}, options), torch::zeros({3}, options)};
	const std::vector<Tensor> buffers = {torch::empty_like(parameters[0]), torch::empty_like(parameters[1])};
	ModelOptimizerSettings settings;
	settings.wiener.lag = 3;
	WienerAdam optimizer(parameters, settings);

	for (int step = 1; step <= 7; ++step) {
		const bool active[] = {step != 4 && step != 5, step % 2 == 1};
		for (size_t i = 0; i < parameters.size(); ++i)
			parameters[i].mutable_grad() = active[i] ? buffers[i].fill_(step) : Tensor();

		Step(optimizer, true);
	}

	for (const Tensor& buffer : buffers)
		buffer.zero_();

	const auto path = RocketForgeTests::TestTempDir("WienerLagOwnership") / "POLICY_OPTIM.lt";
	optimizer.Save(path);
	torch::serialize::InputArchive saved;
	saved.load_from(path.string(), torch::kCPU);
	c10::IValue measurements;
	saved.read("measurements", measurements);
	ASSERT_EQ(measurements.toInt(), 6);

	const int expectedSteps[] = {5, 4};
	const int expectedPending[][3] = {{3, 6, 7}, {3, 5, 7}};

	for (size_t i = 0; i < parameters.size(); ++i) {
		SCOPED_TRACE(i);
		torch::serialize::InputArchive entry;
		saved.read(std::to_string(i), entry);
		c10::IValue steps;
		entry.read("steps", steps);
		ASSERT_EQ(steps.toInt(), expectedSteps[i]);

		for (int j = 0; j < settings.wiener.lag; ++j) {
			Tensor pending;
			entry.read("pending_" + std::to_string(j), pending);
			ASSERT_TRUE(pending.eq(expectedPending[i][j]).all().item<bool>());
		}
	}
}

TEST(WienerAdam, RejectsIncompatibleCheckpointWithoutReplacingState) {
	const auto path = RocketForgeTests::TestTempDir("WienerIncompatible") / "POLICY_OPTIM.lt";
	auto original = Parameters(), destination = Parameters();
	destination.back() = torch::zeros({5, 1}, torch::kDouble).requires_grad_();
	ModelOptimizerSettings settings;
	WienerAdam a(original, settings), b(destination, settings);
	for (int step = 1; step <= 3; ++step) {
		SetGradients(original, step);
		Step(a, true);
	}
	SetGradients(destination, 1);
	Step(b, true);
	a.Save(path);
	EXPECT_THROW(b.Load(path, torch::kCPU), c10::Error);
	Report report;
	b.ReportMetrics(report);
	EXPECT_EQ(report["Debug/Wiener Measurements"], 1);
}

TEST(WienerAdam, ResumeRestoresGainsAndAdamMomentsBeforeAnotherMeasurement) {
	const auto path = RocketForgeTests::TestTempDir("WienerResume") / "POLICY_OPTIM.lt";
	for (int lag : {0, 10}) {
		auto original = Parameters(), resumed = Parameters();
		ModelOptimizerSettings settings;
		settings.wiener.lag = lag;
		WienerAdam a(original, settings), b(resumed, settings);
		a.SetLearningRate(0.003f);
		for (int step = 1; step <= 37; ++step) {
			SetGradients(original, step);
			Step(a, true);
		}
		a.Save(path);
		torch::NoGradGuard guard;
		for (size_t i = 0; i < original.size(); ++i)
			resumed[i].copy_(original[i]);
		ASSERT_TRUE(b.Load(path, torch::kCPU));
		Report report;
		b.ReportMetrics(report);
		EXPECT_EQ(report["Debug/Wiener Ready Matrices"], 2);
		EXPECT_EQ(report["Debug/Wiener Measurements"], 37);

		for (int step = 38; step <= 40; ++step) {
			for (auto* params : {&original, &resumed})
				SetGradients(*params, step);
			a.SetLearningRate(0.0005f);
			b.SetLearningRate(0.0005f);
			Step(a, lag == 0);
			Step(b, lag == 0);
			for (size_t i = 0; i < original.size(); ++i)
				EXPECT_TRUE(torch::allclose(original[i], resumed[i], 0, 1e-12));
		}
	}
}

TEST(WienerAdam, IdentityFloorCheckpointRestoresAnActiveMatrixFilterOnCuda) {
	ROCKETFORGE_REQUIRE_CUDA();
	const auto path = RocketForgeTests::TestTempDir("WienerIdentityFloor") / "POLICY_OPTIM.lt";
	const auto options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
	Tensor original = torch::zeros({3, 5}, options), filtered = torch::zeros_like(original);
	ModelOptimizerSettings settings;
	settings.wiener.lag = 1;
	settings.wiener.warmup = 2;
	settings.wiener.floor = 1;
	WienerAdam identity({original}, settings);
	settings.wiener.floor = 0;
	WienerAdam reference({filtered}, settings);
	const Tensor coords = torch::arange(1, original.numel() + 1, options).view_as(original);
	constexpr float rate = 0.003f;
	identity.SetLearningRate(rate);
	reference.SetLearningRate(rate);

	for (int step = 1; step <= 16; ++step) {
		original.mutable_grad() = filtered.mutable_grad() = (coords * (0.37 * step)).sin() + (coords * 0.6).cos() * 0.7;
		Step(identity, true);
		Step(reference, true);
	}

	identity.Save(path);
	Tensor resumed = filtered.clone();
	WienerAdam restored({resumed}, settings);
	ASSERT_TRUE(restored.Load(path, original.device()));
	restored.SetLearningRate(rate);
	Report report;
	restored.ReportMetrics(report);
	ASSERT_EQ(report["Debug/Wiener Ready Matrices"], 1);

	resumed.mutable_grad() = filtered.grad();
	Step(restored, false);
	Step(reference, false);
	ASSERT_TRUE(torch::allclose(resumed, filtered, 0, 1e-7));
}

TEST(WienerAdam, ConvertedArchiveFromBeforeTheLagQueueResumesAndRefillsIt) {
	const auto folder = RocketForgeTests::TestTempDir("WienerBeforeLagQueue");
	const auto currentPath = folder / "current_OPTIM.lt", legacyPath = folder / "legacy_OPTIM.lt";
	auto original = Parameters(), current = Parameters(), legacy = Parameters();
	ModelOptimizerSettings settings;
	settings.wiener.warmup = 2;
	settings.wiener.lag = 2;
	WienerAdam trained(original, settings);
	trained.SetLearningRate(0.003f);

	for (int step = 1; step <= 9; ++step) {
		SetGradients(original, step);
		Step(trained, true);
	}

	trained.Save(currentPath);
	ASSERT_GT(PendingMeasurements(currentPath, original.size()), 0);
	WriteArchiveWithoutLagQueue(currentPath, legacyPath, original.size());
	ASSERT_EQ(PendingMeasurements(legacyPath, original.size()), 0);

	WienerAdam unconverted(legacy, settings);
	EXPECT_THROW(unconverted.Load(legacyPath, torch::kCPU), c10::Error);

	std::ofstream(folder / "unreadable_OPTIM.lt") << "not an archive";
	RocketForge::SaveConversion conversion(folder, {});
	RocketForge::MigrateOptimizerArchives(conversion);
	EXPECT_EQ(conversion.Report().changedFiles, std::vector<std::string>{"legacy_OPTIM.lt"});

	{
		torch::NoGradGuard guard;

		for (size_t i = 0; i < original.size(); ++i) {
			current[i].copy_(original[i]);
			legacy[i].copy_(original[i]);
		}
	}

	WienerAdam fromCurrent(current, settings), fromLegacy(legacy, settings);
	ASSERT_TRUE(fromCurrent.Load(currentPath, torch::kCPU));
	ASSERT_TRUE(fromLegacy.Load(legacyPath, torch::kCPU));
	Report currentReport, legacyReport;
	fromCurrent.ReportMetrics(currentReport);
	fromLegacy.ReportMetrics(legacyReport);
	EXPECT_EQ(legacyReport["Debug/Wiener Measurements"], currentReport["Debug/Wiener Measurements"]);
	EXPECT_EQ(legacyReport["Debug/Wiener Ready Matrices"], currentReport["Debug/Wiener Ready Matrices"]);

	// An unmeasured step reads only the Adam moments and the filters, which both layouts restore.
	for (WienerAdam* optimizer : {&fromCurrent, &fromLegacy})
		optimizer->SetLearningRate(0.003f);
	SetGradients(current, 10);
	SetGradients(legacy, 10);
	Step(fromCurrent, false);
	Step(fromLegacy, false);
	for (size_t i = 0; i < current.size(); ++i)
		EXPECT_TRUE(torch::equal(current[i], legacy[i])) << i;

	// The converted archive starts with an empty queue, so its next measurements refill it before sampling again.
	for (int step = 11; step <= 14; ++step) {
		SetGradients(legacy, step);
		Step(fromLegacy, true);
	}

	for (const Tensor& parameter : legacy)
		EXPECT_TRUE(torch::isfinite(parameter).all().item<bool>());
	Report refilled;
	fromLegacy.ReportMetrics(refilled);
	EXPECT_GT(refilled["Debug/Wiener Measurements"], legacyReport["Debug/Wiener Measurements"]);
}

TEST(WienerAdam, FusedStepMatchesTheLibTorchStepExactly) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::TensorOptions options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
	torch::manual_seed(2207);

	constexpr double EPSILON = 1e-8, FLOOR = 0.3, RATE = 0.0031;
	const Tensor rate = torch::full({}, RATE, options.dtype(torch::kDouble));
	const Tensor counts = torch::tensor({1, 7, 40, 900, 3}, options.dtype(torch::kDouble));
	const Tensor firstCorrection = 1 - torch::pow(0.9, counts);
	const Tensor secondCorrection = 1 - torch::pow(0.999, counts);
	if (!CanRunWienerStep({}, firstCorrection, secondCorrection, rate))
		GTEST_SKIP() << "Built without the CUDA model kernels, or the GPU can't load them";

	struct Case {
		std::vector<int64_t> shape;
		WienerStepKind kind;
		int ready = -1;
	};

	// Odd sizes leave partial blocks; the large matrix spans several blocks per tensor.
	const std::vector<Case> cases = {
		{{7}, WienerStepKind::VECTOR},
		{{160}, WienerStepKind::VECTOR_WITH_GAIN},
		{{33, 9}, WienerStepKind::MATRIX},
		{{48, 20}, WienerStepKind::MATRIX_TO_FILTER, 1},
		{{20, 48}, WienerStepKind::MATRIX_TO_FILTER, 0},
		{{257, 130}, WienerStepKind::MATRIX_TO_FILTER},
	};

	std::vector<Tensor> expected, actual;
	std::vector<WienerStepParameter> steps;
	std::vector<WienerBlendParameter> blends;
	std::vector<std::pair<Tensor, Tensor>> filters;

	for (size_t i = 0; i < cases.size(); ++i) {
		const Case& testCase = cases[i];
		const Tensor param = torch::randn(testCase.shape, options);
		const Tensor first = torch::randn(testCase.shape, options) * 1e-3;
		const Tensor second = torch::rand(testCase.shape, options) * 1e-5;
		const Tensor gain = torch::rand(testCase.shape, options);
		const int64_t slot = static_cast<int64_t>(i % counts.numel());
		const Tensor ready = testCase.ready < 0 ? Tensor() : torch::full({}, testCase.ready == 1, options.dtype(torch::kBool));

		// WienerAdam::ApplyUpdate's LibTorch path, operation for operation.
		Tensor reference = param.clone();
		const Tensor denom = (second / secondCorrection[slot]).sqrt_().add_(EPSILON);
		Tensor direction = first / firstCorrection[slot];

		if (testCase.kind == WienerStepKind::VECTOR || testCase.kind == WienerStepKind::VECTOR_WITH_GAIN) {
			if (testCase.kind == WienerStepKind::VECTOR_WITH_GAIN)
				direction = direction * (FLOOR + (1 - FLOOR) * gain).to(direction.scalar_type());
			reference.sub_((direction / denom) * rate);
		} else {
			direction = direction / denom;

			if (testCase.kind == WienerStepKind::MATRIX_TO_FILTER) {
				const Tensor filteredA = torch::randn(testCase.shape, options), filteredB = torch::randn(testCase.shape, options);
				filters.emplace_back(filteredA, filteredB);
				const Tensor filtered = (0.5 * (filteredA + filteredB)).to(direction.scalar_type());
				const auto blend = direction * FLOOR + filtered * (1 - FLOOR);
				direction = ready.defined() ? torch::where(ready, blend, direction) : blend;
			}

			reference.sub_(direction * rate);
		}

		expected.push_back(reference);
		actual.push_back(param.clone());
		steps.push_back({.parameter = actual.back(), .firstMoment = first, .secondMoment = second, .slot = slot, .kind = testCase.kind});
		if (testCase.kind == WienerStepKind::VECTOR_WITH_GAIN)
			steps.back().gain = gain;

		if (testCase.kind == WienerStepKind::MATRIX_TO_FILTER) {
			steps.back().direction = torch::empty_like(param);
			steps.back().ready = ready;
			blends.push_back({.parameter = actual.back(), .direction = steps.back().direction, .ready = ready});
		}
	}

	ASSERT_TRUE(CanRunWienerStep(steps, firstCorrection, secondCorrection, rate));
	RunWienerDirections(steps, firstCorrection, secondCorrection, rate, EPSILON, FLOOR);
	for (size_t k = 0; k < blends.size(); ++k)
		std::tie(blends[k].filteredA, blends[k].filteredB) = filters[k];
	RunWienerBlend(blends, rate, FLOOR);

	for (size_t i = 0; i < cases.size(); ++i)
		EXPECT_TRUE(torch::equal(actual[i], expected[i])) << "parameter " << i;

	// Anything the kernels can't read leaves the step to LibTorch.
	std::vector<WienerStepParameter> unreadable = steps;
	unreadable.back().ready = torch::ones({}, options);
	EXPECT_FALSE(CanRunWienerStep(unreadable, firstCorrection, secondCorrection, rate));
	unreadable = steps;
	unreadable.front().parameter = expected.front().to(torch::kDouble);
	EXPECT_FALSE(CanRunWienerStep(unreadable, firstCorrection, secondCorrection, rate));
}

TEST(WienerAdam, FusedOptimizerMatchesTheLibTorchOptimizerExactly) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::TensorOptions options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
	const Tensor one = torch::ones({1}, options.dtype(torch::kDouble));
	if (!CanRunWienerStep({}, one, one, torch::ones({}, options.dtype(torch::kDouble))))
		GTEST_SKIP() << "Built without the CUDA model kernels, or the GPU can't load them";

	// More parameters than one launch takes, so the step splits into batches.
	std::vector<std::vector<int64_t>> shapes;

	for (int64_t i = 0; i < 20; ++i) {
		shapes.push_back({7 + i, 5 + 2 * i});
		shapes.push_back({13 + i});
	}

	ModelOptimizerSettings settings;
	settings.wiener.stepsPerMeasurement = 3;
	constexpr int STEPS = 90;

	for (bool replayable : {false, true}) {
		SCOPED_TRACE(replayable ? "replayable" : "eager");
		std::vector<Tensor> results[2];
		double readyMatrices = 0;

		for (bool fused : {false, true}) {
			std::vector<Tensor> params;
			for (const std::vector<int64_t>& shape : shapes)
				params.push_back(torch::zeros(shape, options).requires_grad_());

			WienerAdam optimizer(params, settings);
			optimizer.UseFusedStep(fused);
			optimizer.SetLearningRate(0.003f);
			auto generator = at::detail::createCPUGenerator(4411);

			for (int step = 0; step < STEPS; ++step) {
				for (Tensor& param : params) {
					const Tensor coordinates = torch::arange(1, param.numel() + 1, torch::kFloat).reshape(param.sizes());
					const Tensor noise = at::randn(param.sizes(), generator, torch::kFloat);
					param.mutable_grad() = ((coordinates * 0.31).cos() * 0.7 + noise * 0.5).to(options.device());
				}

				if (replayable) {
					optimizer.BeginPass(step % 3 == 0 ? 0 : 1);
					optimizer.BetweenGraphs();
					optimizer.Step();
				} else {
					Step(optimizer, step % 3 == 0);
				}
			}

			Report report;
			optimizer.ReportMetrics(report);
			readyMatrices = report["Debug/Wiener Ready Matrices"];
			for (const Tensor& param : params)
				results[fused].push_back(param.detach().clone());
		}

		// Filtered matrices must take part, or the blend kernel goes untested.
		EXPECT_GT(readyMatrices, 0);
		for (size_t i = 0; i < shapes.size(); ++i)
			EXPECT_TRUE(torch::equal(results[0][i], results[1][i])) << "parameter " << i;
	}
}
