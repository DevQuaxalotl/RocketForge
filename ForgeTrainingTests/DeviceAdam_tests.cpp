#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RocketForgeLearner/Optimizers/DeviceAdam.h>
#include <RocketForgeLearner/Optimizers/DeviceAdamUpdate.h>
#include <ATen/CPUGeneratorImpl.h>
#include <torch/cuda.h>
#include <torch/serialize.h>
#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#endif

using namespace RocketForge;
using torch::Tensor;

namespace {
	constexpr double RATE = 0.003;

	std::vector<Tensor> Parameters() {
		torch::manual_seed(5);
		return {torch::randn({3, 4}).requires_grad_(), torch::randn({4}).requires_grad_(), torch::randn({2, 2}).requires_grad_()};
	}

	/**
	 * Steps the device optimizer and libtorch's own on the same gradients and compares the weights.
	 * One parameter sits out a step, so its bias correction runs a step behind the others.
	 */
	template <typename DeviceOptimizer, typename Reference, typename Options>
	void ExpectMatchesLibtorch(Options options) {
		std::vector<Tensor> deviceParameters = Parameters(), referenceParameters = Parameters();
		DeviceOptimizer device(deviceParameters, options, torch::full({}, RATE, torch::kDouble));
		Reference reference(referenceParameters, options.lr(RATE));

		for (int step = 1; step <= 12; ++step) {
			for (size_t i = 0; i < deviceParameters.size(); ++i) {
				const bool idle = step == 4 && i == 1;
				const Tensor coordinates = torch::arange(1, deviceParameters[i].numel() + 1).reshape_as(deviceParameters[i]);
				const Tensor gradient = (coordinates * 0.4 * step).sin();
				deviceParameters[i].mutable_grad() = idle ? Tensor() : gradient.clone();
				referenceParameters[i].mutable_grad() = idle ? Tensor() : gradient.clone();
			}

			device.step();
			reference.step();
		}

		for (size_t i = 0; i < deviceParameters.size(); ++i)
			EXPECT_TRUE(torch::allclose(deviceParameters[i], referenceParameters[i], 1e-5, 1e-7)) << "parameter " << i;
	}
}

TEST(DeviceAdam, MatchesLibtorchAdamAndAdamWWithAndWithoutWeightDecay) {
	for (double weightDecay : {0.0, 0.1}) {
		SCOPED_TRACE(weightDecay);
		{
			SCOPED_TRACE("Adam");
			ExpectMatchesLibtorch<DeviceAdamOptimizer, torch::optim::Adam>(torch::optim::AdamOptions(0).weight_decay(weightDecay));
		}

		{
			SCOPED_TRACE("AdamW");
			ExpectMatchesLibtorch<DeviceAdamWOptimizer, torch::optim::AdamW>(torch::optim::AdamWOptions(0).weight_decay(weightDecay));
		}
	}
}

TEST(DeviceAdam, RejectsAmsgrad) {
	const std::vector<Tensor> parameters = Parameters();
	const Tensor rate = torch::zeros({}, torch::kDouble);
	EXPECT_THROW(DeviceAdamOptimizer(parameters, torch::optim::AdamOptions(0).amsgrad(true), rate), c10::Error);
	EXPECT_THROW(DeviceAdamWOptimizer(parameters, torch::optim::AdamWOptions(0).amsgrad(true), rate), c10::Error);
}

TEST(DeviceAdam, LoadingIntoAWarmOptimizerResetsSlotsMissingFromTheCheckpoint) {
	const Tensor rate = torch::full({}, RATE, torch::kDouble);
	std::vector<Tensor> source{torch::zeros({3}), torch::zeros({2})};
	std::vector<Tensor> resumed{source[0].clone(), source[1].clone()};
	DeviceAdamOptimizer saved(source, torch::optim::AdamOptions(0), rate);
	DeviceAdamOptimizer warm(resumed, torch::optim::AdamOptions(0), rate);
	source[0].mutable_grad() = torch::ones_like(source[0]);
	saved.step();

	for (Tensor& parameter : resumed)
		parameter.mutable_grad() = -torch::ones_like(parameter);
	warm.step();

	const auto path = RocketForgeTests::TestTempDir("DeviceAdamRestore") / "optimizer.lt";
	torch::serialize::OutputArchive out;
	saved.save(out);
	out.save_to(path.string());
	torch::serialize::InputArchive in;
	in.load_from(path.string());
	warm.load(in);

	for (size_t i = 0; i < source.size(); ++i) {
		resumed[i].copy_(source[i]);
		resumed[i].mutable_grad() = source[i].mutable_grad() = torch::ones_like(source[i]);
	}

	warm.step();
	saved.step();
	for (size_t i = 0; i < source.size(); ++i)
		ASSERT_TRUE(torch::equal(source[i], resumed[i])) << i;
}

TEST(DeviceAdam, ReplayUsesEachParametersCountAfterAnEagerPartialStep) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();
	const auto stream = c10::cuda::getStreamFromPool();
	c10::cuda::CUDAStreamGuard guard(stream);
	const auto options = torch::TensorOptions().device(stream.device()).dtype(torch::kFloat);
	const auto rate = torch::full({}, RATE, options.dtype(torch::kDouble));
	std::vector<Tensor> parameters{torch::zeros({4}, options), torch::zeros({3}, options)};
	std::vector<Tensor> expected{parameters[0].clone(), parameters[1].clone(), torch::zeros({1}, options)};
	DeviceAdamOptimizer actual(parameters, torch::optim::AdamOptions(0), rate);
	DeviceAdamOptimizer reference(expected, torch::optim::AdamOptions(0), rate);

	for (size_t i = 0; i < parameters.size(); ++i)
		parameters[i].mutable_grad() = expected[i].mutable_grad() = torch::ones_like(parameters[i]);

	actual.step();
	reference.step();
	at::cuda::CUDAGraph graph;
	graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
	actual.step();
	graph.capture_end();

	// Keep the recorded gradient's storage while one ordinary update omits this parameter.
	const Tensor gradient = parameters[1].grad();
	parameters[1].mutable_grad().reset();
	expected[1].mutable_grad().reset();
	actual.step();
	reference.step();
	parameters[1].mutable_grad() = expected[1].mutable_grad() = gradient;

	graph.replay();
	reference.step();
	for (size_t i = 0; i < parameters.size(); ++i)
		ASSERT_TRUE(torch::equal(parameters[i], expected[i])) << i;
#endif
}

TEST(DeviceAdam, BatchedStepMatchesThePerParameterStepExactly) {
	std::vector<torch::Device> devices = {torch::kCPU};
	if (torch::cuda::is_available())
		devices.emplace_back(torch::kCUDA);

	for (const torch::Device& device : devices) {
		SCOPED_TRACE(device.str());
		auto make = [&] {
			torch::manual_seed(11);
			return std::vector<Tensor>{
				torch::randn({256, 300}).to(device),
				torch::randn({256}).to(device),
				torch::randn({128, 256}).to(device)
			};
		};

		// A parameter that never gets a gradient keeps the reference on the per-parameter path.
		std::vector<Tensor> batchedParameters = make(), loopParameters = make();
		loopParameters.push_back(torch::zeros({2}, device));
		const Tensor rate = torch::full({}, RATE, torch::TensorOptions().dtype(torch::kDouble).device(device));
		const auto options = torch::optim::AdamOptions(0).eps(1e-8);
		DeviceAdamOptimizer batched(batchedParameters, options, rate);
		DeviceAdamOptimizer loop(loopParameters, options, rate);

		for (int step = 0; step < 30; ++step) {
			auto generator = at::detail::createCPUGenerator(100 + step);
			const double scale = step % 3 == 0 ? 1e-3 : 1;

			for (size_t i = 0; i < batchedParameters.size(); ++i) {
				const Tensor gradient = torch::randn(batchedParameters[i].sizes(), generator).to(device) * scale;
				batchedParameters[i].mutable_grad() = gradient.clone();
				loopParameters[i].mutable_grad() = gradient.clone();
			}

			batched.step();
			loop.step();
		}

		for (size_t i = 0; i < batchedParameters.size(); ++i)
			EXPECT_TRUE(torch::equal(batchedParameters[i], loopParameters[i])) << "parameter " << i;
	}
}

TEST(DeviceAdam, BiasCorrectionKernelMatchesTheLibTorchCorrections) {
	ROCKETFORGE_REQUIRE_CUDA();
	constexpr int64_t MAX_COUNT = 1 << 20;
	const auto device = torch::Device(torch::kCUDA);
	const auto [beta1, beta2] = torch::optim::AdamOptions(0).betas();

	for (const double rate : {RATE, 1e-5, 0.1}) {
		SCOPED_TRACE(rate);
		const Tensor deviceRate = torch::full({}, rate, torch::TensorOptions().dtype(torch::kDouble).device(device));
		Tensor counts = torch::arange(MAX_COUNT, torch::TensorOptions().dtype(torch::kLong).device(device));
		Tensor stepSizes, inverseRoots;

		if (!TryDeviceAdamBiasCorrections(counts, deviceRate, beta1, beta2, stepSizes, inverseRoots))
			GTEST_SKIP() << "Built without the CUDA optimizer kernels";

		// The kernel counts the step first, as the LibTorch path's add_ does.
		const Tensor expectedCounts = torch::arange(1, MAX_COUNT + 1, counts.options());
		const Tensor doubles = expectedCounts.to(torch::kDouble);
		const Tensor expectedSteps = (deviceRate / (1 - torch::pow(beta1, doubles))).to(torch::kFloat);
		const Tensor expectedRoots = (1 - torch::pow(beta2, doubles)).sqrt().to(torch::kFloat).reciprocal();
		ASSERT_TRUE(torch::equal(counts, expectedCounts));
		ASSERT_TRUE(torch::equal(stepSizes, expectedSteps));
		ASSERT_TRUE(torch::equal(inverseRoots, expectedRoots));
	}
}
