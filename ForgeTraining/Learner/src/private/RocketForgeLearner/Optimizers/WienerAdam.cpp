#include "WienerAdam.h"
#include "WienerAdamStep.h"

#include <RocketForgeLearner/Metrics/Report.h>

#include <ATen/Parallel.h>
#include <ATen/ops/_foreach_add.h>
#include <ATen/ops/_foreach_addcmul.h>
#include <ATen/ops/_foreach_copy.h>
#include <ATen/ops/_foreach_mul.h>
#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>

#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>

using namespace RocketForge;
using torch::Tensor;

namespace {
	constexpr double BETA1 = 0.9, BETA2 = 0.999;
}

// Runs lagged refreshes without blocking the training thread on host LAPACK.
class WienerAdam::Worker {
public:
	Worker() {
#if AT_PARALLEL_OPENMP
		// LibTorch also stores the OpenMP count as a default for new threads.
		// Serialize worker startup so two optimizers cannot save each other's temporary default.
		static std::mutex startupMutex;
		const std::lock_guard lock(startupMutex);
		const int threads = at::get_num_threads();
		std::promise<void> initialized;
		auto ready = initialized.get_future();

		_thread = std::thread([this, initialized = std::move(initialized)]() mutable {
			// Initialize the worker's thread-local state before setting its LAPACK limit.
			at::get_num_threads();
			at::set_num_threads(1);
			initialized.set_value();
			Loop();
		});

		ready.wait();
		at::set_num_threads(threads);
#else
		// A shared native thread pool has no per-worker thread count.
		_thread = std::thread([this] { Loop(); });
#endif
	}

	// Finishes a task that has started, then joins.
	~Worker() {
		{
			std::lock_guard lock(_mutex);
			_stop = true;
		}

		_wake.notify_one();
		_thread.join();
	}

	// Runs the task on the thread. The previous task must have finished.
	template <typename Task>
	std::future<std::vector<Refresh>> Run(Task task) {
		std::packaged_task<std::vector<Refresh>()> packaged(std::move(task));
		auto result = packaged.get_future();

		{
			std::lock_guard lock(_mutex);
			_task = std::move(packaged);
		}

		_wake.notify_one();
		return result;
	}

private:
	void Loop() {
		std::unique_lock lock(_mutex);

		while (true) {
			_wake.wait(lock, [this] { return _stop || _task.valid(); });
			if (!_task.valid())
				return;

			auto task = std::move(_task);
			lock.unlock();
			task();
			lock.lock();
		}
	}

	std::mutex _mutex;
	std::condition_variable _wake;
	std::packaged_task<std::vector<Refresh>()> _task;
	bool _stop = false;
	std::thread _thread;
};

double WienerAdam::BiasCorrection(double beta, int64_t count) {
	return 1 - std::pow(beta, count);
}

bool WienerAdam::IsMatrix(const Tensor& parameter) {
	return parameter.dim() == 2 && parameter.size(0) > 1 && parameter.size(1) > 1;
}

// Matrix history dominates memory. BF16 retains the range of small gradients until they enter the FP32 statistics.
torch::ScalarType WienerAdam::PendingType(bool matrix) {
	return matrix ? torch::kBFloat16 : torch::kFloat;
}

WienerAdam::WienerAdam(std::vector<Tensor> parameters, const ModelOptimizerSettings& settings)
	: _parameters(std::move(parameters)), _states(_parameters.size()), _config(settings.wiener), _epsilon(settings.adamEpsilon) {
	const char* error = _config.ValidationError();
	TORCH_CHECK(!error, error);
	TORCH_CHECK(std::isfinite(_epsilon) && _epsilon > 0, "Wiener Adam epsilon must be positive and finite");
	_beta = (_config.horizon - 1) / (_config.horizon + 1);
	_halfBeta = (_config.horizon - 2) / (_config.horizon + 2);

	// Grouping consecutive Adam EMA weights into blocks gives a geometric series with decay beta1^steps.
	const int64_t stepsPerMeasurement = _config.EffectiveStepsPerMeasurement(1);
	const double blockDecay = std::pow(BETA1, stepsPerMeasurement);
	_momentumCount = (1 + blockDecay) / (1 - blockDecay);

	if (!_parameters.empty() && _parameters.front().is_cuda()) {
		_deviceRate = torch::zeros({}, _parameters.front().options().dtype(torch::kDouble));
		_deviceSteps = torch::zeros({static_cast<int64_t>(_parameters.size())}, _deviceRate.options().dtype(torch::kLong));
		for (size_t i = 0; i < _parameters.size(); ++i)
			InitializeDeviceState(_states[i], _parameters[i]);

		const torch::Device device = _parameters.front().device();
		_copyStream = c10::impl::VirtualGuardImpl(device.type()).getStreamFromGlobalPool(device);

		if (_config.lag > 0) {
			_backgroundStream = c10::impl::VirtualGuardImpl(device.type()).getStreamFromGlobalPool(device);
			_worker = std::make_unique<Worker>();
		}
	}
}

WienerAdam::~WienerAdam() = default;

void WienerAdam::InitializeDeviceState(State& state, const Tensor& parameter) const {
	if (!parameter.is_cuda())
		return;

	if (!state.firstMoment.defined()) {
		state.firstMoment = torch::zeros_like(parameter);
		state.secondMoment = torch::zeros_like(parameter);
	}

	if (IsMatrix(parameter)) {
		if (_config.floor == 1)
			return;

		const int64_t rank = std::min(parameter.size(0), parameter.size(1));

		// The captured step filters in the parameter's precision, which its update is rounded to anyway.
		// FP64 matmuls in every step cost far more on consumer GPUs.
		// The refresh still estimates the factors in FP64.
		const auto options = parameter.options();
		state.filterReady = torch::zeros({}, options.dtype(torch::kBool));

		for (auto* basis : {&state.basisA, &state.basisB}) {
			basis->leftFilter = torch::zeros({parameter.size(0), rank}, options);
			basis->rightFilter = torch::zeros({parameter.size(1), rank}, options);
		}
	} else {
		state.coordinateGain = torch::ones_like(parameter, parameter.options().dtype(torch::kFloat));
	}
}

void WienerAdam::SetLearningRate(float rate) {
	_learningRate = rate;
	if (_deviceRate.defined())
		_deviceRate.fill_(rate);
}

void WienerAdam::Copies::Add(Tensor& target, Tensor source) {
	if (target.defined()) {
		targets.push_back(target);
		sources.push_back(std::move(source));
	} else {
		target = std::move(source);
	}
}

void WienerAdam::Copies::Run() {
	if (targets.empty())
		return;

	// Background allocations can be recycled on their creating stream as soon as the last host reference goes away.
	// Keep their storage alive until the training stream finishes reading it.
	const auto device = targets.front().device();

	if (device.is_cuda()) {
		const auto stream = c10::impl::VirtualGuardImpl(device.type()).getStream(device);
		for (const Tensor& source : sources)
			source.record_stream(stream);
	}

	at::_foreach_copy_(targets, sources);
}

void WienerAdam::ClearBasis(State& state) {
	if (state.basisA.gain.defined() && state.filterReady.defined())
		state.filterReady.fill_(false);
	state.basisA.gain = state.basisB.gain = Tensor();
}

std::optional<Tensor> WienerAdam::Release(State& state, Tensor gradient, bool matrix, bool scaled) const {
	if (_config.lag == 0)
		return gradient;

	// The lag queue owns each sample even when the next backward pass reuses the original gradient buffer.
	const bool nonBlocking = false, copy = !scaled;
	state.pending.push_back(gradient.to(PendingType(matrix), nonBlocking, copy));
	if (state.pending.size() <= static_cast<size_t>(_config.lag))
		return std::nullopt;

	Tensor sample = std::move(state.pending.front());
	state.pending.pop_front();
	return sample;
}

WienerAdam::Refresh WienerAdam::StartRefresh(size_t index, Tensor sample) const {
	return {.index = index, .matrix = IsMatrix(_parameters[index]), .sample = std::move(sample), .statistics = _states[index].statistics};
}

void WienerAdam::Commit(State& state, Refresh& refresh, Copies& copies) {
	state.statistics = std::move(refresh.statistics);

	if (refresh.matrix) {
		if (!refresh.basisA.gain.defined()) {
			ClearBasis(state);
			return;
		}

		// Capture can precede filter warm-up, so replay checks a flag that the first refresh after warm-up raises.
		if (!state.basisA.gain.defined() && state.filterReady.defined())
			state.filterReady.fill_(true);

		for (auto [basis, next] : {std::pair{&state.basisA, &refresh.basisA}, std::pair{&state.basisB, &refresh.basisB}}) {
			if (next->leftFilter.defined()) {
				copies.Add(basis->leftFilter, std::move(next->leftFilter));
				copies.Add(basis->rightFilter, std::move(next->rightFilter));
			}

			basis->gain = std::move(next->gain);
		}
	} else if (refresh.coordinateGain.defined()) {
		copies.Add(state.coordinateGain, std::move(refresh.coordinateGain));
	}
}

void WienerAdam::PrepareNextInBackground() {
	std::vector<Refresh> next;

	for (size_t i = 0; i < _states.size(); ++i) {
		if (_states[i].pending.size() == static_cast<size_t>(_config.lag))
			next.push_back(StartRefresh(i, _states[i].pending.front()));
	}

	if (next.empty())
		return;

	// The background stream starts after the work queued so far, which wrote the samples and statistics it reads.
	// MSVC's std::packaged_task copies the task, and c10::Event can't be copied, so the task shares the event.
	const c10::Stream stream = *_backgroundStream;
	auto queued = std::make_shared<c10::Event>(stream.device_type());
	queued->record(c10::impl::VirtualGuardImpl(stream.device_type()).getStream(stream.device()));

	_next = _worker->Run([this, stream, queued, next = std::move(next)]() mutable {
		c10::StreamGuard streamGuard(stream);
		torch::NoGradGuard guard;
		queued->block(stream);
		Prepare(next);

		// The measurement that commits these reads them on its own stream, which doesn't wait for this one.
		stream.synchronize();
		return std::move(next);
	});
}

void WienerAdam::BetweenGraphs(const Tensor& clipScale) {
	if (!_freshBatch)
		return;

	torch::NoGradGuard guard;

	std::vector<Refresh> refreshes, late;
	std::vector<size_t> indices;
	std::vector<Tensor> gradients;

	for (size_t i = 0; i < _parameters.size(); ++i) {
		const Tensor gradient = _parameters[i].grad();
		if (gradient.defined()) {
			indices.push_back(i);
			gradients.push_back(gradient);
		}
	}

	// No gradient means no queue advances. Keep the prepared refresh until a measurement can use it.
	if (gradients.empty())
		return;

	std::vector<Refresh> prepared = _next.valid() ? _next.get() : std::vector<Refresh>();
	auto next = prepared.begin();
	if (clipScale.defined())
		gradients = at::_foreach_mul(gradients, clipScale);

	for (size_t k = 0; k < indices.size(); ++k) {
		const size_t i = indices[k];
		const bool matrix = IsMatrix(_parameters[i]);
		std::optional<Tensor> sample = Release(_states[i], std::move(gradients[k]), matrix, clipScale.defined());
		if (!sample)
			continue;

		while (next != prepared.end() && next->index < i)
			++next;

		if (next != prepared.end() && next->index == i) {
			TORCH_INTERNAL_ASSERT(next->sample.is_same(*sample), "Wiener background refresh took a different sample");
			refreshes.push_back(std::move(*next));
		} else {
			late.push_back(StartRefresh(i, std::move(*sample)));
		}
	}

	Prepare(late);
	refreshes.insert(refreshes.end(), std::make_move_iterator(late.begin()), std::make_move_iterator(late.end()));

	Copies filters;
	for (Refresh& refresh : refreshes)
		Commit(_states[refresh.index], refresh, filters);
	filters.Run();

	++_measurements;
	if (_backgroundStream)
		PrepareNextInBackground();
}

void WienerAdam::Step() {
	ApplyUpdate(true);
}

void WienerAdam::StepEagerly() {
	BetweenGraphs();
	ApplyUpdate(false);
}

Tensor WienerAdam::UpdateDeviceMoments() {
	std::vector<Tensor> first, second, gradients;

	for (size_t i = 0; i < _parameters.size(); ++i) {
		const Tensor gradient = _parameters[i].grad();
		if (!gradient.defined())
			continue;

		first.push_back(_states[i].firstMoment);
		second.push_back(_states[i].secondMoment);
		gradients.push_back(gradient);
	}

	if (gradients.empty())
		return {};

	if (gradients.size() == _parameters.size()) {
		_deviceSteps.add_(1);
	} else {
		for (size_t i = 0; i < _parameters.size(); ++i) {
			if (_parameters[i].grad().defined())
				_deviceSteps[i].add_(1);
		}
	}

	at::_foreach_mul_(first, BETA1);
	at::_foreach_add_(first, gradients, 1 - BETA1);
	at::_foreach_mul_(second, BETA2);
	at::_foreach_addcmul_(second, gradients, gradients, 1 - BETA2);

	return _deviceSteps.to(torch::kDouble);
}

void WienerAdam::ApplyUpdate(bool replayable) {
	torch::NoGradGuard guard;
	Tensor firstCorrection, secondCorrection;

	if (_deviceSteps.defined()) {
		const Tensor counts = UpdateDeviceMoments();
		if (!counts.defined())
			return;

		firstCorrection = 1 - torch::pow(BETA1, counts);
		secondCorrection = 1 - torch::pow(BETA2, counts);

		if (_fusedStep && TryFusedUpdate(replayable, firstCorrection, secondCorrection))
			return;
	}

	for (size_t i = 0; i < _parameters.size(); ++i) {
		Tensor& param = _parameters[i];
		const Tensor gradient = param.grad();
		if (!gradient.defined())
			continue;
		State& state = _states[i];

		Tensor denom, direction;

		if (_deviceSteps.defined()) {
			denom = (state.secondMoment / secondCorrection[i]).sqrt_().add_(_epsilon);
			direction = state.firstMoment / firstCorrection[i];
		} else {
			if (!state.firstMoment.defined()) {
				state.firstMoment = torch::zeros_like(param);
				state.secondMoment = torch::zeros_like(param);
			}

			state.firstMoment.mul_(BETA1).add_(gradient, 1 - BETA1);
			state.secondMoment.mul_(BETA2).addcmul_(gradient, gradient, 1 - BETA2);
			++state.steps;
			denom = (state.secondMoment / BiasCorrection(BETA2, state.steps)).sqrt_().add_(_epsilon);
			direction = state.firstMoment / BiasCorrection(BETA1, state.steps);
		}

		const bool matrix = IsMatrix(param);

		if (matrix) {
			direction = direction / denom;

			// Replay can cross warm-up without recapture. Eager updates already know whether a basis exists.
			const bool useDeviceFlag = replayable && state.filterReady.defined();

			if (_config.floor < 1 && (useDeviceFlag || state.basisA.gain.defined())) {
				const Tensor input = direction.to(state.basisA.leftFilter.scalar_type());
				const Tensor filtered = (0.5 * (state.basisA.Filter(input) + state.basisB.Filter(input))).to(direction.scalar_type());
				const auto blend = direction * _config.floor + filtered * (1 - _config.floor);
				direction = useDeviceFlag ? torch::where(state.filterReady, blend, direction) : blend;
			}

			if (_deviceRate.defined())
				param.sub_(direction * _deviceRate);
			else
				param.add_(direction, -_learningRate);
		} else {
			if (_config.floor < 1 && state.coordinateGain.defined() && (replayable || state.statistics.samples - 1 >= _config.warmup))
				direction = direction * (_config.floor + (1 - _config.floor) * state.coordinateGain).to(direction.scalar_type());
			if (_deviceRate.defined())
				param.sub_((direction / denom) * _deviceRate);
			else
				param.addcdiv_(direction, denom, -_learningRate);
		}
	}
}

bool WienerAdam::TryFusedUpdate(bool replayable, const Tensor& firstCorrection, const Tensor& secondCorrection) {
	std::vector<WienerStepParameter> steps;
	std::vector<WienerBlendParameter> blends;
	std::vector<const State*> filtered;

	for (size_t i = 0; i < _parameters.size(); ++i) {
		const Tensor& param = _parameters[i];
		if (!param.grad().defined())
			continue;

		const State& state = _states[i];
		WienerStepParameter step{
			.parameter = param,
			.firstMoment = state.firstMoment,
			.secondMoment = state.secondMoment,
			.slot = static_cast<int64_t>(i),
		};

		if (IsMatrix(param)) {
			// The same conditions as ApplyUpdate's LibTorch path.
			const bool useDeviceFlag = replayable && state.filterReady.defined();

			if (_config.floor < 1 && (useDeviceFlag || state.basisA.gain.defined())) {
				for (const Basis* basis : {&state.basisA, &state.basisB})
					if (basis->leftFilter.scalar_type() != param.scalar_type() || basis->rightFilter.scalar_type() != param.scalar_type())
						return false;

				step.kind = WienerStepKind::MATRIX_TO_FILTER;
				step.direction = torch::empty_like(param, at::MemoryFormat::Contiguous);
				step.ready = useDeviceFlag ? state.filterReady : Tensor();
				blends.push_back({.parameter = param, .direction = step.direction, .ready = step.ready});
				filtered.push_back(&state);
			} else {
				step.kind = WienerStepKind::MATRIX;
			}
		} else if (_config.floor < 1 && state.coordinateGain.defined() && (replayable || state.statistics.samples - 1 >= _config.warmup)) {
			step.kind = WienerStepKind::VECTOR_WITH_GAIN;
			step.gain = state.coordinateGain;
		}

		steps.push_back(std::move(step));
	}

	if (!CanRunWienerStep(steps, firstCorrection, secondCorrection, _deviceRate))
		return false;

	RunWienerDirections(steps, firstCorrection, secondCorrection, _deviceRate, _epsilon, _config.floor);

	for (size_t k = 0; k < blends.size(); ++k) {
		blends[k].filteredA = filtered[k]->basisA.Filter(blends[k].direction);
		blends[k].filteredB = filtered[k]->basisB.Filter(blends[k].direction);
	}

	RunWienerBlend(blends, _deviceRate, _config.floor);
	return true;
}

void WienerAdam::ReportMetrics(Report& report) const {
	std::vector<Tensor> matrixGains, vectorMeans;
	for (const State& state : _states) {
		if (state.basisA.gain.defined()) {
			matrixGains.push_back(state.basisA.gain);
			matrixGains.push_back(state.basisB.gain);
		}

		if (state.statistics.samples - 1 >= _config.warmup && state.coordinateGain.defined())
			vectorMeans.push_back(state.coordinateGain.mean());
	}

	report["Debug/Wiener Measurements"] = _measurements;
	report["Debug/Wiener Ready Matrices"] = matrixGains.size() / 2;
	if (matrixGains.empty()) {
		report.data.erase("Optimizer/Wiener Mean Gain");
		report.data.erase("Optimizer/Wiener Gain EffRank");
		report.data.erase("Optimizer/Wiener Max Gain");
	} else {
		// Each basis has only min(rows, columns) gains. One bulk read avoids synchronizing CUDA for every reduction.
		const Tensor packed = torch::cat(matrixGains).cpu();
		const double* next = packed.data_ptr<double>();
		double mean = 0, maxGain = 0, rank = 0;
		for (const Tensor& basis : matrixGains) {
			const size_t count = static_cast<size_t>(basis.numel());
			double sum = 0, squared = 0;
			for (double gain : std::span(next, count)) {
				sum += gain;
				squared += gain * gain;
				maxGain = std::max(maxGain, gain);
			}
			mean += sum / count;
			rank += squared > 0 ? sum * sum / squared : 0;
			next += count;
		}

		report["Optimizer/Wiener Mean Gain"] = mean / matrixGains.size();
		report["Optimizer/Wiener Gain EffRank"] = rank / matrixGains.size();
		report["Optimizer/Wiener Max Gain"] = maxGain;
	}

	if (vectorMeans.empty())
		report.data.erase("Debug/Wiener Vec Mean Gain");
	else
		report["Debug/Wiener Vec Mean Gain"] = torch::stack(vectorMeans).mean(torch::kDouble).item<double>();
}
