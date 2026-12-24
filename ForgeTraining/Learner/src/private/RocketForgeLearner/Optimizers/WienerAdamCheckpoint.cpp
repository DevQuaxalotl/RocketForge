#include "WienerAdam.h"

#include <torch/serialize/input-archive.h>
#include <torch/serialize/output-archive.h>

using namespace RocketForge;
using torch::serialize::InputArchive;
using torch::serialize::OutputArchive;

namespace {
	constexpr int64_t ARCHIVE_VERSION = 1;

	// A missing key means the archive was saved before pending samples were stored; the save converter adds it.
	// The name can't change without breaking saved files.
	constexpr const char* PENDING_COUNT_KEY = "pending_count_v1";

	c10::IValue ReadValue(InputArchive& archive, const char* key) {
		c10::IValue value;
		archive.read(key, value);
		return value;
	}

	torch::Tensor ReadTensor(InputArchive& archive, const char* key, at::IntArrayRef shape, torch::ScalarType dtype) {
		torch::Tensor tensor;
		archive.read(key, tensor);
		TORCH_CHECK(tensor.sizes() == shape && tensor.scalar_type() == dtype, "Invalid Wiener optimizer tensor: ", key);
		return tensor;
	}
}

void WienerAdam::Save(const std::filesystem::path& path) {
	OutputArchive archive;
	archive.write("wiener_version", ARCHIVE_VERSION);
	archive.write("parameters", static_cast<int64_t>(_states.size()));
	archive.write("measurements", _measurements);
	archive.write("horizon", _config.horizon);
	archive.write("lag", _config.lag);

	const auto counts = _deviceSteps.defined() ? _deviceSteps.cpu() : torch::Tensor();
	for (size_t i = 0; i < _states.size(); ++i) {
		OutputArchive entry;
		const State& state = _states[i];
		const Statistics& statistics = state.statistics;
		entry.write("shape", _parameters[i].sizes().vec());
		const int64_t steps = counts.defined() ? counts.data_ptr<int64_t>()[i] : state.steps;
		entry.write("steps", steps);
		entry.write(PENDING_COUNT_KEY, static_cast<int64_t>(state.pending.size()));
		for (size_t j = 0; j < state.pending.size(); ++j)
			entry.write("pending_" + std::to_string(j), state.pending[j]);
		entry.write("samples", statistics.samples);

		if (steps) {
			entry.write("first", state.firstMoment);
			entry.write("second", state.secondMoment);
		}

		if (statistics.samples) {
			entry.write("mean_a", statistics.meanA);

			if (statistics.meanB.defined()) {
				entry.write("mean_b", statistics.meanB);
				entry.write("left_noise", statistics.leftNoise);
				entry.write("right_noise", statistics.rightNoise);
				entry.write("energy", statistics.noiseEnergy);
			} else {
				entry.write("variance", statistics.variance);
			}
		}

		archive.write(std::to_string(i), entry);
	}

	archive.save_to(path.string());
}

bool WienerAdam::Load(const std::filesystem::path& path, const torch::Device& device) {
	torch::NoGradGuard guard;
	InputArchive archive;
	archive.load_from(path.string(), device);

	c10::IValue version;
	TORCH_CHECK(
		archive.try_read("wiener_version", version) && version.toInt() == ARCHIVE_VERSION,
		"Wiener optimizer archive version differs"
	);
	TORCH_CHECK(
		ReadValue(archive, "parameters").toInt() == static_cast<int64_t>(_parameters.size()),
		"Wiener optimizer parameter count differs"
	);

	const int64_t measurements = ReadValue(archive, "measurements").toInt();
	TORCH_CHECK(measurements >= 0, "Wiener optimizer measurement count is negative");
	TORCH_CHECK(ReadValue(archive, "horizon").toDouble() == _config.horizon, "Wiener horizon differs");
	TORCH_CHECK(ReadValue(archive, "lag").toInt() == _config.lag, "Wiener lag differs");

	// Counts are checked against each other so a restored filter never claims more history than the archive holds:
	// every sample came from a step, and the pending queue holds at most lag measured steps that aren't samples yet.
	std::vector<State> restored(_parameters.size());
	std::vector<Refresh> refreshes;
	for (size_t i = 0; i < restored.size(); ++i) {
		InputArchive entry;
		archive.read(std::to_string(i), entry);
		const torch::Tensor& param = _parameters[i];
		TORCH_CHECK(ReadValue(entry, "shape").toIntVector() == param.sizes().vec(), "Wiener optimizer parameter ", i, " shape differs");

		State& state = restored[i];
		Statistics& statistics = state.statistics;
		state.steps = ReadValue(entry, "steps").toInt();
		statistics.samples = ReadValue(entry, "samples").toInt();
		TORCH_CHECK(
			statistics.samples >= 0 && state.steps >= statistics.samples && measurements >= statistics.samples,
			"Wiener optimizer parameter ",
			i,
			" has inconsistent step and sample counts"
		);

		if (state.steps) {
			state.firstMoment = ReadTensor(entry, "first", param.sizes(), param.scalar_type());
			state.secondMoment = ReadTensor(entry, "second", param.sizes(), param.scalar_type());
		}

		InitializeDeviceState(state, param);

		c10::IValue pending;
		TORCH_CHECK(
			entry.try_read(PENDING_COUNT_KEY, pending),
			"Wiener optimizer archive has no pending-sample count; ForgeConsoleTrainer upgrade-saves adds it"
		);
		const int64_t count = pending.toInt();
		TORCH_CHECK(
			count >= 0 && count <= _config.lag && count <= state.steps - statistics.samples && count <= measurements - statistics.samples,
			"Wiener optimizer parameter ",
			i,
			" has an inconsistent pending-sample count"
		);

		const bool matrix = IsMatrix(param);
		for (int64_t j = 0; j < count; ++j) {
			const std::string key = "pending_" + std::to_string(j);
			state.pending.push_back(ReadTensor(entry, key.c_str(), param.sizes(), PendingType(matrix)));
		}

		if (!statistics.samples)
			continue;

		statistics.meanA = ReadTensor(entry, "mean_a", param.sizes(), torch::kFloat);
		if (matrix) {
			statistics.meanB = ReadTensor(entry, "mean_b", param.sizes(), torch::kFloat);
			statistics.leftNoise = ReadTensor(entry, "left_noise", {param.size(0), param.size(0)}, torch::kFloat);
			statistics.rightNoise = ReadTensor(entry, "right_noise", {param.size(1), param.size(1)}, torch::kFloat);
			statistics.noiseEnergy = ReadTensor(entry, "energy", {}, torch::kDouble);
		} else {
			statistics.variance = ReadTensor(entry, "variance", param.sizes(), torch::kFloat);
		}

		refreshes.push_back({.index = i, .matrix = matrix, .statistics = statistics});
	}

	// A refresh prepared from the replaced statistics would not match the restored lag queues.
	if (_next.valid())
		_next.wait();
	_next = {};

	Prepare(refreshes);

	Copies filters;
	for (Refresh& refresh : refreshes)
		Commit(restored[refresh.index], refresh, filters);
	filters.Run();

	if (_deviceSteps.defined()) {
		std::vector<int64_t> counts;
		for (const State& state : restored)
			counts.push_back(state.steps);
		_deviceSteps.copy_(torch::tensor(counts, torch::kLong));
	}

	_states = std::move(restored);
	_measurements = measurements;
	return true;
}
