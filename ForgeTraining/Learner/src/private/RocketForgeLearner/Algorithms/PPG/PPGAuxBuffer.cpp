#include "PPGAuxBuffer.h"
#include <RocketForgeInference/Networks/ModelNames.h>
#include <torch/serialize.h>

using namespace RocketForge;
using torch::Tensor;

PPGAuxBuffer::PPGAuxBuffer(int interval, int64_t maxPhaseRows) : _interval(interval), _maxPhaseRows(maxPhaseRows) {
	TORCH_CHECK(interval > 0 && maxPhaseRows > 0, "PPG auxiliary buffer needs positive phase and row capacities");
	_phases.reserve(interval);
}

void PPGAuxBuffer::Add(Rows rows) {
	const int64_t count = rows.states.size(0);
	TORCH_CHECK(!Full(), "PPG auxiliary cycle is full");
	TORCH_CHECK(rows.masks.size(0) == count && rows.targets.numel() == count, "PPG auxiliary rows are misaligned");
	rows.targets = rows.targets.reshape({count});
	_phases.push_back(std::move(rows));
	_rows += count;
}

void PPGAuxBuffer::Append(const ExperienceTensors& data) {
	const Tensor indices = data.valid.defined() ? data.valid.nonzero().flatten() : Tensor();

	// The current collector bounds new phases. Restored phases may come from a larger collector.
	const int64_t count = indices.defined() ? indices.numel() : data.states.size(0);
	TORCH_CHECK(count <= _maxPhaseRows, "PPG auxiliary buffer exceeds its rollout capacity");

	auto snapshot = [&](const Tensor& source) {
		if (indices.defined())
			return source.detach().index_select(0, indices).cpu();
		return source.detach().to(torch::kCPU, source.scalar_type(), false, true);
	};
	Add({snapshot(data.states), snapshot(data.actionMasks), snapshot(data.targetValues)});
}

PPGAuxBuffer::Rows PPGAuxBuffer::Gather(const Tensor& indices) const {
	auto select = [](const Rows& phase, const Tensor& index) -> Rows {
		return {phase.states.index_select(0, index), phase.masks.index_select(0, index), phase.targets.index_select(0, index)};
	};
	if (_phases.size() == 1)
		return select(_phases.front(), indices);

	// The auxiliary permutation spans all policy phases. Scatter each slot's rows back into permutation order.
	auto allocate = [&](const Tensor& source) {
		auto shape = source.sizes().vec();
		shape[0] = indices.numel();
		return torch::empty(shape, source.options());
	};
	Rows batch{allocate(_phases.front().states), allocate(_phases.front().masks), allocate(_phases.front().targets)};
	int64_t offset = 0;

	for (const Rows& phase : _phases) {
		const int64_t end = offset + phase.states.size(0);
		const Tensor positions = ((indices >= offset) & (indices < end)).nonzero().flatten();

		if (positions.numel()) {
			const Rows rows = select(phase, indices.index_select(0, positions) - offset);
			batch.states.index_copy_(0, positions, rows.states);
			batch.masks.index_copy_(0, positions, rows.masks);
			batch.targets.index_copy_(0, positions, rows.targets);
		}

		offset = end;
	}

	return batch;
}

void PPGAuxBuffer::Clear() {
	_phases.clear();
	_rows = 0;
}

void PPGAuxBuffer::Save(const std::filesystem::path& folder) const {
	const auto path = folder / PPG_AUX_BUFFER_FILE_NAME;

	if (_phases.empty()) {
		std::filesystem::remove(path);
		return;
	}

	torch::serialize::OutputArchive archive;
	archive.write("cycle", torch::tensor({static_cast<int64_t>(_interval), static_cast<int64_t>(_phases.size())}));

	for (size_t i = 0; i < _phases.size(); ++i) {
		const std::string key = std::to_string(i);
		archive.write("states" + key, _phases[i].states);
		archive.write("masks" + key, _phases[i].masks);
		archive.write("targets" + key, _phases[i].targets);
	}

	archive.save_to(path.string());
}

void PPGAuxBuffer::Load(const std::filesystem::path& folder, int obsSize, int numActions, bool bootstrap) {
	const auto path = folder / PPG_AUX_BUFFER_FILE_NAME;

	if (bootstrap || !std::filesystem::is_regular_file(path)) {
		Clear();
		return;
	}

	torch::serialize::InputArchive archive;
	archive.load_from(path.string(), torch::kCPU);

	Tensor cycle;
	archive.read("cycle", cycle);

	TORCH_CHECK(cycle.dim() == 1 && cycle.numel() == 2 && cycle.scalar_type() == torch::kInt64, "Invalid saved PPG auxiliary cycle");
	const int64_t savedInterval = cycle[0].item<int64_t>();

	TORCH_CHECK(
		savedInterval == _interval,
		"Cannot resume a PPG auxiliary cycle saved with Aux Phase Interval ",
		savedInterval,
		" under Aux Phase Interval ",
		_interval
	);

	const int64_t count = cycle[1].item<int64_t>();
	TORCH_CHECK(count > 0 && count < _interval, "Invalid saved PPG phase count");

	PPGAuxBuffer restored(_interval, _maxPhaseRows);

	for (int i = 0; i < count; ++i) {
		const std::string key = std::to_string(i);

		Rows rows;
		archive.read("states" + key, rows.states);
		archive.read("masks" + key, rows.masks);
		archive.read("targets" + key, rows.targets);

		TORCH_CHECK(
			rows.states.dim() == 2 && rows.states.size(1) == obsSize && rows.masks.dim() == 2 && rows.masks.size(1) == numActions,
			"Saved PPG auxiliary rows do not match the actor"
		);

		restored.Add(std::move(rows));
	}
	*this = std::move(restored);
}
