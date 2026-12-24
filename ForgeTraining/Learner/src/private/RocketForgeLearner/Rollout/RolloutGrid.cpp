#include "RolloutGrid.h"
#include <RocketForgeLearner/LearnerIteration.h>

using namespace RocketForge;

namespace {
	template <typename T>
	void CopyToHost(std::vector<T>& destination, const torch::Tensor& source) {
		const torch::Tensor host = source.contiguous().cpu();
		const T* first = host.data_ptr<T>();
		destination.assign(first, first + host.numel());
	}
}

RocketForge::RolloutGrid::RolloutGrid(int players, int obsSize, int actionCount, const torch::Device& device) : columns(players) {
	const torch::TensorOptions options = torch::TensorOptions().device(device);
	states = torch::empty({columns, 0, obsSize}, options.dtype(torch::kFloat));
	masks = torch::empty({columns, 0, actionCount}, options.dtype(torch::kUInt8));
	logProbs = torch::empty({columns, 0}, options.dtype(torch::kFloat));
	entropies = torch::empty({columns, 0}, options.dtype(torch::kFloat));
	if (!device.is_cpu())
		actions = torch::empty({columns, 0}, options.dtype(torch::kLong));
}

void RocketForge::RolloutGrid::Begin(int64_t length, const Fields& fields) {
	// Only the time dimension can change when the opponent pool gains or loses eligible versions.
	if (length != steps) {
		states.resize_({columns, length, states.size(2)});
		masks.resize_({columns, length, masks.size(2)});
		logProbs.resize_({columns, length});
		entropies.resize_({columns, length});
		if (!states.is_cpu())
			actions.resize_({columns, length});
		steps = length;
	}

	const int64_t count = steps * columns;

	rows.actions.resize(count);
	rows.rewards.resize(count);
	rows.terminals.resize(count);
	rows.cuts.resize(count);
	rows.valid.resize(count);
	rows.playerCounts.resize(count);
	rows.arenaIndices.resize(fields.arenaIndices ? count : 0);
	rows.headRewards.resize(count * fields.rewardHeads);

	for (auto& [name, label] : labels) {
		label.values.resize_({columns, steps});
		label.data = label.values.data_ptr<float>();
	}

	rows.touches.resize(fields.reachGate ? count : 0);
	rows.opponentRows.resize(fields.reachGate ? count : 0);
	rows.positiveMarked.resize(fields.positiveMarked ? count : 0);
	rows.rowSteps.resize(fields.rowKeys ? count : 0);
	rows.rowPlayers.resize(fields.rowKeys ? count : 0);

	rows.nextStates.clear();
	rows.reachMoved.clear();
	rows.reachGoals.clear();
	rows.reachFactors = torch::Tensor();
	validIndices = deviceValidIndices = torch::Tensor();
}

void RocketForge::RolloutGrid::DeclareLabel(RocketForge::RolloutLabel label) {
	TORCH_CHECK(!label.name.empty() && label.read, "Incomplete rollout label");
	const bool inserted = labels.emplace(label.name, LabelStorage{label, torch::empty({0}, torch::kFloat)}).second;
	TORCH_CHECK(inserted, "Duplicate rollout label: ", label.name);
}

std::vector<RocketForge::GoalCriticRow> RocketForge::RolloutGrid::GoalRows(const torch::Tensor& indices) const {
	const auto entry = labels.find(RocketForge::GoalCritic::Label().name);
	if (entry == labels.end())
		return {};

	const int64_t count = indices.defined() ? indices.numel() : columns * steps;
	const int64_t* selected = indices.defined() ? indices.data_ptr<int64_t>() : nullptr;
	std::vector<GoalCriticRow> result;
	result.reserve(count);

	for (int64_t i = 0; i < count; ++i) {
		const int64_t row = selected ? selected[i] : i;
		const int64_t column = row / steps;
		const uint64_t key = (firstStep + row % steps) * arenaCount + columnArena[column];
		result.push_back({key, entry->second.data[row], columnTeam[column] == RocketSim::Team::ORANGE});
	}

	return result;
}

torch::Tensor RocketForge::RolloutGrid::LabelValues(const std::string& name, const torch::Tensor& indices) const {
	const auto entry = labels.find(name);
	TORCH_CHECK(entry != labels.end(), "The rollout grid has no label named ", name);
	const torch::Tensor flat = entry->second.values.view({-1});

	return indices.defined() ? flat.index_select(0, indices) : flat.clone();
}

void RocketForge::RolloutGrid::RowKeys(const torch::Tensor& indices, torch::Tensor& arenaSteps, torch::Tensor& orange) const {
	const int64_t count = indices.defined() ? indices.numel() : columns * steps;
	const int64_t* selected = indices.defined() ? indices.data_ptr<int64_t>() : nullptr;
	arenaSteps = torch::empty({count}, torch::kInt64);
	orange = torch::empty({count}, torch::kUInt8);
	int64_t* key = arenaSteps.data_ptr<int64_t>();
	uint8_t* team = orange.data_ptr<uint8_t>();

	for (int64_t i = 0; i < count; ++i) {
		const int64_t row = selected ? selected[i] : i;
		const int64_t column = row / steps;
		key[i] = static_cast<int64_t>((firstStep + row % steps) * arenaCount + columnArena[column]);
		team[i] = columnTeam[column] == RocketSim::Team::ORANGE;
	}
}

int64_t RocketForge::RolloutGrid::Finish() {
	// Host actions include the final static-opponent cadence override.
	const torch::Tensor hostActions = torch::from_blob(rows.actions.data(), {columns, steps}, torch::kLong);
	const bool nonBlocking = true;
	if (states.is_cpu())
		actions = hostActions;
	else
		actions.copy_(hostActions, nonBlocking);

	const int64_t width = states.size(2);
	const int64_t cuts = static_cast<int64_t>(rows.nextStates.size()) / width;

	if (cuts && !states.is_cpu()) {
		if (!cutStates.defined() || cutStates.size(0) < cuts)
			cutStates = torch::empty({cuts, width}, states.options());
		cutStates.narrow(0, 0, cuts).copy_(torch::from_blob(rows.nextStates.data(), {cuts, width}, torch::kFloat), nonBlocking);
	}

	// Preserve a view for self-play. Mixed ownership uses one index for every consumer, in the same column order.
	if (std::find(rows.valid.begin(), rows.valid.end(), uint8_t{0}) != rows.valid.end()) {
		validIndices = torch::from_blob(rows.valid.data(), {columns * steps}, torch::kUInt8).nonzero().flatten();
		deviceValidIndices = validIndices.to(states.device(), nonBlocking);
		return validIndices.numel();
	}

	return columns * steps;
}

torch::Tensor RocketForge::RolloutGrid::Select(const torch::Tensor& flat) const {
	return validIndices.defined() ? flat.index_select(0, flat.is_cpu() ? validIndices : deviceValidIndices) : flat;
}

RolloutTrajectory RocketForge::RolloutGrid::Snapshot() const {
	// Only the diagnostic callbacks need an owning CPU copy of the full observation and policy fields.
	RolloutTrajectory snapshot = rows;
	if (!labels.empty())
		snapshot.goalRows = GoalRows();
	CopyToHost(snapshot.states, states);
	CopyToHost(snapshot.actionMasks, masks);
	CopyToHost(snapshot.logProbs, logProbs);
	return snapshot;
}

RolloutTensors RocketForge::RolloutGrid::DiagnosticTensors(const RolloutTensors& tensors) const {
	RolloutTensors result = tensors;
	const torch::Tensor learnerStates = Select(tensors.states);
	const torch::Tensor learnerMasks = Select(tensors.actionMasks);
	result.states = learnerStates.cpu();
	result.actionMasks = learnerMasks.cpu();
	result.actions = Select(tensors.actions).cpu();
	result.logProbs = Select(tensors.logProbs).cpu();
	result.entropies = Select(tensors.entropies).cpu();

	if (tensors.deviceStates.defined()) {
		result.deviceStates = learnerStates;
		result.deviceActionMasks = learnerMasks;
	}

	// The callback sees contiguous learner rows, so physical grid indices no longer apply.
	result.validIndices = result.trainingIndices = result.validMask = torch::Tensor();
	return result;
}
