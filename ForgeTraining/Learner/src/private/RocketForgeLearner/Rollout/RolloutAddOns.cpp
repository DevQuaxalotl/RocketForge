#include "RolloutAddOns.h"
#include <RocketForgeLearner/Opponents/OpponentSlots.h>
#include "RolloutRewardHeads.h"
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnSet.h>
#include <RocketForgeLearner/AddOns/Reachability/Reachability.h>
#include <RLGymCPP/ThreadPool.h>
#include <algorithm>

using namespace RocketForge;
using namespace RLGC;
using RocketSim::Team;

namespace RocketForge {
	// Each consumer runs on the same rows that the main critic used for its targets.
	class RolloutConsumer {
	public:
		virtual ~RolloutConsumer() = default;

		virtual void AddRewards(const CollectedRollout&, RolloutTensors&, const RolloutValues&, Report&) const {}

		virtual void StoreRows(const RolloutTensors&, const RolloutAdvantages&, ExperienceBuffer&) const {}

		virtual void Prepare(const RolloutTensors&, const RolloutAdvantages&, ExperienceBuffer&, Report&) const {}

		virtual void Adjust(const CollectedRollout&, const RolloutTensors&, const RolloutValues&, RolloutAdvantages&, Report&) const {}

		/** True asks the advantage stage for the per-row rewards in the critic's scaled units. */
		virtual bool NeedsScaledRewards() const { return false; }
	};
}

namespace {
	// Building one player's segment targets takes a few microseconds, so a job takes several players.
	constexpr size_t CUT_PLAYERS_PER_JOB = 16;

	class EntropyRows final : public RolloutConsumer {
		torch::Device _device;

	public:
		explicit EntropyRows(torch::Device device) : _device(device) {}

		void StoreRows(const RolloutTensors& tensors, const RolloutAdvantages& result, ExperienceBuffer& experience) const override {
			// The controller admits only returns whose normalization was fitted before this rollout.
			experience.data.arenaIndices = torch::Tensor();
			experience.data.playerCounts = torch::Tensor();

			if (result.returnScaleReady) {
				experience.data.arenaIndices = tensors.arenaIndices.to(_device, torch::kInt64);
				if (tensors.playerCounts.defined())
					experience.data.playerCounts = tensors.playerCounts.to(_device, torch::kInt64);
			}
		}
	};

	class ReachRows final : public RolloutConsumer {
		torch::Device _device;

	public:
		explicit ReachRows(torch::Device device) : _device(device) {}

		void StoreRows(const RolloutTensors& tensors, const RolloutAdvantages&, ExperienceBuffer& experience) const override {
			const bool nonBlocking = false, copy = true;
			experience.data.reachGoals = tensors.reachGoals.to(_device, torch::kFloat32, nonBlocking, copy);
			experience.data.reachBallMoved = tensors.reachMoved.to(_device, torch::kUInt8, nonBlocking, copy);
			experience.data.reachValid = experience.data.reachBallMoved.ne(INVALID_REACH_SEGMENT);
		}
	};

	class ImitationRows final : public RolloutConsumer {
		PPOLearner& _learner;

	public:
		explicit ImitationRows(PPOLearner& learner) : _learner(learner) {}

		bool NeedsScaledRewards() const override { return true; }

		void Prepare(
			const RolloutTensors& tensors,
			const RolloutAdvantages& advantages,
			ExperienceBuffer& experience,
			Report& report
		) const override {
			const torch::Tensor& bootstrapStates = _learner.device.is_cpu() ? tensors.nextTruncStates : tensors.deviceNextTruncStates;

			_learner.PrepareSelfImitation(
				experience.data,
				advantages.targetValues,
				advantages.combinedValues,
				advantages.scaledRewards,
				tensors.terminals,
				bootstrapStates,
				report,
				tensors.trainingIndices
			);
		}
	};

	class GoalRows final : public RolloutConsumer {
		GoalCritic& _goal;

	public:
		explicit GoalRows(GoalCritic& goal) : _goal(goal) {}

		void Adjust(
			const CollectedRollout& rollout,
			const RolloutTensors& tensors,
			const RolloutValues& values,
			RolloutAdvantages& advantages,
			Report& report
		) const override {
			const std::vector<GoalCriticRow> rows = rollout.grid.GoalRows(tensors.validIndices);
			advantages.goalTargets =
				_goal.Prepare(rows, tensors.terminals, values.goalValues, values.goalTruncValues, advantages.advantages, report);
		}
	};

	// Runs after RocketForge's own consumers, so a bot's add-ons see the advantages those have already changed.
	class AddOnRows final : public RolloutConsumer {
		TrainingAddOnSet& _addOns;
		const PPOLearner& _learner;

	public:
		AddOnRows(TrainingAddOnSet& addOns, const PPOLearner& learner) : _addOns(addOns), _learner(learner) {}

		void AddRewards(
			const CollectedRollout& rollout,
			RolloutTensors& tensors,
			const RolloutValues& values,
			Report& report
		) const override {
			if (_addOns.AddsRewards())
				_addOns.AddRewards(SourceFor(rollout, tensors, values), tensors.rewards, report);
		}

		void Adjust(
			const CollectedRollout& rollout,
			const RolloutTensors& tensors,
			const RolloutValues& values,
			RolloutAdvantages& advantages,
			Report& report
		) const override {
			const AddOnRolloutSource source = SourceFor(rollout, tensors, values);
			advantages.addOnColumns =
				_addOns.PrepareRollout(source, advantages.returnScale, advantages.advantages, advantages.trains, report);
		}

	private:
		// The source reads the arguments when its functions are called, so it must not outlive them.
		AddOnRolloutSource SourceFor(const CollectedRollout& rollout, const RolloutTensors& tensors, const RolloutValues& values) const {
			torch::Tensor arenaSteps, orange;
			rollout.grid.RowKeys(tensors.validIndices, arenaSteps, orange);

			// The grid keeps the rows of cars that don't train, which the add-ons don't see.
			const auto trainingRows = [&](const torch::Tensor& field) {
				return [&tensors, field] {
					return tensors.trainingIndices.defined() ? field.index_select(0, tensors.trainingIndices) : field;
				};
			};
			const auto truncObs = [&tensors] {
				return tensors.deviceNextTruncStates.defined() ? tensors.deviceNextTruncStates : tensors.nextTruncStates;
			};
			const auto obs = trainingRows(tensors.states);
			const auto actionMasks = trainingRows(tensors.actionMasks);

			return {
				.label = [&rollout, &tensors](const std::string& name) { return rollout.grid.LabelValues(name, tensors.validIndices); },
				.terminals = tensors.terminals,
				.arenaSteps = arenaSteps,
				.orange = orange,
				.rewards = tensors.rewards,
				.obs = obs,
				.truncObs = truncObs,
				.actions = trainingRows(tensors.actions),
				.actionMasks = actionMasks,
				.logProbs = trainingRows(tensors.logProbs),
				.policyProbs = [this, obs, actionMasks] { return _learner.InferPolicyProbs(obs(), actionMasks()); },
				.values = values.addOnValues,
				.truncValues = values.addOnTruncValues
			};
		}
	};

	/** For each row, which of its arena's reward heads the reach gate may scale. */
	torch::Tensor GatedHeads(const EnvSet& env, const torch::Tensor& rowArenas) {
		const RewardHeadLayout& layout = *env.rewardHeadLayout;
		const int64_t numArenas = static_cast<int64_t>(env.rewards.size());
		torch::Tensor selected = torch::zeros({numArenas, layout.GetNumHeads()}, torch::kUInt8);
		auto table = selected.accessor<uint8_t, 2>();

		for (int arena = 0; arena < numArenas; ++arena)
			for (int reward = 0; reward < env.rewards[arena].size(); ++reward)
				table[arena][layout.GetHeadIndex(arena, reward)] = env.rewards[arena][reward].reachGated;

		return selected.index_select(0, rowArenas.to(torch::kInt64));
	}
}

RolloutAddOns::~RolloutAddOns() {
	if (_reachMass)
		_envSet.SetRewardObserver(nullptr);
}

RolloutAddOns::RolloutAddOns(Learner& learner, OpponentSlots& opponents, RolloutGrid& grid) :
		_learner(learner),
		_ppo(learner.TrainingAlgorithm()),
		_config(learner.Config()),
		_envSet(learner.Envs()),
		_opponents(opponents),
		_grid(grid) {
	if (_ppo.entropyController)
		_consumers.emplace_back(std::make_unique<EntropyRows>(_ppo.device));
	if (_ppo.reach)
		_consumers.emplace_back(std::make_unique<ReachRows>(_ppo.device));

	// The decomposed critic gates its unweighted heads instead, which the EnvSet already records.
	if (_ppo.reach && _config.PPO().useReachability->gateEnabled && !_config.critic.decomposed.enabled && HasReachGatedRewards(_envSet)) {
		_reachMass = std::make_unique<ReachRewardMass>(_envSet.state.numPlayers);
		_envSet.SetRewardObserver(_reachMass.get());
	}

	if (_config.Algorithm() == LearnerAlgorithm::PPO && _config.PPO().useSelfImitation)
		_consumers.emplace_back(std::make_unique<ImitationRows>(_ppo));

	if (_ppo.Goal()) {
		_goalLabel = _ppo.Goal()->Label();
		_consumers.emplace_back(std::make_unique<GoalRows>(*_ppo.Goal()));
	}

	if (TrainingAddOnSet* addOns = _ppo.CustomAddOns()) {
		_addOnLabels = addOns->Labels();
		_consumers.emplace_back(std::make_unique<AddOnRows>(*addOns, _ppo));
	}
}

void RolloutAddOns::DeclareLabels() {
	if (_goalLabel)
		_grid.DeclareLabel(*_goalLabel);

	for (const RolloutLabel& label : _addOnLabels)
		_grid.DeclareLabel(label);
}

bool RolloutAddOns::NeedsArenaIndices() const {
	return _envSet.rewardHeadLayout || _ppo.entropyController;
}

bool RolloutAddOns::NeedsScaledRewards() const {
	return std::any_of(_consumers.begin(), _consumers.end(), [](const auto& consumer) { return consumer->NeedsScaledRewards(); });
}

bool RolloutAddOns::NeedsSegments() const {
	return _ppo.reach != nullptr;
}

bool RolloutAddOns::WritesRows() const {
	return _scoreReach || !_grid.labels.empty();
}

RolloutGrid::Fields RolloutAddOns::Fields(bool recordRowKeys) {
	_scoreReach = _ppo.reach &&
		((_config.PPO().useReachability->gateEnabled && HasReachGatedRewards(_envSet)) ||
		 (_config.PPO().useReachability->diagnosticInterval > 0 &&
		  _learner.TotalIterations() % _config.PPO().useReachability->diagnosticInterval == 0));
	return {
		.rewardHeads = _envSet.rewardHeadLayout ? _envSet.rewardHeadLayout->GetNumHeads() : 0,
		.arenaIndices = NeedsArenaIndices(),
		.reachGate = _scoreReach,
		.positiveMarked = _scoreReach && _reachMass,
		.rowKeys = recordRowKeys
	};
}

void RolloutAddOns::ObservePlayer(int playerIdx, RolloutTrajectory& column) const {
	const int arena = _opponents.ArenaForPlayer(playerIdx);
	const GameState& state = _envSet.state.gameStates[arena];
	const Player& player = state.players[playerIdx - _envSet.state.arenaPlayerStartIdx[arena]];
	const bool carStateHead = _config.PPO().useReachability->carStateHead;
	column.segmentGoals.push_back(AchievedGoals::FromPlayer(player, state, carStateHead));
}

void RolloutAddOns::WriteRow(
	int arena,
	int playerIdx,
	size_t row,
	int64_t stepsPerColumn,
	std::optional<Team> concedingTeam,
	RolloutTrajectory& trajectory
) const {
	auto store = [&](auto& field, auto value) { field[row] = value; };

	if (_scoreReach) {
		const GameState& state = _envSet.state.gameStates[arena];
		const int first = _envSet.state.arenaPlayerStartIdx[arena];
		const Player& player = state.players[playerIdx - first];
		int opponent = -1;
		bool opponentTouch = false;

		for (int i = 0; i < state.players.size(); ++i) {
			if (state.players[i].team == player.team)
				continue;
			if (opponent < 0)
				opponent = first + i;
			opponentTouch |= state.players[i].ballTouchedStep;
		}

		// Columns retain every car in learner format until the gate has read its same-step opponent.
		// The step comes from row, since staggered workers write a step the grid has already moved past.
		const int column = opponent < 0 ? playerIdx : opponent;
		const int64_t step = static_cast<int64_t>(row) % stepsPerColumn;
		store(trajectory.opponentRows, static_cast<int64_t>(column) * stepsPerColumn + step);
		store(trajectory.touches, ReachTouch{player.ballTouchedStep, opponentTouch, opponent >= 0});
		if (_reachMass)
			store(trajectory.positiveMarked, _reachMass->Positive(playerIdx));
	}

	if (!_grid.labels.empty()) {
		const GameState& state = _envSet.state.gameStates[arena];
		const Player& player = state.players[playerIdx - _envSet.state.arenaPlayerStartIdx[arena]];

		for (const auto& [name, label] : _grid.labels)
			label.data[row] = label.declaration.read(player, state, concedingTeam);
	}
}

void RocketForge::RolloutAddOns::FinishSegment(int player, RolloutTrajectory& column) {
	if (CloseSegment(player, column, _grid.Row(player)))
		SeedClosedSegment(column);
}

bool RocketForge::RolloutAddOns::CloseSegment(int player, RolloutTrajectory& column, int64_t row) {
	const size_t begin = column.closedSegments.empty() ? 0 : column.closedSegments.back().end;
	const size_t rows = column.segmentGoals.size() - begin;
	if (!rows)
		return false;

	const auto validEnd = _grid.rows.valid.begin() + row + 1;
	const bool trains = std::any_of(validEnd - rows, validEnd, [](uint8_t flag) { return flag != 0; });

	if (trains) {
		const int arena = _opponents.ArenaForPlayer(player);
		const GameState& state = _envSet.state.gameStates[arena];
		const Player& finalPlayer = state.players[player - _envSet.state.arenaPlayerStartIdx[arena]];
		column.segmentGoals.push_back(AchievedGoals::FromPlayer(finalPlayer, state, _config.PPO().useReachability->carStateHead));
	}

	column.closedSegments.push_back({column.segmentGoals.size(), std::nullopt});
	return trains;
}

void RocketForge::RolloutAddOns::SeedClosedSegment(RolloutTrajectory& column) {
	auto& stream = _ppo.reach->state;
	column.closedSegments.back().seed = stream.seed + stream.segments++;
}

void RocketForge::RolloutAddOns::CutSegments(std::span<RolloutTrajectory> columns, RolloutTrajectory& staged) {
	for (size_t player = 0; player < columns.size(); ++player)
		FinishSegment(static_cast<int>(player), columns[player]);

	const bool carState = _config.PPO().useReachability->carStateHead;
	const size_t width = carState ? 18 : 12;
	const size_t steps = _grid.steps;
	staged.reachMoved.resize(columns.size() * steps);
	staged.reachGoals.resize(staged.reachMoved.size() * width);

	// Seeds follow the order segments closed. Workers own disjoint output columns and never grow the shared arrays.
	const auto writeColumn = [&](size_t player) {
		const RolloutTrajectory& column = columns[player];
		const std::span<const AchievedGoals> achieved = column.segmentGoals;
		size_t begin = 0, row = player * steps;

		for (const ClosedReachSegment& segment : column.closedSegments) {
			const auto states = achieved.subspan(begin, segment.end - begin);
			const size_t rows = segment.seed ? states.size() - 1 : states.size();
			auto goals = std::span(staged.reachGoals).subspan(row * width, rows * width);
			auto moved = std::span(staged.reachMoved).subspan(row, rows);

			if (segment.seed) {
				std::mt19937_64 random(*segment.seed);
				WriteReachTargets(states, _config.tickSkip, carState, random, goals, moved);
			} else {
				std::fill(goals.begin(), goals.end(), 0.f);
				std::fill(moved.begin(), moved.end(), INVALID_REACH_SEGMENT);
			}

			row += rows;
			begin = segment.end;
		}

		RG_ASSERT(row == (player + 1) * steps);
	};

	const int jobs = static_cast<int>((columns.size() + CUT_PLAYERS_PER_JOB - 1) / CUT_PLAYERS_PER_JOB);
	RunJobsAndRethrow(
		[&](int job) {
			const size_t first = static_cast<size_t>(job) * CUT_PLAYERS_PER_JOB;
			const size_t end = std::min(first + CUT_PLAYERS_PER_JOB, columns.size());
			for (size_t player = first; player < end; ++player)
				writeColumn(player);
		},
		jobs
	);
}

void RocketForge::RolloutAddOns::FinishRollout(RolloutTrajectory& rollout, Report& report) {
	if (rollout.touches.empty())
		return;

	RG_NO_GRAD;
	const int64_t allRows = static_cast<int64_t>(rollout.Length());
	std::vector<int64_t> opponents;
	std::vector<int8_t> terminals;
	std::vector<ReachTouch> touches;

	for (int64_t row = 0; row < allRows; ++row) {
		if (!rollout.valid[row])
			continue;

		opponents.push_back(rollout.opponentRows[row]);
		terminals.push_back(rollout.terminals[row]);
		touches.push_back(rollout.touches[row]);
	}

	if (opponents.empty())
		return;

	const torch::Tensor obs = _grid.states.view({allRows, _learner.ObsSize()});
	const torch::Tensor masks = _grid.masks.view({allRows, _learner.NumActions()});
	const torch::Tensor& learnerRows = _grid.deviceValidIndices;

	const torch::Tensor opponentRows = torch::tensor(opponents, torch::kLong).to(obs.device());
	const uint64_t seed = _ppo.reach->state.seed + 2 * _learner.TotalIterations();
	Model* shared = _ppo.Networks().SharedHead();
	const bool scoreAttackedNet = true;
	const Reachability::FixedQuery queries[] = {{learnerRows, scoreAttackedNet, seed}, {opponentRows, !scoreAttackedNet, seed + 1}};
	const std::vector<torch::Tensor> scores = _ppo.reach->FixedScores(shared, obs, masks, queries);
	const auto factors = ReachMultipliers(scores[0], scores[1], touches, terminals, _config.tickSkip, _ppo.reach->state.gate, report);

	if (_config.PPO().useReachability->gateEnabled && HasReachGatedRewards(_envSet) && report["Reach/Beta"] > 0)
		rollout.reachFactors = factors;
}

void RolloutAddOns::ReadFields(RolloutTrajectory& steps, RolloutTensors& tensors, Report& report) const {
	const auto length = static_cast<int64_t>(steps.Length());
	auto host = [&](auto& values, torch::ScalarType dtype, int64_t width = 1) {
		RG_ASSERT(static_cast<int64_t>(values.size()) == length * width);
		const auto shape = width == 1 ? std::vector<int64_t>{length} : std::vector<int64_t>{length, width};
		auto data = torch::from_blob(values.data(), shape, dtype);
		return _grid.Select(data);
	};

	if (_ppo.reach) {
		const int heads = _config.PPO().useReachability->carStateHead ? 3 : 2;
		tensors.reachGoals = host(steps.reachGoals, torch::kFloat, heads * 6).view({tensors.length, heads, 6});
		tensors.reachMoved = host(steps.reachMoved, torch::kUInt8);
	}

	if (!_ppo.reach || !_config.PPO().useReachability->gateEnabled)
		return;

	if (_config.critic.decomposed.enabled) {
		// Adaptive weights changed before the tensors were built, so these are the weights the critic's streams use.
		const torch::Tensor weights = ReadRolloutRewardHeads(_envSet, tensors.arenaIndices).weights;

		if (steps.reachFactors.defined()) {
			const torch::Tensor gated =
				GateHeadRewards(tensors.headRewards, weights, GatedHeads(_envSet, tensors.arenaIndices), steps.reachFactors);
			report["Reach/Mean Reward Removed"] = ((tensors.headRewards - gated) * weights).sum(1).mean().item<float>();
			tensors.headRewards = gated;
		}

		report["Reach/Gated Avg Step Reward"] = (tensors.headRewards * weights).sum(1).mean().item<float>();
		return;
	}

	if (steps.reachFactors.defined() && !steps.positiveMarked.empty()) {
		auto positive = host(steps.positiveMarked, torch::kFloat);
		auto removed = (1.f - steps.reachFactors) * positive;
		tensors.rewards = tensors.rewards - removed;
		report["Reach/Mean Reward Removed"] = removed.mean().item<float>();
	}

	report["Reach/Gated Avg Step Reward"] = tensors.rewards.mean().item<float>();
}

void RolloutAddOns::AddRewards(
	const CollectedRollout& rollout,
	RolloutTensors& tensors,
	const RolloutValues& values,
	Report& report
) const {
	for (const auto& consumer : _consumers)
		consumer->AddRewards(rollout, tensors, values, report);
}

void RolloutAddOns::StoreExperienceRows(
	const RolloutTensors& tensors,
	const RolloutAdvantages& advantages,
	ExperienceBuffer& experience
) const {
	for (const auto& consumer : _consumers)
		consumer->StoreRows(tensors, advantages, experience);
}

void RolloutAddOns::Prepare(
	const RolloutTensors& tensors,
	const RolloutAdvantages& advantages,
	ExperienceBuffer& experience,
	Report& report
) const {
	for (const auto& consumer : _consumers)
		consumer->Prepare(tensors, advantages, experience, report);
}

void RolloutAddOns::AdjustAdvantages(
	const CollectedRollout& rollout,
	const RolloutTensors& tensors,
	const RolloutValues& values,
	RolloutAdvantages& advantages,
	Report& report
) const {
	for (const auto& consumer : _consumers)
		consumer->Adjust(rollout, tensors, values, advantages, report);
}
