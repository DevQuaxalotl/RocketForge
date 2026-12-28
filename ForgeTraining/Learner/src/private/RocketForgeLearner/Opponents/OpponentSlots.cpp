#include "OpponentSlots.h"

#include <RocketForgeLearner/Learner.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Util/Timer.h>
#include <RocketForgeInference/Inference/ModelManager.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cmath>
#include <limits>
#include <set>
#include <unordered_map>
#include <utility>

using namespace RLGC;
using RocketSim::Team;
using namespace RocketForge;

namespace {
	constexpr int RECENT_ROWS_PER_SLOT_QUANTUM = 16;
	std::string SanitizeMetricSegment(const std::string& text) {
		std::string result = {};
		bool lastWasSeparator = false;

		for (unsigned char c : text) {
			if (std::isalnum(c)) {
				result.push_back((char)std::tolower(c));
				lastWasSeparator = false;
			} else if (!lastWasSeparator) {
				result.push_back('_');
				lastWasSeparator = true;
			}
		}

		while (!result.empty() && result.front() == '_')
			result.erase(result.begin());
		while (!result.empty() && result.back() == '_')
			result.pop_back();

		return result.empty() ? "unknown" : result;
	}

	std::string MakeStaticMetricKeySuffix(const RocketForge::PolicyVersion& version) {
		const std::string sourceAgent = version.sourceAgentName.empty() ? "unknown-agent" : version.sourceAgentName;
		const std::string sourceStage = version.sourceStageName.empty() ? "unknown-stage" : version.sourceStageName;

		// One source version can hold several imported variants; the model label keeps their metrics apart.
		const std::string sourceVersion = !version.label.empty()
			? version.label
			: (version.sourceVersionId.empty() ? "unknown-version" : version.sourceVersionId);

		return SanitizeMetricSegment(sourceAgent) + "/" + SanitizeMetricSegment(sourceStage) + "/" + SanitizeMetricSegment(sourceVersion);
	}

	int FindNeutralActionIndex(ActionParser& parser, const Player& player, const GameState& state) {
		int bestIndex = 0;
		float bestMagnitude = INFINITY;

		for (int actionIndex = 0; actionIndex < parser.GetActionAmount(); actionIndex++) {
			const Action action = parser.ParseAction(actionIndex, player, state);
			float magnitude = 0.f;
			for (int element = 0; element < Action::ELEM_AMOUNT; element++)
				magnitude += std::abs(action[element]);

			if (magnitude < bestMagnitude) {
				bestMagnitude = magnitude;
				bestIndex = actionIndex;
			}
		}

		return bestIndex;
	}
}

RocketForge::OpponentSlots::OpponentSlots(Learner& learner, RecentOpponentPfsp* recentPfsp) :
		_learner(learner),
		_config(learner.Config()),
		_envSet(learner.Envs()),
		_ppo(learner.TrainingAlgorithm()),
		_versionMgr(learner.Versions()),
		_staticOpponentMgr(learner.StaticOpponents()),
		_numPlayers(_envSet.state.numPlayers),
		_obsSize(learner.ObsSize()),
		_numActions(learner.NumActions()),
		_assignments(learner.Envs().arenas.size()),
		_staticAppliedActionIndices(_numPlayers, 0),
		_staticPendingActionIndices(_numPlayers, 0),
		_recentSampleTracker(
			_config.opponents.trainAgainstRecentVersions ? _config.opponents.trainAgainstRecentPercent : 0.f,
			std::max<uint64_t>((uint64_t)std::max<int64_t>(_config.rollout.timestepsPerIteration, 1) * 32, 1)
		),
		_staticSampleTracker(
			_config.opponents.trainAgainstStaticOpponents ? _config.opponents.trainAgainstStaticPercent : 0.f,
			std::max<uint64_t>((uint64_t)std::max<int64_t>(_config.rollout.timestepsPerIteration, 1) * 32, 1)
		),
		_recentOpponentStack(
			std::max(_config.opponents.recentOpponentCohortSize, 1),
			std::max<uint64_t>(_config.opponents.recentOpponentRotationTimesteps, 1),
			static_cast<uint64_t>(_config.randomSeed) ^ 0xA7B4'39C2'D15E'608FULL
		),
		_recentEnsembleSlotCount(_config.opponents.trainAgainstRecentVersions ? _config.opponents.recentOpponentCohortSize + 1 : 0),
		_recentEnsembleSlotKeys(_recentEnsembleSlotCount),
		_assignmentEngine(static_cast<uint64_t>(_config.randomSeed) ^ 0x3E6D'91F4'2B87'C05AULL),
		_recentPfsp(recentPfsp) {
	_opponentShares = OpponentShares::FromConfig(
		_config.opponents.trainAgainstRecentVersions ? _config.opponents.trainAgainstRecentPercent : 0.f,
		_config.opponents.trainAgainstStaticOpponents ? _config.opponents.trainAgainstStaticPercent : 0.f
	);

	if (_config.opponents.trainAgainstRecentVersions)
		_recentPolicyEnsemble =
			std::make_unique<RecentPolicyEnsemble>(_recentEnsembleSlotCount, _ppo.Networks().Inference().perSlotOpponentInference);

	std::vector<StaticOpponentCandidate> staticCandidates;

	if (_config.opponents.trainAgainstStaticOpponents && _staticOpponentMgr) {
		staticCandidates.reserve(_staticOpponentMgr->versions.size());
		bool selectedStaticOpponentFound = _config.opponents.staticOpponentSelectionKey.empty();

		for (int versionIdx = 0; versionIdx < (int)_staticOpponentMgr->versions.size(); versionIdx++) {
			const PolicyVersion& version = _staticOpponentMgr->versions[versionIdx];
			if (!_config.opponents.staticOpponentSelectionKey.empty() &&
				version.staticSelectionKey != _config.opponents.staticOpponentSelectionKey)
				continue;

			selectedStaticOpponentFound = true;
			staticCandidates.push_back({versionIdx, version.inferenceAgent ? version.inferenceAgent->maxTeamSize : 3});
		}

		if (!selectedStaticOpponentFound)
			RG_ERR_CLOSE("Selected debug static opponent is no longer present in the Build registry");
	}

	if (_config.opponents.trainAgainstStaticOpponents) {
		_staticOpponentCohort = std::make_unique<StaticOpponentCohort>(
			staticCandidates,
			std::max(_config.opponents.staticOpponentCohortSize, 1),
			std::max<uint64_t>(_config.opponents.staticOpponentRotationTimesteps, 1),
			static_cast<uint64_t>(_config.randomSeed) ^ 0x5C91'E2A8'74D3'0B6FULL
		);
	}

	for (int arenaIdx = 0; arenaIdx < (int)_envSet.state.gameStates.size(); arenaIdx++) {
		const GameState& state = _envSet.state.gameStates[arenaIdx];
		const int blue =
			(int)std::count_if(state.players.begin(), state.players.end(), [](const Player& p) { return p.team == Team::BLUE; });
		_arenaFormats.push_back({ blue, (int)state.players.size() - blue, _envSet.stateSetters[arenaIdx]->UsesFocusCar() });
	}

	int maxStaticTeamSize = 0;
	for (const StaticOpponentCandidate& candidate : staticCandidates)
		maxStaticTeamSize = std::max(maxStaticTeamSize, candidate.maxTeamSize);

	_opponentArenas = AllocateOpponentArenas(_arenaFormats, _opponentShares, maxStaticTeamSize);

	if (_opponentShares.Total() > 0) {
		RG_LOG(
			"Opponent arenas: " << std::count(_opponentArenas.begin(), _opponentArenas.end(), 1) << " of " << _opponentArenas.size()
								<< "; focus arenas face opponents in " << _opponentShares.Total() * 100 << "% of episodes"
		);
	}

	if (_recentPfsp) {
		// The cohort is shared across arenas, so every version is weighed by the same format mix,
		// and a snapshot that happened to play more shorthanded episodes doesn't look harder for it.
		// Focus arenas are left out: they meet recent versions in only some episodes, and those are rarely kickoffs.
		_pfspFormats = CountPfspFormats(_arenaFormats, &_opponentArenas);

		// With no opponent arenas, recent versions play only in focus arenas, so their formats are the only ones left to weigh by.
		if (_pfspFormats.empty())
			_pfspFormats = CountPfspFormats(_arenaFormats, nullptr);
	}

	_layout.experienceMask.resize(_numPlayers);
	_layout.playerArenaIndices.assign(_numPlayers, -1);
	_layout.recentPlayerIndicesBySlot.resize(_recentEnsembleSlotCount);
	_layout.actionParsersByPlayer.assign(_numPlayers, nullptr);
}

void RocketForge::OpponentSlots::BeginIteration() {
	_recentEnsembleStatsBefore = _recentPolicyEnsemble ? _recentPolicyEnsemble->GetStats() : RecentPolicyEnsembleStats{};

	std::vector<PolicyVersionKey> availableRecentVersions = {};

	if (_config.opponents.trainAgainstRecentVersions && _versionMgr && !_versionMgr->versions.empty()) {
		for (const PolicyVersion& version : _versionMgr->versions)
			availableRecentVersions.push_back({ version.sourceVersionId, version.timesteps });
	}

	std::map<PolicyVersionKey, int> activeRecentArenaCounts;
	_pfspTallies.clear();

	for (ArenaOpponentAssignment& assignment : _assignments) {
		if (assignment.kind != ArenaOpponentKind::RECENT)
			continue;
		activeRecentArenaCounts[assignment.recentVersionKey]++;

		// An episode can span rollouts, so it is bound to this rollout's counters before more rows are collected.
		if (_recentPfsp)
			assignment.pfspTally = &_pfspTallies[{ assignment.recentVersionKey, assignment.teamSizes }];
	}

	_pfspDrawShares.clear();
	if (_recentPfsp)
		_pfspDrawShares = _recentPfsp->PrepareDistribution(availableRecentVersions, _pfspFormats);

	const bool hardSampling = _config.opponents.recentSampling == RecentOpponentSampling::Hard;
	_recentOpponentStack
		.Update(availableRecentVersions, activeRecentArenaCounts, _learner.TotalTimesteps(), hardSampling ? &_pfspDrawShares : nullptr);

	if (_staticOpponentCohort) {
		std::map<int, int> activeStaticArenaCounts;

		for (const ArenaOpponentAssignment& assignment : _assignments) {
			if (assignment.kind == ArenaOpponentKind::STATIC)
				activeStaticArenaCounts[assignment.staticVersionIndex]++;
		}

		_staticOpponentCohort->Update(activeStaticArenaCounts, _learner.TotalTimesteps());
	}

	_recentPoolAvailable = !_recentOpponentStack.GetSelectable().empty();
	if (_recentPoolAvailable && !_recentPoolWasAvailable)
		_recentSampleTracker.Reset();
	_recentPoolWasAvailable = _recentPoolAvailable;

	const size_t staticVersionCount = _staticOpponentMgr ? _staticOpponentMgr->versions.size() : 0;
	_counters = {};
	_counters.staticEpisodesStartedByVersion.assign(staticVersionCount, 0);
	_counters.staticLearnerSamplesByVersion.assign(staticVersionCount, 0);
	_counters.staticInferenceCallsByVersion.assign(staticVersionCount, 0);
	_counters.staticInferenceRowsByVersion.assign(staticVersionCount, 0);
	_counters.staticCadenceSkippedRowsByVersion.assign(staticVersionCount, 0);

	if (!_opponentAssignmentsInitialized) {
		for (int arenaIdx = 0; arenaIdx < (int)_assignments.size(); arenaIdx++)
			AssignOpponentForEpisode(arenaIdx);
		_opponentAssignmentsInitialized = true;
	}

	RebuildInferenceLayout();
	UpdateStepsPerColumn();
}

void RocketForge::OpponentSlots::UpdateStepsPerColumn() {
	std::vector<OpponentSides> sides(_arenaFormats.size());
	const bool staticsOn = _config.opponents.trainAgainstStaticOpponents && _staticOpponentMgr && _staticOpponentCohort;

	for (size_t arenaIdx = 0; arenaIdx < _arenaFormats.size(); arenaIdx++) {
		if (!_opponentArenas[arenaIdx])
			continue;

		const ArenaFormat& format = _arenaFormats[arenaIdx];
		sides[arenaIdx] = {
			_recentPoolAvailable || (staticsOn && _staticOpponentCohort->HasCompatibleVersion(std::min(format.blue, format.orange))),
			_recentPoolAvailable || (staticsOn && _staticOpponentCohort->HasCompatibleVersion(std::max(format.blue, format.orange))),
		};
	}

	_expectedTrainedColumns = CountTrainedColumns(_arenaFormats, sides);
	const int64_t stepsPerColumn = StepsForColumns(_config.rollout.timestepsPerIteration, _expectedTrainedColumns);
	if (stepsPerColumn != _stepsPerColumn)
		RG_LOG("Rollout: " << stepsPerColumn << " steps per column (" << _expectedTrainedColumns << " trained columns)");
	_stepsPerColumn = stepsPerColumn;
}

Team RocketForge::OpponentSlots::ChooseOpponentTeam(int arenaIdx) const {
	const GameState& state = _envSet.state.gameStates[arenaIdx];
	const int focusCarId = _envSet.stateSetters[arenaIdx]->trainingFocusCarId;

	if (focusCarId >= 0) {
		for (const Player& player : state.players) {
			if ((int)player.carId == focusCarId)
				return player.team == Team::BLUE ? Team::ORANGE : Team::BLUE;
		}
	}

	return std::bernoulli_distribution()(_assignmentEngine) ? Team::ORANGE : Team::BLUE;
}

void RocketForge::OpponentSlots::AssignOpponentForEpisode(int arenaIdx) {
	ArenaOpponentAssignment& assignment = _assignments[arenaIdx];
	ArenaOpponentAssignment previous = std::move(assignment);
	assignment = ArenaOpponentAssignment{};

	if ((!_arenaFormats[arenaIdx].focus && !_opponentArenas[arenaIdx]) || (!_recentPoolAvailable && !_staticOpponentCohort)) {
		_counters.normalEpisodesStarted++;
		return;
	}

	const GameState& state = _envSet.state.gameStates[arenaIdx];
	const Team opponentTeam = ChooseOpponentTeam(arenaIdx);
	int opponentPlayers = 0;
	for (const Player& player : state.players)
		opponentPlayers += player.team == opponentTeam;

	if (opponentPlayers == 0 || opponentPlayers == (int)state.players.size()) {
		_counters.normalEpisodesStarted++;
		return;
	}

	const bool staticUsable = _staticOpponentCohort && _staticOpponentCohort->HasCompatibleVersion(opponentPlayers);

	const OpponentChoice choice = ChooseOpponentKind(
		std::uniform_real_distribution<float>()(_assignmentEngine),
		_arenaFormats[arenaIdx].focus,
		_opponentArenas[arenaIdx],
		_opponentShares,
		staticUsable,
		_recentPoolAvailable
	);

	switch (choice) {
	case OpponentChoice::STATIC:
		StartStaticEpisode(arenaIdx, opponentTeam, opponentPlayers, previous);
		break;

	case OpponentChoice::RECENT:
		StartRecentEpisode(arenaIdx, opponentTeam, opponentPlayers);
		break;

	case OpponentChoice::SELF_PLAY:
		_counters.normalEpisodesStarted++;
		break;
	}
}

void RocketForge::OpponentSlots::StartStaticEpisode(
	int arenaIdx,
	Team opponentTeam,
	int opponentPlayers,
	ArenaOpponentAssignment& previous
) {
	ArenaOpponentAssignment& assignment = _assignments[arenaIdx];
	const GameState& state = _envSet.state.gameStates[arenaIdx];
	assignment.kind = ArenaOpponentKind::STATIC;
	assignment.opponentTeam = opponentTeam;

	const std::optional<int> selectedVersion = _staticOpponentCohort->SelectForEpisode(opponentPlayers);

	if (!selectedVersion.has_value())
		RG_ERR_CLOSE("Static opponent cohort became incompatible during episode assignment");

	assignment.staticVersionIndex = selectedVersion.value();
	PolicyVersion& version = _staticOpponentMgr->versions[assignment.staticVersionIndex];

	if (version.inferenceAgent) {
		const bool canReuseRuntime = previous.kind == ArenaOpponentKind::STATIC &&
			previous.staticVersionIndex == assignment.staticVersionIndex && previous.obsBuilder && previous.actionParser;

		if (canReuseRuntime) {
			assignment.obsBuilder = std::move(previous.obsBuilder);
			assignment.actionParser = std::move(previous.actionParser);
			_counters.staticRuntimeReuses++;
		} else {
			assignment.obsBuilder.reset(version.inferenceAgent->MakeConfiguredObsBuilder());
			assignment.actionParser.reset(version.inferenceAgent->MakeActionParser());
			_counters.staticRuntimeRebuilds++;
		}

		assignment.obsBuilder->Reset(state);
		assignment.actionParser->ResetRuntimeActionOverride();
		assignment.staticCadenceRatio = version.inferenceCadenceRatio;
		assignment.staticActionApplyStep = version.inferenceActionApplyStep;
		assignment.staticActionApplyTick = version.inferenceActionApplyTick;
		assignment.staticRequiresEarlyAction = version.inferenceRequiresEarlyAction;
		assignment.staticAppliesLate = version.inferenceAppliesLate;
	}

	ActionParser* staticParser = assignment.actionParser ? assignment.actionParser.get() : _envSet.actionParsers[arenaIdx];
	const int playerStartIdx = _envSet.state.arenaPlayerStartIdx[arenaIdx];

	for (int playerIdx = 0; playerIdx < (int)state.players.size(); playerIdx++) {
		if (state.players[playerIdx].team != opponentTeam)
			continue;

		const int globalPlayerIdx = playerStartIdx + playerIdx;
		const int neutralAction = FindNeutralActionIndex(*staticParser, state.players[playerIdx], state);
		_staticAppliedActionIndices[globalPlayerIdx] = neutralAction;
		_staticPendingActionIndices[globalPlayerIdx] = neutralAction;
	}

	_counters.staticEpisodesStarted++;
	_counters.staticEpisodesStartedByVersion[assignment.staticVersionIndex]++;
}

void RocketForge::OpponentSlots::StartRecentEpisode(int arenaIdx, Team opponentTeam, int opponentPlayers) {
	ArenaOpponentAssignment& assignment = _assignments[arenaIdx];
	const GameState& state = _envSet.state.gameStates[arenaIdx];
	assignment.kind = ArenaOpponentKind::RECENT;
	assignment.opponentTeam = opponentTeam;
	std::optional<PolicyVersionKey> selectedVersion = _recentOpponentStack.SelectForEpisode();
	if (!selectedVersion.has_value())
		RG_ERR_CLOSE("Recent opponent stack became empty during episode assignment");

	assignment.recentVersionKey = selectedVersion.value();
	assignment.recentSlot = EnsureRecentSlot(assignment.recentVersionKey);

	if (_recentPfsp) {
		assignment.teamSizes = { (int)state.players.size() - opponentPlayers, opponentPlayers };
		assignment.pfspTally = &_pfspTallies[{ assignment.recentVersionKey, assignment.teamSizes }];
		assignment.pfspGoalEligible = !_config.opponents.pfspKickoffOnly ||
			(_envSet.stateSetters[arenaIdx]->GetSetterType() == StateSetterType::Kickoff &&
			 !_envSet.actionParsers[arenaIdx]->HasRuntimeActionOverride());
	}

	_counters.recentEpisodesStarted++;
}

void RocketForge::OpponentSlots::RebuildInferenceLayout() {
	InferenceLayout& layout = _layout;
	layout.learnerPlayerIndices.clear();
	layout.experiencePlayers.clear();
	std::fill(layout.experienceMask.begin(), layout.experienceMask.end(), 0);
	layout.opponentGroups.clear();

	for (std::vector<int>& indices : layout.recentPlayerIndicesBySlot)
		indices.clear();

	layout.recentActiveSlotCount = 0;
	layout.recentRowsPerSlot = 0;
	layout.recentOpponentPlayerCount = 0;
	layout.hasIndependentOpponentRuntime = false;
	layout.hasEarlyStaticActionRuntime = false;
	layout.hasLateStaticActionRuntime = false;

	std::map<PolicyVersion*, int> groupByVersion;

	// Each version keeps the slot it was loaded into, so the active slots can have gaps.
	// A gap still holds an earlier policy, whose padded rows are dropped like any other padding.
	for (const ArenaOpponentAssignment& assignment : _assignments) {
		if (assignment.kind != ArenaOpponentKind::RECENT)
			continue;

		if (!_versionMgr || !_versionMgr->FindVersion(assignment.recentVersionKey))
			RG_ERR_CLOSE("An active arena's recent opponent version was pruned");
		layout.recentActiveSlotCount = std::max(layout.recentActiveSlotCount, assignment.recentSlot + 1);
	}

	for (int arenaIdx = 0; arenaIdx < (int)_envSet.state.gameStates.size(); arenaIdx++) {
		ArenaOpponentAssignment& assignment = _assignments[arenaIdx];
		PolicyVersion* version = nullptr;
		int recentSlot = -1;

		if (assignment.kind == ArenaOpponentKind::RECENT) {
			version = _versionMgr->FindVersion(assignment.recentVersionKey);
			recentSlot = assignment.recentSlot;
		} else if (assignment.kind == ArenaOpponentKind::STATIC) {
			if (!_staticOpponentMgr || assignment.staticVersionIndex < 0
				|| assignment.staticVersionIndex >= (int)_staticOpponentMgr->versions.size())
				RG_ERR_CLOSE("An active arena has an invalid static opponent version");
			version = &_staticOpponentMgr->versions[assignment.staticVersionIndex];
		}

		int groupIdx = -1;

		if (version && assignment.kind == ArenaOpponentKind::STATIC) {
			auto existing = groupByVersion.find(version);

			if (existing == groupByVersion.end()) {
				groupIdx = (int)layout.opponentGroups.size();
				groupByVersion[version] = groupIdx;
				layout.opponentGroups.push_back({ version, assignment.staticVersionIndex });
			} else {
				groupIdx = existing->second;
			}
		}

		const int playerStartIdx = _envSet.state.arenaPlayerStartIdx[arenaIdx];
		const GameState& state = _envSet.state.gameStates[arenaIdx];

		for (int playerIdx = 0; playerIdx < (int)state.players.size(); playerIdx++) {
			const int globalPlayerIdx = playerStartIdx + playerIdx;
			layout.playerArenaIndices[globalPlayerIdx] = arenaIdx;

			const bool usesOpponent = version && state.players[playerIdx].team == assignment.opponentTeam;

			if (usesOpponent) {
				if (assignment.kind == ArenaOpponentKind::RECENT)
					layout.recentPlayerIndicesBySlot[recentSlot].push_back(globalPlayerIdx);
				else
					layout.opponentGroups[groupIdx].playerIndices.push_back(globalPlayerIdx);
			} else {
				const int focusCar = _envSet.stateSetters[arenaIdx]->trainingFocusCarId;

				if (focusCar < 0 || state.players[playerIdx].carId == focusCar) {
					layout.experiencePlayers.push_back(globalPlayerIdx);
					layout.experienceMask[globalPlayerIdx] = 1;
				}

				layout.learnerPlayerIndices.push_back(globalPlayerIdx);
			}

			layout.actionParsersByPlayer[globalPlayerIdx] = usesOpponent && assignment.actionParser
				? assignment.actionParser.get()
				: _envSet.actionParsers[arenaIdx];
		}

		layout.hasIndependentOpponentRuntime = layout.hasIndependentOpponentRuntime ||
			_envSet.actionParsers[arenaIdx]->HasRuntimeActionOverride() || (version && version->inferenceAgent != nullptr);
		layout.hasEarlyStaticActionRuntime = layout.hasEarlyStaticActionRuntime || (version && version->inferenceRequiresEarlyAction);
		layout.hasLateStaticActionRuntime = layout.hasLateStaticActionRuntime || (version && version->inferenceAppliesLate);
	}

	_envSet.state.trainedPlayers = layout.experienceMask;

	if (_groupInference) {
		layout.deviceLearnerPlayerIndices = torch::Tensor();
		BuildGroups();
		return;
	}

	// This runs while a group's inference may be queued, so rows nobody needs aren't uploaded: the copy would wait for it.
	const bool everyPlayerLearns = layout.learnerPlayerIndices.size() == (size_t)_numPlayers;
	layout.deviceLearnerPlayerIndices = everyPlayerLearns ? torch::Tensor() : torch::tensor(layout.learnerPlayerIndices).to(_ppo.device);

	for (OpponentInferenceGroup& group : layout.opponentGroups)
		group.devicePlayerIndices = torch::tensor(group.playerIndices).to(_ppo.device);

	int maxRecentRows = 0;

	for (int slot = 0; slot < layout.recentActiveSlotCount; slot++) {
		maxRecentRows = std::max(maxRecentRows, (int)layout.recentPlayerIndicesBySlot[slot].size());
		layout.recentOpponentPlayerCount += (int)layout.recentPlayerIndicesBySlot[slot].size();
	}

	if (maxRecentRows > 0) {
		// All active slots share one rows-per-slot graph bucket.
		// Padding with player 0 is harmless: padded actions are dropped before the final scatter.
		layout.recentRowsPerSlot = std::max(
			RECENT_ROWS_PER_SLOT_QUANTUM,
			((maxRecentRows + RECENT_ROWS_PER_SLOT_QUANTUM - 1) / RECENT_ROWS_PER_SLOT_QUANTUM) * RECENT_ROWS_PER_SLOT_QUANTUM);

		std::vector<int> paddedPlayerIndices(layout.recentActiveSlotCount * layout.recentRowsPerSlot, 0);
		std::vector<int> validFlatPositions;
		std::vector<int> recentPlayerIndices;
		validFlatPositions.reserve(layout.recentOpponentPlayerCount);
		recentPlayerIndices.reserve(layout.recentOpponentPlayerCount);

		for (int slot = 0; slot < layout.recentActiveSlotCount; slot++) {
			for (int row = 0; row < (int)layout.recentPlayerIndicesBySlot[slot].size(); row++) {
				const int flatPosition = slot * layout.recentRowsPerSlot + row;
				paddedPlayerIndices[flatPosition] = layout.recentPlayerIndicesBySlot[slot][row];
				validFlatPositions.push_back(flatPosition);
				recentPlayerIndices.push_back(layout.recentPlayerIndicesBySlot[slot][row]);
			}
		}

		layout.deviceRecentPaddedPlayerIndices = torch::tensor(paddedPlayerIndices).to(_ppo.device);
		layout.deviceRecentValidFlatPositions = torch::tensor(validFlatPositions).to(_ppo.device);
		layout.deviceRecentPlayerIndices = torch::tensor(recentPlayerIndices).to(_ppo.device);
	} else {
		layout.deviceRecentPaddedPlayerIndices = torch::Tensor();
		layout.deviceRecentValidFlatPositions = torch::Tensor();
		layout.deviceRecentPlayerIndices = torch::Tensor();
	}

	BuildGroups();
}

void RocketForge::OpponentSlots::BuildGroups() {
	const InferenceLayout& layout = _layout;
	_groups.clear();
	const int arenas = static_cast<int>(_envSet.arenas.size());
	const int groupSize = (arenas + 1) / 2;

	for (int first = 0; first < arenas; first += groupSize) {
		int end = std::min(first + groupSize, arenas);
		int firstPlayer = _envSet.state.arenaPlayerStartIdx[first];
		int endPlayer = end == arenas ? _numPlayers : _envSet.state.arenaPlayerStartIdx[end];
		auto begin = std::lower_bound(layout.learnerPlayerIndices.begin(), layout.learnerPlayerIndices.end(), firstPlayer);
		auto stop = std::lower_bound(begin, layout.learnerPlayerIndices.end(), endPlayer);

		torch::Tensor rows;
		if (layout.deviceLearnerPlayerIndices.defined() && stop - begin != endPlayer - firstPlayer)
			rows = layout.deviceLearnerPlayerIndices.narrow(0, begin - layout.learnerPlayerIndices.begin(), stop - begin);
		_groups.push_back({first, end, firstPlayer, endPlayer, begin - layout.learnerPlayerIndices.begin(), rows});
	}
}

std::vector<int64_t> RocketForge::OpponentSlots::OpponentArenaRows(const ArenaStepGroup& group) const {
	std::vector<int64_t> rows;

	for (int arena = group.firstArena; arena < group.endArena; ++arena) {
		if (!_opponentArenas[arena] && !_arenaFormats[arena].focus)
			continue;

		const int first = _envSet.state.arenaPlayerStartIdx[arena];
		for (size_t player = 0; player < _envSet.state.gameStates[arena].players.size(); ++player)
			rows.push_back(first + static_cast<int64_t>(player) - group.firstPlayer);
	}

	return rows;
}

int64_t RocketForge::OpponentSlots::MaxRecentControlledRows(const ArenaStepGroup& group) const {
	int64_t total = 0;

	for (int arena = group.firstArena; arena < group.endArena; ++arena) {
		if (!_opponentArenas[arena] && !_arenaFormats[arena].focus)
			continue;

		int64_t blue = 0;
		int64_t orange = 0;

		for (const Player& player : _envSet.state.gameStates[arena].players) {
			if (player.team == Team::BLUE)
				++blue;
			else if (player.team == Team::ORANGE)
				++orange;
		}

		total += std::max(blue, orange);
	}

	return total;
}

RocketForge::OpponentSlots::RecentPackedStep RocketForge::OpponentSlots::WriteRecentPacked(
	const ArenaStepGroup& group,
	int64_t maxControlledRows,
	uint32_t previousSlots,
	int64_t previousRowsPerSlot,
	int64_t* packedRows,
	int64_t* packedPos
) const {
	constexpr int64_t PACKED_ROWS_QUANTUM = 16;
	constexpr int64_t MIN_HEADROOM = 8;
	const int slotBits = std::numeric_limits<uint32_t>::digits;

	std::array<int64_t, 32> slotCounts = {};
	std::array<int64_t, 32> firstRowForSlot = {};
	firstRowForSlot.fill(-1);

	uint32_t slots = 0;
	int64_t controlledRows = 0;

	for (int arena = group.firstArena; arena < group.endArena; ++arena) {
		if (!_opponentArenas[arena] && !_arenaFormats[arena].focus)
			continue;

		const ArenaOpponentAssignment& assignment = _assignments[arena];
		if (assignment.kind != ArenaOpponentKind::RECENT || assignment.recentSlot < 0 || assignment.recentSlot >= slotBits)
			continue;

		const int first = _envSet.state.arenaPlayerStartIdx[arena];
		const auto& players = _envSet.state.gameStates[arena].players;

		for (size_t playerIdx = 0; playerIdx < players.size(); ++playerIdx) {
			if (players[playerIdx].team != assignment.opponentTeam)
				continue;

			const int slot = assignment.recentSlot;
			const int64_t localRow = first + static_cast<int64_t>(playerIdx) - group.firstPlayer;
			if (firstRowForSlot[slot] < 0)
				firstRowForSlot[slot] = localRow;

			slots |= uint32_t{1} << slot;
			++slotCounts[slot];
			++controlledRows;
		}
	}

	if (slots == 0)
		return {};

	int64_t maxSlotRows = 0;

	for (uint32_t remaining = slots; remaining; remaining &= remaining - 1) {
		const int slot = std::countr_zero(remaining);
		maxSlotRows = std::max(maxSlotRows, slotCounts[slot]);
	}

	const auto targetCapacity = [&](int64_t rows) {
		const int64_t headroom = std::max(MIN_HEADROOM, rows / 6);
		const int64_t rounded = ((rows + headroom + PACKED_ROWS_QUANTUM - 1) / PACKED_ROWS_QUANTUM) * PACKED_ROWS_QUANTUM;
		return std::max<int64_t>(rows, std::min(maxControlledRows, rounded));
	};

	int64_t rowsPerSlot = previousRowsPerSlot;
	const int64_t target = targetCapacity(maxSlotRows);

	// Re-fit freely when the active slot mask changed (already a recapture), or when growth/hysteresis shrinking is needed.
	if (slots != previousSlots || rowsPerSlot <= 0 || maxSlotRows > rowsPerSlot ||
		(maxSlotRows * 2 <= rowsPerSlot && target <= rowsPerSlot - 2 * PACKED_ROWS_QUANTUM)) {
		rowsPerSlot = target;
	}

	const int activeSlots = std::popcount(slots);
	std::array<int64_t, 32> slotCursors = {};
	int compactIdx = 0;

	for (uint32_t remaining = slots; remaining; remaining &= remaining - 1, ++compactIdx) {
		const int slot = std::countr_zero(remaining);
		const int64_t padRow = firstRowForSlot[slot] >= 0 ? firstRowForSlot[slot] : 0;
		std::fill_n(packedRows + static_cast<int64_t>(compactIdx) * rowsPerSlot, rowsPerSlot, padRow);
	}

	for (int arena = group.firstArena; arena < group.endArena; ++arena) {
		if (!_opponentArenas[arena] && !_arenaFormats[arena].focus)
			continue;

		const ArenaOpponentAssignment& assignment = _assignments[arena];
		const int first = _envSet.state.arenaPlayerStartIdx[arena];
		const auto& players = _envSet.state.gameStates[arena].players;

		for (size_t playerIdx = 0; playerIdx < players.size(); ++playerIdx) {
			const bool recent = assignment.kind == ArenaOpponentKind::RECENT && players[playerIdx].team == assignment.opponentTeam;

			if (!recent) {
				*packedPos++ = -1;
				continue;
			}

			const int slot = assignment.recentSlot;
			const int compactSlot = std::popcount(slots & ((uint32_t{1} << slot) - 1));
			const int64_t flatPos = static_cast<int64_t>(compactSlot) * rowsPerSlot + slotCursors[compactSlot]++;
			packedRows[flatPos] = first + static_cast<int64_t>(playerIdx) - group.firstPlayer;
			*packedPos++ = flatPos;
		}
	}

	RG_ASSERT(activeSlots > 0 && rowsPerSlot >= maxSlotRows);
	return {slots, controlledRows, rowsPerSlot};
}

int RocketForge::OpponentSlots::EnsureRecentSlot(const PolicyVersionKey& key) {
	for (int slot = 0; slot < _recentEnsembleSlotCount; ++slot)
		if (_recentEnsembleSlotKeys[slot] == key)
			return slot;

	std::vector<uint8_t> played(_recentEnsembleSlotCount, 0);
	for (const ArenaOpponentAssignment& assignment : _assignments)
		if (assignment.kind == ArenaOpponentKind::RECENT && assignment.recentSlot >= 0)
			played[assignment.recentSlot] = 1;

	const auto free = std::find(played.begin(), played.end(), 0);
	if (free == played.end())
		RG_ERR_CLOSE("Recent opponent stack exceeded its fixed inference slot capacity");

	PolicyVersion* version = _versionMgr ? _versionMgr->FindVersion(key) : nullptr;
	if (!version)
		RG_ERR_CLOSE("A recent opponent version was pruned before its episode started");

	const int slot = static_cast<int>(free - played.begin());

	if (_beforeEnsembleChange)
		_beforeEnsembleChange();

	_recentPolicyEnsemble->SetSlot(slot, version->models);
	_recentEnsembleSlotKeys[slot] = key;

	return slot;
}

void RocketForge::OpponentSlots::CountExperienceSamples() {
	const std::vector<int>& experiencePlayers = _layout.experiencePlayers;
	if (!_recentPolicyEnsemble && !_staticOpponentCohort)
		return;

	int recentStepSamples = 0;
	int staticStepSamples = 0;

	for (int playerIdx : experiencePlayers) {
		const ArenaOpponentAssignment& assignment = _assignments[ArenaForPlayer(playerIdx)];

		if (assignment.kind == ArenaOpponentKind::RECENT) {
			recentStepSamples++;
			if (assignment.pfspTally)
				assignment.pfspTally->learnerSamples++;
		} else if (assignment.kind == ArenaOpponentKind::STATIC) {
			staticStepSamples++;
			_counters.staticLearnerSamplesByVersion[assignment.staticVersionIndex]++;
		}
	}

	_counters.recentStepsCollected += recentStepSamples;
	_counters.staticStepsCollected += staticStepSamples;
	_recentSampleTracker.AddSamples(recentStepSamples, experiencePlayers.size());
	_staticSampleTracker.AddSamples(staticStepSamples, experiencePlayers.size());
}

RocketForge::OpponentSlots::StaticOpponentInputs RocketForge::OpponentSlots::BuildStaticOpponentInputs() {
	const std::vector<OpponentInferenceGroup>& groups = _layout.opponentGroups;
	StaticOpponentInputs inputs = {};
	inputs.obs.resize(groups.size());
	inputs.actionMasks.resize(groups.size());
	inputs.inferencePlayers.resize(groups.size());
	if (groups.empty())
		return inputs;

	Timer observationTimer = {};

	for (int groupIdx = 0; groupIdx < (int)groups.size(); groupIdx++) {
		const OpponentInferenceGroup& group = groups[groupIdx];
		std::vector<float>& groupObs = inputs.obs[groupIdx];
		std::vector<uint8_t>& groupMasks = inputs.actionMasks[groupIdx];
		std::vector<int>& inferencePlayers = inputs.inferencePlayers[groupIdx];
		groupObs.reserve((size_t)group.playerIndices.size() * group.version->inferenceObsSize);
		groupMasks.reserve((size_t)group.playerIndices.size() * group.version->inferenceNumActions);
		inferencePlayers.reserve(group.playerIndices.size());

		for (int playerIdx : group.playerIndices) {
			const int arenaIdx = _layout.playerArenaIndices[playerIdx];
			ArenaOpponentAssignment& assignment = _assignments[arenaIdx];
			if (!ShouldInferStaticOpponentAction(assignment.staticCadenceStep))
				continue;

			inferencePlayers.push_back(playerIdx);

			if (group.version->inferenceAgent) {
				const int localPlayerIdx = playerIdx - _envSet.state.arenaPlayerStartIdx[arenaIdx];
				GameState& state = _envSet.state.gameStates[arenaIdx];
				Player& player = state.players[localPlayerIdx];
				groupObs += assignment.obsBuilder->BuildObs(player, state);
				groupMasks += assignment.actionParser->LegalActions(player, state);
			}
		}

		if (group.version->inferenceAgent) {
			RG_ASSERT(groupObs.size() == inferencePlayers.size() * group.version->inferenceObsSize);
			RG_ASSERT(groupMasks.size() == inferencePlayers.size() * group.version->inferenceNumActions);
		}

		const uint64_t skippedRows = group.playerIndices.size() - inferencePlayers.size();
		_counters.staticCadenceSkippedRows += skippedRows;
		_counters.staticCadenceSkippedRowsByVersion[group.staticVersionIndex] += skippedRows;
	}

	_counters.staticObservationBuildTime += observationTimer.Elapsed();
	return inputs;
}

void RocketForge::OpponentSlots::InferEarlyStaticActions(
	const StaticOpponentInputs& opponentInputs,
	IList& actionIndices,
	IList& applyTicks
) {
	const bool nonBlockingTransfer = true;
	actionIndices.assign(_numPlayers, 0);
	applyTicks.assign(_numPlayers, -1);

	// Native actions due inside the delay must be available before the arena worker starts.
	Timer earlyStaticInferTimer = {};

	for (int groupIdx = 0; groupIdx < (int)_layout.opponentGroups.size(); groupIdx++) {
		const OpponentInferenceGroup& group = _layout.opponentGroups[groupIdx];
		if (!group.version->inferenceRequiresEarlyAction)
			continue;

		const std::vector<int>& inferencePlayers = opponentInputs.inferencePlayers[groupIdx];
		if (inferencePlayers.empty())
			continue;

		torch::Tensor tdOpponentStates = torch::tensor(opponentInputs.obs[groupIdx])
			.reshape({ -1, group.version->inferenceObsSize })
			.to(_ppo.device, nonBlockingTransfer);

		torch::Tensor tdOpponentActionMasks = torch::tensor(opponentInputs.actionMasks[groupIdx])
			.reshape({ -1, group.version->inferenceNumActions })
			.to(_ppo.device, nonBlockingTransfer);

		torch::Tensor tOpponentActions;
		ModelManager::InferActionsFromModels(
			group.version->models,
			tdOpponentStates,
			tdOpponentActionMasks,
			group.version->inferenceDeterministic || _config.networks.inference.deterministic,
			_config.networks.inference.temperature,
			&tOpponentActions,
			NULL,
			0,
			_config.rollout.useCudaGraphs,
			CudaGraphBatchPolicy::PowerOfTwo
		);

		RecordStaticInference(group.staticVersionIndex, inferencePlayers.size());

		const IList inferredActions = TENSOR_TO_VEC<int>(tOpponentActions.cpu());
		RG_ASSERT(inferredActions.size() == inferencePlayers.size());
		for (int row = 0; row < (int)inferencePlayers.size(); row++)
			_staticPendingActionIndices[inferencePlayers[row]] = inferredActions[row];
	}

	const double earlyStaticElapsed = earlyStaticInferTimer.Elapsed();
	_counters.earlyStaticInferenceTime += earlyStaticElapsed;

	for (int arenaIdx = 0; arenaIdx < (int)_assignments.size(); arenaIdx++) {
		const ArenaOpponentAssignment& assignment = _assignments[arenaIdx];
		if (!assignment.staticRequiresEarlyAction || assignment.staticCadenceStep != assignment.staticActionApplyStep)
			continue;

		const int playerStartIdx = _envSet.state.arenaPlayerStartIdx[arenaIdx];
		const GameState& state = _envSet.state.gameStates[arenaIdx];

		for (int playerIdx = 0; playerIdx < (int)state.players.size(); playerIdx++) {
			if (state.players[playerIdx].team != assignment.opponentTeam)
				continue;

			const int globalPlayerIdx = playerStartIdx + playerIdx;
			_staticAppliedActionIndices[globalPlayerIdx] = _staticPendingActionIndices[globalPlayerIdx];
			actionIndices[globalPlayerIdx] = _staticAppliedActionIndices[globalPlayerIdx];
			applyTicks[globalPlayerIdx] = assignment.staticActionApplyTick;
		}
	}
}

void RocketForge::OpponentSlots::Prepare(
	const torch::Tensor& states,
	const torch::Tensor& masks,
	torch::Tensor& actions,
	IList& earlyActions,
	IList& applyTicks
) {
	// Each group infers its own static opponents.
	const StaticOpponentInputs inputs = _groupInference ? StaticOpponentInputs{} : BuildStaticOpponentInputs();

	// With group inference, each group's early actions come from its own inference, in ApplyStaticCadence.
	if (_layout.hasEarlyStaticActionRuntime && !_groupInference) {
		InferEarlyStaticActions(inputs, earlyActions, applyTicks);
	} else if (_layout.hasEarlyStaticActionRuntime || _layout.hasLateStaticActionRuntime) {
		earlyActions.assign(_numPlayers, 0);
		applyTicks.assign(_numPlayers, -1);
	} else {
		earlyActions.clear();
		applyTicks.clear();
	}

	if (_layout.hasLateStaticActionRuntime)
		ScheduleLateStaticActions(applyTicks, 0, static_cast<int>(_assignments.size()));

	Infer(inputs, states, masks, actions);
}

void RocketForge::OpponentSlots::ScheduleLateStaticActions(IList& applyTicks, int firstArena, int endArena) const {
	for (int arenaIdx = firstArena; arenaIdx < endArena; arenaIdx++) {
		const ArenaOpponentAssignment& assignment = _assignments[arenaIdx];
		const bool appliesThisStep = assignment.staticCadenceStep == assignment.staticActionApplyStep;
		if (assignment.kind != ArenaOpponentKind::STATIC || !assignment.staticAppliesLate || !appliesThisStep)
			continue;

		const int playerStartIdx = _envSet.state.arenaPlayerStartIdx[arenaIdx];
		const GameState& state = _envSet.state.gameStates[arenaIdx];

		for (int playerIdx = 0; playerIdx < (int)state.players.size(); playerIdx++)
			if (state.players[playerIdx].team == assignment.opponentTeam)
				applyTicks[playerStartIdx + playerIdx] = assignment.staticActionApplyTick;
	}
}

void RocketForge::OpponentSlots::Infer(
	const StaticOpponentInputs& opponentInputs,
	const torch::Tensor& tdStates,
	const torch::Tensor& tdActionMasks,
	torch::Tensor& tdActions
) {
	const InferenceLayout& layout = _layout;
	const float opponentMinActionProbability = 0;
	const bool nonBlockingTransfer = true;

	if (layout.recentOpponentPlayerCount > 0) {
		torch::Tensor tdRecentStates = tdStates.index_select(0, layout.deviceRecentPaddedPlayerIndices)
										   .view({layout.recentActiveSlotCount, layout.recentRowsPerSlot, _obsSize});
		torch::Tensor tdRecentActionMasks = tdActionMasks.index_select(0, layout.deviceRecentPaddedPlayerIndices)
												.view({layout.recentActiveSlotCount, layout.recentRowsPerSlot, _numActions});

		torch::Tensor tRecentPaddedActions;
		_recentPolicyEnsemble->InferActions(
			tdRecentStates,
			tdRecentActionMasks,
			_config.networks.inference.deterministic,
			_config.networks.inference.temperature,
			&tRecentPaddedActions,
			opponentMinActionProbability,
			_config.rollout.useCudaGraphs
		);

		_counters.recentInferenceActualRows += layout.recentOpponentPlayerCount;
		_counters.recentInferencePaddedRows += (uint64_t)layout.recentActiveSlotCount * layout.recentRowsPerSlot;

		torch::Tensor tRecentActions = tRecentPaddedActions.flatten().index_select(0, layout.deviceRecentValidFlatPositions);
		tdActions.index_copy_(0, layout.deviceRecentPlayerIndices, tRecentActions);
	}

	if (_groupInference)
		return;

	for (int groupIdx = 0; groupIdx < (int)layout.opponentGroups.size(); groupIdx++) {
		const OpponentInferenceGroup& group = layout.opponentGroups[groupIdx];
		if (group.version->inferenceRequiresEarlyAction)
			continue;

		const std::vector<int>& inferencePlayers = opponentInputs.inferencePlayers[groupIdx];
		if (inferencePlayers.empty())
			continue;

		torch::Tensor deviceInferencePlayers = inferencePlayers.size() == group.playerIndices.size()
			? group.devicePlayerIndices
			: torch::tensor(inferencePlayers).to(_ppo.device);

		torch::Tensor tdOpponentStates;
		torch::Tensor tdOpponentActionMasks;

		if (group.version->inferenceAgent) {
			tdOpponentStates = torch::tensor(opponentInputs.obs[groupIdx])
								   .reshape({-1, group.version->inferenceObsSize})
								   .to(_ppo.device, nonBlockingTransfer);
			tdOpponentActionMasks = torch::tensor(opponentInputs.actionMasks[groupIdx])
										.reshape({-1, group.version->inferenceNumActions})
										.to(_ppo.device, nonBlockingTransfer);
		} else {
			tdOpponentStates = tdStates.index_select(0, deviceInferencePlayers);
			tdOpponentActionMasks = tdActionMasks.index_select(0, deviceInferencePlayers);
		}

		torch::Tensor tOpponentActions;

		ModelManager::InferActionsFromModels(
			group.version->models,
			tdOpponentStates,
			tdOpponentActionMasks,
			group.version->inferenceDeterministic || _config.networks.inference.deterministic,
			_config.networks.inference.temperature,
			&tOpponentActions,
			NULL,
			opponentMinActionProbability,
			_config.rollout.useCudaGraphs,
			CudaGraphBatchPolicy::PowerOfTwo
		);

		RecordStaticInference(group.staticVersionIndex, inferencePlayers.size());
		tdActions.index_copy_(0, deviceInferencePlayers, tOpponentActions);
	}
}

void RocketForge::OpponentSlots::RecordStaticInference(int versionIndex, uint64_t rows) {
	_counters.staticInferenceCalls++;
	_counters.staticInferenceRows += rows;
	_counters.staticInferenceCallsByVersion[versionIndex]++;
	_counters.staticInferenceRowsByVersion[versionIndex] += rows;

	const bool graphEligible = _config.rollout.useCudaGraphs && _ppo.device.is_cuda();
	_counters.staticInferenceRequestedRows += graphEligible
		? ModelManager::GetCudaGraphBatchCapacity(rows, CudaGraphBatchPolicy::PowerOfTwo)
		: rows;
}

bool RocketForge::OpponentSlots::SupportsGroupOpponents() const {
	if (!UsesOpponentPolicies() || _recentEnsembleSlotCount > std::numeric_limits<uint32_t>::digits)
		return false;

	if (_staticOpponentCohort) {
		if (_staticOpponentMgr->versions.size() > std::numeric_limits<uint32_t>::digits)
			return false;

		for (const PolicyVersion& version : _staticOpponentMgr->versions)
			if (!version.inferenceAgent || version.inferenceNumActions > ModelManager::MaxWideSampleActions())
				return false;
	}

	return true;
}

const std::vector<RocketForge::PolicyVersion>& RocketForge::OpponentSlots::StaticVersions() const {
	static const std::vector<PolicyVersion> none;
	return _staticOpponentCohort ? _staticOpponentMgr->versions : none;
}

RocketForge::OpponentSlots::StaticRowCounts RocketForge::OpponentSlots::WriteStaticRows(
	const ArenaStepGroup& group,
	int64_t* owners,
	const StaticRowTargets& targets
) {
	RG_ASSERT(_groupInference);
	Timer observationTimer = {};
	const int64_t undecided = -1;
	StaticRowCounts counts;
	int64_t row = 0;

	for (int arena = group.firstArena; arena < group.endArena; ++arena) {
		if (!_opponentArenas[arena] && !_arenaFormats[arena].focus)
			continue;

		const ArenaOpponentAssignment& assignment = _assignments[arena];
		const bool isStatic = assignment.kind == ArenaOpponentKind::STATIC;
		const bool decides = isStatic && ShouldInferStaticOpponentAction(assignment.staticCadenceStep);
		const int version = assignment.staticVersionIndex;
		if (isStatic)
			counts.versions |= uint32_t{1} << version;

		GameState& state = _envSet.state.gameStates[arena];

		for (Player& player : state.players) {
			const int64_t at = row++;

			if (!isStatic || player.team != assignment.opponentTeam) {
				owners[at] = undecided;
				continue;
			}

			++counts.controlled;

			if (!decides) {
				owners[at] = undecided;
				_counters.staticCadenceSkippedRows++;
				_counters.staticCadenceSkippedRowsByVersion[version]++;
				continue;
			}

			owners[at] = version;
			const PolicyVersion& policy = _staticOpponentMgr->versions[version];
			const RLGC::FList obs = assignment.obsBuilder->BuildObs(player, state);
			const std::vector<uint8_t> mask = assignment.actionParser->LegalActions(player, state);
			RG_ASSERT(obs.size() == size_t(policy.inferenceObsSize) && mask.size() == size_t(policy.inferenceNumActions));
			std::copy(obs.begin(), obs.end(), targets.obs[version] + at * policy.inferenceObsSize);
			std::copy(mask.begin(), mask.end(), targets.masks[version] + at * policy.inferenceNumActions);
		}
	}

	_counters.staticObservationBuildTime += observationTimer.Elapsed();
	return counts;
}

uint32_t RocketForge::OpponentSlots::StaticVersionsInPlay() const {
	uint32_t versions = 0;
	for (int version : _staticOpponentCohort->GetSelectable())
		versions |= uint32_t{1} << version;

	if (const std::optional<int>& draining = _staticOpponentCohort->GetDraining())
		versions |= uint32_t{1} << *draining;

	return versions;
}

void RocketForge::OpponentSlots::CountStaticInference(uint32_t versions, int64_t rows) {
	for (uint32_t remaining = versions; remaining; remaining &= remaining - 1)
		RecordStaticInference(std::countr_zero(remaining), static_cast<uint64_t>(rows));
}

bool RocketForge::OpponentSlots::AppliesEarlyThisStep(int arena) const {
	const ArenaOpponentAssignment& assignment = _assignments[arena];
	return assignment.kind == ArenaOpponentKind::STATIC && assignment.staticRequiresEarlyAction &&
		assignment.staticCadenceStep == assignment.staticActionApplyStep;
}

void RocketForge::OpponentSlots::ApplyStaticCadence(IList& actions, int firstArena, int endArena, IList* earlyActions, IList* applyTicks) {
	if (_layout.opponentGroups.empty())
		return;

	// Without group inference, InferEarlyStaticActions already captured and scheduled early actions.
	// Other static policies hold their last action between native decisions.
	for (int arenaIdx = firstArena; arenaIdx < endArena; ++arenaIdx) {
		ArenaOpponentAssignment& assignment = _assignments[arenaIdx];
		const bool early = assignment.staticRequiresEarlyAction;
		if (assignment.kind != ArenaOpponentKind::STATIC || (!early && assignment.staticCadenceRatio <= 1))
			continue;

		const bool capturesHere = !early || _groupInference;
		const bool capturePending = capturesHere && ShouldInferStaticOpponentAction(assignment.staticCadenceStep);
		const bool applyPending = capturesHere && assignment.staticCadenceStep == assignment.staticActionApplyStep;
		const bool schedulesEarly = early && applyPending;
		RG_ASSERT(!schedulesEarly || (earlyActions && applyTicks));
		const int playerStartIdx = _envSet.state.arenaPlayerStartIdx[arenaIdx];
		const GameState& state = _envSet.state.gameStates[arenaIdx];

		for (int playerIdx = 0; playerIdx < (int)state.players.size(); playerIdx++) {
			if (state.players[playerIdx].team != assignment.opponentTeam)
				continue;

			const int globalPlayerIdx = playerStartIdx + playerIdx;
			if (capturePending)
				_staticPendingActionIndices[globalPlayerIdx] = actions[globalPlayerIdx];
			if (applyPending)
				_staticAppliedActionIndices[globalPlayerIdx] = _staticPendingActionIndices[globalPlayerIdx];
			actions[globalPlayerIdx] = _staticAppliedActionIndices[globalPlayerIdx];

			if (schedulesEarly) {
				(*earlyActions)[globalPlayerIdx] = _staticAppliedActionIndices[globalPlayerIdx];
				(*applyTicks)[globalPlayerIdx] = assignment.staticActionApplyTick;
			}
		}

		assignment.staticCadenceStep = AdvanceStaticOpponentCadence(assignment.staticCadenceStep, assignment.staticCadenceRatio);
	}
}

std::optional<Team> RocketForge::OpponentSlots::RecordGoal(int arenaIdx) {
	ArenaOpponentAssignment& assignment = _assignments[arenaIdx];

	// A stage may keep the ball behind the line across several decisions or a rollout cut.
	const GameState& state = _envSet.state.gameStates[arenaIdx];
	const bool seen = std::exchange(assignment.previousGoalScored, state.goalScored);
	if (seen || !state.goalScored)
		return std::nullopt;
	const Team concedingTeam = RS_TEAM_FROM_Y(state.ball.pos.y);

	// Staggered collection records goals on each arena's worker, and arenas playing the same version share a tally.
	if (assignment.pfspGoalEligible) {
		uint64_t& goals =
			concedingTeam == assignment.opponentTeam ? assignment.pfspTally->learnerGoals : assignment.pfspTally->opponentGoals;
		std::atomic_ref(goals).fetch_add(1, std::memory_order_relaxed);
	}

	if (assignment.kind != ArenaOpponentKind::STATIC)
		return concedingTeam;

	const bool versionIsValid = _staticOpponentMgr && assignment.staticVersionIndex >= 0 &&
		assignment.staticVersionIndex < (int)_staticOpponentMgr->versions.size();
	if (!versionIsValid)
		return concedingTeam;

	const PolicyVersion* version = &_staticOpponentMgr->versions[assignment.staticVersionIndex];
	const bool learnerWon = concedingTeam == assignment.opponentTeam;
	const int players = static_cast<int>(state.players.size());
	std::lock_guard lock(_staticResultMutex);
	StaticOpponentWinLoss& result = _counters.staticOpponentWinLoss[{MakeStaticMetricKeySuffix(*version), players}];
	result.version = version;

	if (learnerWon)
		result.wins++;
	else
		result.losses++;

	_counters.totalStaticDecidedGames++;
	return concedingTeam;
}

void RocketForge::OpponentSlots::ReportMetrics(Report& report, int stepsCollected) const {
	const IterationCounters& counters = _counters;

	report["Debug/Rollout Steps Per Column"] = (double)_stepsPerColumn;

	std::set<PolicyVersionKey> activeRecentVersions;
	std::set<int> activeStaticVersions;
	int activeRecentArenas = 0;
	int activeStaticArenas = 0;
	std::map<std::string, int> activeStaticArenasByOpponent;
	double activeRecentTimestepTotal = 0;
	uint64_t activeRecentTimestepMin = UINT64_MAX;
	uint64_t activeRecentTimestepMax = 0;

	for (const ArenaOpponentAssignment& assignment : _assignments) {
		if (assignment.kind == ArenaOpponentKind::RECENT) {
			activeRecentArenas++;
			activeRecentVersions.insert(assignment.recentVersionKey);
			activeRecentTimestepTotal += assignment.recentVersionKey.timesteps;
			activeRecentTimestepMin = std::min(activeRecentTimestepMin, assignment.recentVersionKey.timesteps);
			activeRecentTimestepMax = std::max(activeRecentTimestepMax, assignment.recentVersionKey.timesteps);
		} else if (assignment.kind == ArenaOpponentKind::STATIC) {
			activeStaticArenas++;
			activeStaticVersions.insert(assignment.staticVersionIndex);
			const bool versionIsValid = _staticOpponentMgr
				&& assignment.staticVersionIndex >= 0
				&& assignment.staticVersionIndex < (int)_staticOpponentMgr->versions.size();

			if (versionIsValid) {
				const PolicyVersion& version = _staticOpponentMgr->versions[assignment.staticVersionIndex];
				activeStaticArenasByOpponent[MakeStaticMetricKeySuffix(version)]++;
			}
		}
	}

	const size_t recentDrainingVersions = _recentOpponentStack.GetDraining().has_value() ? 1 : 0;

	// Hard sampling draws slots with replacement, so one version can fill several.
	const auto& selectable = _recentOpponentStack.GetSelectable();
	const size_t recentSelectableVersions = _config.opponents.recentSampling == RecentOpponentSampling::Hard
		? std::set<PolicyVersionKey>(selectable.begin(), selectable.end()).size()
		: selectable.size();
	const size_t recentCohortVersions = recentSelectableVersions + recentDrainingVersions;

	// Opponent kinds the stage doesn't use log nothing, so their charts stay out of W&B.
	if (_config.opponents.trainAgainstRecentVersions) {
		report["Opponents/Recent Target Sample Fraction"] = _recentSampleTracker.GetTargetFraction();
		report["Opponents/Recent Sample Fraction"] = _recentSampleTracker.GetSampleFraction();
		report["Debug/Recent Opponents Iteration Sample Fraction"] =
			stepsCollected > 0 ? counters.recentStepsCollected / (double)stepsCollected : 0;

		report["Debug/Recent Opponents Active Arenas"] = activeRecentArenas;
		report["Opponents/Recent Active Versions"] = activeRecentVersions.size();
		report["Opponents/Recent Selectable Versions"] = recentSelectableVersions;
		report["Debug/Recent Opponents Draining Versions"] = _recentOpponentStack.GetDraining().has_value() ? 1 : 0;
		report["Debug/Recent Opponents Cohort Versions"] = recentCohortVersions;

		report["Debug/Recent Opponents Stack Rotations"] = _recentOpponentStack.GetRotationCount();
		report["Debug/Recent Opponents Rotation Interval Timesteps"] = _config.opponents.recentOpponentRotationTimesteps;
		report["Debug/Recent Opponents Pending Rotations"] = _recentOpponentStack.GetPendingRotationCount();
		report["Debug/Recent Opponents Next Rotation Timestep"] = _recentOpponentStack.GetNextRotationTimestep();

		report["Debug/Recent Opponents Episodes Started"] = counters.recentEpisodesStarted;
		report["Debug/Recent Opponents Episodes Completed"] = counters.recentEpisodesCompleted;
		report["Debug/Recent Opponents Normal Episodes Started"] = counters.normalEpisodesStarted;

		if (activeRecentArenas > 0) {
			report["Debug/Recent Opponents Active Version Timestep Mean"] = activeRecentTimestepTotal / activeRecentArenas;
			report["Debug/Recent Opponents Active Version Timestep Min"] = activeRecentTimestepMin;
			report["Debug/Recent Opponents Active Version Timestep Max"] = activeRecentTimestepMax;
		}

		if (_recentPolicyEnsemble) {
			const RecentPolicyEnsembleStats stats = _recentPolicyEnsemble->GetStats();
			const RecentPolicyEnsembleStats& before = _recentEnsembleStatsBefore;

			report["Debug/Recent Opponents Ensemble Graph Captures"] = stats.captures - before.captures;
			report["Debug/Recent Opponents Ensemble Graph Replays"] = stats.replays - before.replays;
			report["Debug/Recent Opponents Ensemble Graph Fallbacks"] = stats.fallbacks - before.fallbacks;
			report["Debug/Recent Opponents Ensemble Graph Capture Failures"] = stats.captureFailures - before.captureFailures;
			report["Debug/Recent Opponents Ensemble Graph Evictions"] = stats.graphEvictions - before.graphEvictions;
			report["Debug/Recent Opponents Ensemble Weight Copies"] = stats.weightCopies - before.weightCopies;
			report["Debug/Recent Opponents Ensemble Graph Entries"] = stats.graphEntries;

			report["Debug/Recent Opponents Ensemble Evaluated Rows Per Actual Row"] = counters.recentInferenceActualRows > 0
				? counters.recentInferencePaddedRows / (double)counters.recentInferenceActualRows
				: 0;
		}
	}

	if (!_config.opponents.trainAgainstStaticOpponents)
		return;

	const StaticOpponentCohort* cohort = _staticOpponentCohort.get();
	const uint64_t staticRuntimeBuilds = (uint64_t)counters.staticRuntimeReuses + counters.staticRuntimeRebuilds;
	const uint64_t staticCadenceRows = counters.staticInferenceRows + counters.staticCadenceSkippedRows;

	report["Debug/Static Opponents Active Arenas"] = activeStaticArenas;
	report["Opponents/Static Target Sample Fraction"] = _staticSampleTracker.GetTargetFraction();
	report["Opponents/Static Sample Fraction"] = _staticSampleTracker.GetSampleFraction();
	report["Debug/Static Opponents Iteration Sample Fraction"] =
		stepsCollected > 0 ? counters.staticStepsCollected / (double)stepsCollected : 0;
	report["Opponents/Static Active Versions"] = activeStaticVersions.size();
	report["Debug/Static Opponents Selectable Versions"] = cohort ? cohort->GetSelectable().size() : 0;

	report["Debug/Static Opponents Draining Versions"] = cohort && cohort->GetDraining().has_value() ? 1 : 0;
	report["Debug/Static Opponents Cohort Versions"] =
		cohort ? cohort->GetSelectable().size() + (cohort->GetDraining().has_value() ? 1 : 0) : 0;
	report["Debug/Static Opponents Cohort Rotations"] = cohort ? cohort->GetRotationCount() : 0;
	report["Debug/Static Opponents Rotation Interval Timesteps"] = _config.opponents.staticOpponentRotationTimesteps;
	report["Debug/Static Opponents Pending Rotations"] = cohort ? cohort->GetPendingRotationCount() : 0;
	report["Debug/Static Opponents Next Rotation Timestep"] =
		cohort ? cohort->GetNextRotationTimestep() : _config.opponents.staticOpponentRotationTimesteps;

	report["Debug/Static Opponents Episodes Started"] = counters.staticEpisodesStarted;
	report["Debug/Static Opponents Episodes Completed"] = counters.staticEpisodesCompleted;
	report["Debug/Static Opponents Runtime Reuses"] = counters.staticRuntimeReuses;
	report["Debug/Static Opponents Runtime Rebuilds"] = counters.staticRuntimeRebuilds;

	report["Debug/Static Opponents Runtime Reuse Fraction"] =
		staticRuntimeBuilds > 0 ? counters.staticRuntimeReuses / (double)staticRuntimeBuilds : 0;
	report["Debug/Static Opponents Inference Calls"] = counters.staticInferenceCalls;
	report["Debug/Static Opponents Inference Rows"] = counters.staticInferenceRows;
	report["Debug/Static Opponents Cadence Skipped Rows"] = counters.staticCadenceSkippedRows;

	report["Debug/Static Opponents Cadence Saved Fraction"] =
		staticCadenceRows > 0 ? counters.staticCadenceSkippedRows / (double)staticCadenceRows : 0;
	report["Debug/Static Opponents Inference Rows Per Call"] =
		counters.staticInferenceCalls > 0 ? counters.staticInferenceRows / (double)counters.staticInferenceCalls : 0;

	report["Debug/Static Opponents CUDA Graph Requested Rows Per Actual Row"] =
		counters.staticInferenceRows > 0 ? counters.staticInferenceRequestedRows / (double)counters.staticInferenceRows : 0;

	report["Debug/Static Opponents Observation Build Time"] = counters.staticObservationBuildTime;

	// With group inference, early actions come from each group's step graph and aren't timed separately.
	if (!_groupInference)
		report["Debug/Static Opponents Early Inference Time"] = counters.earlyStaticInferenceTime;

	for (const auto& [opponent, activeArenas] : activeStaticArenasByOpponent)
		report["Debug/Static Opponents Active Arenas " + opponent] = activeArenas;

	if (_staticOpponentMgr) {
		for (int versionIdx = 0; versionIdx < (int)counters.staticEpisodesStartedByVersion.size(); versionIdx++) {
			if (counters.staticEpisodesStartedByVersion[versionIdx] == 0
				&& counters.staticLearnerSamplesByVersion[versionIdx] == 0
				&& counters.staticInferenceCallsByVersion[versionIdx] == 0
				&& counters.staticCadenceSkippedRowsByVersion[versionIdx] == 0)
				continue;

			const std::string suffix = MakeStaticMetricKeySuffix(_staticOpponentMgr->versions[versionIdx]);
			report["Debug/Static Opponents Episode Starts " + suffix] = counters.staticEpisodesStartedByVersion[versionIdx];
			report["Debug/Static Opponents Learner Samples " + suffix] = counters.staticLearnerSamplesByVersion[versionIdx];
			report["Debug/Static Opponents Inference Calls " + suffix] = counters.staticInferenceCallsByVersion[versionIdx];
			report["Debug/Static Opponents Inference Rows " + suffix] = counters.staticInferenceRowsByVersion[versionIdx];
			report["Debug/Static Opponents Cadence Skipped Rows " + suffix] = counters.staticCadenceSkippedRowsByVersion[versionIdx];
		}
	}

	if (counters.totalStaticDecidedGames > 0)
		report["Debug/Static Opponents Decided Games"] = counters.totalStaticDecidedGames;

	// Short names such as "Nexto", the same labels skill references use.
	std::vector<std::string> displayNames = {};
	for (const auto& [key, result] : counters.staticOpponentWinLoss)
		displayNames.push_back(result.version && !result.version->label.empty() ? result.version->label : key.first);

	const std::vector<std::string> labels = PolicyVersionManager::MakeReferenceMetricLabels(displayNames);
	size_t labelIdx = 0;

	for (const auto& [key, result] : counters.staticOpponentWinLoss) {
		const std::string& label = labels[labelIdx++];
		const int goals = result.wins + result.losses;
		if (goals <= 0)
			continue;

		const std::string suffix = label + " " + TeamSizeLabel(key.second);
		report["Opponents/Static Goal Share " + suffix] = result.wins / (double)goals;
		report["Debug/Static Opponents Goals " + suffix] = goals;
	}
}

void RocketForge::OpponentSlots::FinishPfspIteration(Report& report) {
	if (_recentPfsp)
		_recentPfsp->FinishIteration(_pfspTallies, _pfspDrawShares, report);
}

std::vector<RocketForge::PolicyVersionKey> RocketForge::OpponentSlots::ProtectedRecentVersions() const {
	std::set<PolicyVersionKey> protectedVersions;

	for (const ArenaOpponentAssignment& assignment : _assignments) {
		if (assignment.kind == ArenaOpponentKind::RECENT)
			protectedVersions.insert(assignment.recentVersionKey);
	}

	for (const PolicyVersionKey& key : _recentOpponentStack.GetProtectedVersions())
		protectedVersions.insert(key);

	return std::vector<PolicyVersionKey>(protectedVersions.begin(), protectedVersions.end());
}

void RocketForge::OpponentSlots::ResetArena(int arenaIdx) {
	const ArenaOpponentAssignment& oldAssignment = _assignments[arenaIdx];
	if (oldAssignment.kind == ArenaOpponentKind::RECENT)
		_counters.recentEpisodesCompleted++;
	else if (oldAssignment.kind == ArenaOpponentKind::STATIC)
		_counters.staticEpisodesCompleted++;
	AssignOpponentForEpisode(arenaIdx);
}
