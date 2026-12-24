#include "SkillMatchRun.h"

#include <RocketForgeLearner/Ratings/DropshotSkillFloors.h>
#include <RocketForgeLearner/Ratings/SkillTestRuntime.h>

#include <algorithm>
#include <map>
#include <stdexcept>

using namespace RocketForge;

RocketForge::SkillMatchRun::SkillMatchRun(
	const RLGC::EnvSetConfig& envSetConfig,
	const SkillTrackerConfig& config,
	const torch::Device& device
) :
		_envSetConfig(envSetConfig),
		_config(config),
		_device(device) {
}

bool RocketForge::SkillMatchRun::SharesLearnerTiming(const FixedSeriesOpponent& player, const RLGC::EnvSetConfig& envSetConfig) {
	return player.runtime.tickSkip == envSetConfig.tickSkip && player.runtime.actionDelay == envSetConfig.actionDelay;
}

int RocketForge::SkillMatchRun::AddPlayer(const FixedSeriesOpponent& player) {
	const bool sharesTiming = SharesLearnerTiming(player, _envSetConfig);

	// Both sides of a slot share one obs builder when they share the learner's components,
	// which keeps their observations in step only while they act on the same ticks.
	if (player.sharesLearnerComponents && !sharesTiming)
		throw std::invalid_argument("Skill series player " + player.label + " shares the learner's components but not its timing.");

	const int playerIdx = (int)_runtimes.size();

	if (player.sharesLearnerComponents) {
		const auto added = std::find_if(_runtimes.begin(), _runtimes.end(), [&](const PolicyMatchRuntime& runtime) {
			return runtime.runtimeGroup == LEARNER_RUNTIME_GROUP && runtime.models == player.runtime.models;
		});
		if (added != _runtimes.end())
			return (int)(added - _runtimes.begin());
	}

	// Slots cache obs/action components by runtime group, so each runtime with components of its own gets its own group.
	PolicyMatchRuntime& runtime = _runtimes.emplace_back(player.runtime);
	runtime.runtimeGroup = player.sharesLearnerComponents ? LEARNER_RUNTIME_GROUP : LEARNER_RUNTIME_GROUP + 1 + playerIdx;
	_needsIndependentTiming = _needsIndependentTiming || !sharesTiming;

	return playerIdx;
}

void RocketForge::SkillMatchRun::AddGameSet(SkillGameSet& games) {
	_gameSets.push_back(&games);
}

PolicyMatchTiming RocketForge::SkillMatchRun::Play() {
	const auto everySetIsComplete = [&] {
		return std::all_of(_gameSets.begin(), _gameSets.end(), [](const SkillGameSet* games) { return games->IsComplete(); });
	};

	/** One team size's games. */
	struct TeamSizeGames {
		/**
		 * Games waiting for a slot, by their floor's holes.
		 * Games on whole floors last longest, so starting them first shortens the run.
		 */
		std::multimap<int, PolicyMatchTask> waiting;
		int playing = 0;

		/** Slots whose arena was built for this size and whose game has ended. */
		int freeArenas = 0;

		float WaitingPerArena() const { return (float)waiting.size() / (playing + 1); }
	};

	std::map<int, TeamSizeGames> teamSizes;
	std::vector<int> inFlight(_gameSets.size(), 0);

	const bool attachRuntimeComponents = true;
	PolicyMatchRunnerParams params;
	params.runtimes = _runtimes;
	params.device = _device;
	params.numSlots = GetSkillMaxArenas(_config, _envSetConfig);
	params.tickSkip = _envSetConfig.tickSkip;
	params.actionDelay = _envSetConfig.actionDelay;
	params.noGoalSteps = GetSkillMaxGameSteps(_config, _envSetConfig);
	params.independentSlotTiming = _needsIndependentTiming;
	params.useSharedCudaGraph = true;
	params.makeArena = [&](const PolicyMatchTask& task) {
		return MakeSkillPolicyMatchArena(_envSetConfig, task.teamSize, attachRuntimeComponents);
	};

	params.fillPendingTasks = [&](std::vector<PolicyMatchTask>& pendingTasks, int activeSlots, int targetQueueSize) {
		// An inconclusive test completes its rating games early, while its reference games play on.
		for (auto& [teamSize, games] : teamSizes)
			std::erase_if(games.waiting, [&](const auto& game) { return _gameSets[game.second.userValues.back()]->IsComplete(); });

		for (size_t setIdx = 0; setIdx < _gameSets.size(); setIdx++) {
			std::vector<PolicyMatchTask> added;
			_gameSets[setIdx]->AddGames(added, inFlight[setIdx], targetQueueSize);
			inFlight[setIdx] += (int)added.size();

			for (PolicyMatchTask& task : added) {
				task.userValues.back() = (int)setIdx;
				const int holes = DropshotSkillFloors::BrokenTilesPerSide(task.snapshot);
				teamSizes[task.teamSize].waiting.emplace(holes, std::move(task));
			}
		}

		const auto freeSlots = [&] { return targetQueueSize - (int)pendingTasks.size() - activeSlots; };

		// Starts a waiting game, and returns whether there was one and room for it.
		const auto startWaiting = [&](TeamSizeGames& games) {
			if (games.waiting.empty() || freeSlots() <= 0)
				return false;

			pendingTasks.push_back(std::move(games.waiting.extract(games.waiting.begin()).mapped()));
			games.playing++;

			return true;
		};

		// An arena is slow to build and is built for one team size, so a freed slot keeps its size while games of that size wait.
		int waitingGames = 0;

		for (auto& [teamSize, games] : teamSizes) {
			while (games.freeArenas > 0 && startWaiting(games))
				games.freeArenas--;

			waitingGames += (int)games.waiting.size();
		}

		// Every game stops while arenas are built, and a batch of them builds in parallel as fast as one.
		const int buildBatch = std::min({RLGC::g_ThreadPool.GetNumThreads(), std::max(1, targetQueueSize / 2), waitingGames});
		if (waitingGames == 0 || freeSlots() < buildBatch)
			return;

		// The other slots go to the size with the most games left for each of its arenas, so that the sizes run out of games together.
		const auto hasFewerPerArena = [](const auto& a, const auto& b) { return a.second.WaitingPerArena() < b.second.WaitingPerArena(); };
		auto next = teamSizes.end();

		do {
			next = std::max_element(teamSizes.begin(), teamSizes.end(), hasFewerPerArena);
		} while (startWaiting(next->second));

		for (auto& [teamSize, games] : teamSizes)
			games.freeArenas = 0;
	};

	params.isSchedulingComplete = [&] {
		return std::all_of(teamSizes.begin(), teamSizes.end(), [](const auto& entry) { return entry.second.waiting.empty(); }) &&
			std::none_of(_gameSets.begin(), _gameSets.end(), [](const SkillGameSet* games) { return games->HasMoreGames(); });
	};

	// Slots take pending games of their own team size first, so whatever is left can only start in a rebuilt arena.
	params.isArenaLayoutComplete = [](int, int, int) { return true; };

	params.onFinished = [&](const PolicyMatchFinish& finish) {
		const int setIdx = finish.task.userValues.back();
		inFlight[setIdx]--;
		TeamSizeGames& games = teamSizes[finish.task.teamSize];
		games.playing--;
		games.freeArenas++;
		_gameSets[setIdx]->OnFinished(finish);

		return everySetIsComplete();
	};

	return (_needsIndependentTiming ? RunPolicyMatchVariableTimingSlots(params) : RunPolicyMatchSlots(params)).timing;
}
