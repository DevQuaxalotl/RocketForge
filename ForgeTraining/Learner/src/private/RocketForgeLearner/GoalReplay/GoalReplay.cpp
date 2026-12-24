#include "GoalReplay.h"

#include <RocketForgeLearner/Metrics/Report.h>

#include <cmath>
#include <iomanip>
#include <sstream>

using namespace RocketForge;
using RocketSim::Team;

namespace {
	std::string FormatSeconds(float seconds) {
		std::ostringstream text;
		text << std::setprecision(4) << seconds;
		return text.str();
	}
}

void RocketForge::GoalReplay::Counters::Add(const Counters& other) {
	captures += other.captures;
	goalsBanked += other.goalsBanked;
	statesBanked += other.statesBanked;
	duplicates += other.duplicates;
	fullBuckets += other.fullBuckets;
	resets += other.resets;
	replays += other.replays;
	fallbacks += other.fallbacks;
	sameScorer += other.sameScorer;
	otherScorer += other.otherScorer;
	noGoal += other.noGoal;
}

RocketForge::GoalReplay::GoalReplay(RLGC::EnvSet& envSet, const GoalReplayConfig& config, int tickSkip, uint64_t seed) :
		_envSet(envSet),
		_config(config),
		_bank(config) {
	const double saveIntervalTicks = GoalReplayConfig::Ticks(config.bucketSeconds);
	_saveIntervalSteps = std::max(1, static_cast<int>(std::lround(saveIntervalTicks / tickSkip)));

	// Enough saves to reach back to the end of the last bucket, plus the newest one, which may be too recent for any bucket.
	const uint64_t lastEdgeTicks = GoalReplayConfig::Ticks(config.firstLeadSeconds + config.bucketCount * config.bucketSeconds);
	const int saveSlots = static_cast<int>(lastEdgeTicks / (uint64_t(_saveIntervalSteps) * tickSkip)) + 1;

	const int arenaCount = static_cast<int>(envSet.arenas.size());
	_arenas.resize(arenaCount);
	_setters.resize(arenaCount);
	_stageSetters = envSet.stateSetters;

	for (int arena = 0; arena < arenaCount; arena++) {
		ArenaRecord& record = _arenas[arena];
		RLGC::StateSetter& stageSetter = *envSet.stateSetters[arena];

		// A focus-car scenario trains one car only, so it neither starts from nor feeds the bank.
		if (stageSetter.UsesFocusCar())
			continue;

		Arena& simArena = *envSet.arenas[arena];
		int blueCars = 0;
		for (const Car* car : simArena._cars)
			blueCars += car->team == Team::BLUE;

		record.replays = true;
		record.layout = RLGC::CarLayoutKey(simArena);
		record.balanced = blueCars * 2 == static_cast<int>(simArena._cars.size());
		record.random.seed(static_cast<std::default_random_engine::result_type>(RocketSim::Math::MixSeed(seed, arena)));
		record.saves.resize(saveSlots);

		// The arenas already hold their first episodes, which the stage's setter started.
		StartEpisode(record, stageSetter.setterType == RLGC::StateSetterType::Kickoff);

		_setters[arena] = std::make_unique<GoalReplayState>(*this, arena, stageSetter);
		envSet.stateSetters[arena] = _setters[arena].get();
	}
}

RocketForge::GoalReplay::~GoalReplay() {
	for (size_t arena = 0; arena < _stageSetters.size(); arena++) {
		// The arena keeps the last episode's type, which the stage's metrics read.
		if (_setters[arena])
			_stageSetters[arena]->setterType = _setters[arena]->setterType;
		_envSet.stateSetters[arena] = _stageSetters[arena];
	}
}

void RocketForge::GoalReplay::StartEpisode(ArenaRecord& record, bool source) {
	record.source = source && record.balanced;
	record.saved = record.nextSave = 0;

	// A random phase spreads the saves of different episodes over each bucket, rather than the same offsets after every kickoff.
	record.stepsUntilSave = std::uniform_int_distribution<int>(1, _saveIntervalSteps)(record.random);
}

void RocketForge::GoalReplay::FinishReplay(ArenaRecord& record, std::optional<Team> scoringTeam) {
	if (!record.replayScoringTeam)
		return;

	if (!scoringTeam)
		record.counters.noGoal++;
	else if (*scoringTeam == *record.replayScoringTeam)
		record.counters.sameScorer++;
	else
		record.counters.otherScorer++;

	record.replayScoringTeam.reset();
}

const RLGC::ArenaSnapshot* RocketForge::GoalReplay::TryReplay(int arena, Arena& simArena) {
	ArenaRecord& record = _arenas[arena];
	const std::optional<Team> noGoal;
	FinishReplay(record, noGoal);
	record.counters.resets++;

	if (RocketSim::Math::RandFloat() >= _config.replayProbability)
		return nullptr;

	const GoalReplayBank::Entry* entry = _bank.Choose(record.layout);

	if (!entry) {
		record.counters.fallbacks++;
		return nullptr;
	}

	entry->snapshot.RestoreArena(simArena);
	record.counters.replays++;
	record.usedEntry = entry->id;
	record.replayScoringTeam = entry->scoringTeam;

	// A replayed episode never feeds the bank, or replays of replays would crowd out fresh play.
	const bool source = false;
	StartEpisode(record, source);

	return &entry->snapshot;
}

void RocketForge::GoalReplay::StartSetterEpisode(int arena, RLGC::StateSetterType type) {
	StartEpisode(_arenas[arena], type == RLGC::StateSetterType::Kickoff);
}

void RocketForge::GoalReplay::ObserveStep(int arena, std::optional<Team> concedingTeam, bool terminal, bool hasOpponent) {
	ArenaRecord& record = _arenas[arena];
	if (!record.replays)
		return;

	if (concedingTeam) {
		const Team scoringTeam = RS_OPPOSITE_TEAM(*concedingTeam);
		FinishReplay(record, scoringTeam);
		if (record.source && !hasOpponent)
			BankGoal(record, _envSet.arenas[arena]->tickCount, scoringTeam);

		// A stage that plays on after a goal continues from a moment no kickoff led to.
		record.source = false;
		return;
	}

	if (terminal || !record.source || hasOpponent || --record.stepsUntilSave > 0)
		return;

	record.stepsUntilSave = _saveIntervalSteps;
	const std::vector<RLGC::Action>* policyActions = _envSet.policyActions.empty() ? nullptr : &_envSet.policyActions[arena];
	record.saves[record.nextSave].Capture(*_envSet.arenas[arena], _envSet.state.gameStates[arena], policyActions);
	record.nextSave = (record.nextSave + 1) % static_cast<int>(record.saves.size());
	record.saved = std::min(record.saved + 1, static_cast<int>(record.saves.size()));
	record.counters.captures++;
}

void RocketForge::GoalReplay::BankGoal(ArenaRecord& record, uint64_t goalTick, Team scoringTeam) {
	record.counters.goalsBanked++;

	for (int bucket = 0; bucket < _bank.BucketCount(); bucket++) {
		int candidates = 0, chosen = -1;

		// One pass draws uniformly among the bucket's saves: the k-th candidate replaces the choice with chance 1/k.
		for (int save = 0; save < record.saved; save++) {
			if (_bank.BucketOf(goalTick - record.saves[save].tickCount) != bucket)
				continue;

			candidates++;
			if (std::uniform_int_distribution<int>(1, candidates)(record.random) == 1)
				chosen = save;
		}

		if (chosen < 0)
			continue;

		GoalReplayBank::Entry entry;
		entry.snapshot = record.saves[chosen];
		entry.scoringTeam = scoringTeam;
		record.pending.push_back({bucket, std::move(entry)});
	}
}

void RocketForge::GoalReplay::Commit(uint64_t timesteps) {
	// Arena order keeps the bank's contents the same on every run with the same seed.
	for (ArenaRecord& record : _arenas) {
		for (PendingState& pending : record.pending) {
			switch (_bank.Admit(record.layout, pending.bucket, std::move(pending.entry), timesteps)) {
			case GoalReplayBank::AdmitResult::Banked:
				record.counters.statesBanked++;
				break;
			case GoalReplayBank::AdmitResult::Duplicate:
				record.counters.duplicates++;
				break;
			case GoalReplayBank::AdmitResult::BucketFull:
				record.counters.fullBuckets++;
				break;
			}
		}

		record.pending.clear();

		if (record.usedEntry)
			_bank.CountUse(record.layout, *std::exchange(record.usedEntry, std::nullopt));

		_counters.Add(record.counters);
		record.counters = {};
	}

	_expired += _bank.Expire(timesteps);
}

void RocketForge::GoalReplay::Report(RocketForge::Report& report) {
	for (int bucket = 0; bucket < _bank.BucketCount(); bucket++) {
		const float start = _config.firstLeadSeconds + bucket * _config.bucketSeconds;
		const std::string range = FormatSeconds(start) + "-" + FormatSeconds(start + _config.bucketSeconds) + "s";
		report["Goal Replay/Banked States " + range] = _bank.StatesInBucket(bucket);
	}

	report["Goal Replay/Saves"] = static_cast<double>(_counters.captures);
	report["Goal Replay/Source Goals"] = static_cast<double>(_counters.goalsBanked);
	report["Goal Replay/States Banked"] = static_cast<double>(_counters.statesBanked);
	report["Goal Replay/Duplicates Rejected"] = static_cast<double>(_counters.duplicates);
	report["Goal Replay/Full Bucket Rejections"] = static_cast<double>(_counters.fullBuckets);
	report["Goal Replay/Expired"] = static_cast<double>(_expired);
	report["Goal Replay/Replays Started"] = static_cast<double>(_counters.replays);
	report["Goal Replay/Fallbacks"] = static_cast<double>(_counters.fallbacks);
	if (_counters.resets > 0)
		report["Goal Replay/Replayed Episode Share"] = double(_counters.replays) / _counters.resets;

	const uint64_t outcomes = _counters.sameScorer + _counters.otherScorer + _counters.noGoal;

	if (outcomes > 0) {
		report["Goal Replay/Outcome Same Scorer"] = double(_counters.sameScorer) / outcomes;
		report["Goal Replay/Outcome Other Scorer"] = double(_counters.otherScorer) / outcomes;
		report["Goal Replay/Outcome No Goal"] = double(_counters.noGoal) / outcomes;
	}

	_counters = {};
	_expired = 0;
}

RocketForge::GoalReplayState::GoalReplayState(GoalReplay& replay, int arena, RLGC::StateSetter& stageSetter) :
		_replay(replay),
		_arena(arena),
		_stageSetter(stageSetter) {
	setterType = stageSetter.setterType;
	trainingFocusCarId = stageSetter.trainingFocusCarId;
	maxEpisodeSeconds = stageSetter.maxEpisodeSeconds;
}

void RocketForge::GoalReplayState::ResetArena(Arena* arena) {
	_restored = _replay.TryReplay(_arena, *arena);

	if (_restored) {
		setterType = RLGC::StateSetterType::GoalReplay;
		trainingFocusCarId = -1;
		maxEpisodeSeconds = -1;
		return;
	}

	_stageSetter.ResetArena(arena);
	setterType = _stageSetter.setterType;
	trainingFocusCarId = _stageSetter.trainingFocusCarId;
	maxEpisodeSeconds = _stageSetter.maxEpisodeSeconds;
	_replay.StartSetterEpisode(_arena, setterType);
}

const RLGC::StateSetter& RocketForge::GoalReplayState::LastResetSetter() const {
	return _restored ? *this : _stageSetter.LastResetSetter();
}
