#include "EntropyController.h"
#include "EntropyGradientProbe.h"

#include <RocketForgeLearner/Training/PerModeEntropy.h>
#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <utility>
#include <vector>

namespace RocketForge {
	namespace {
		/** How many standard errors either side of the estimate the ratio range spans. */
		constexpr double STANDARD_ERRORS = 2;

		/** Caps the log-ratio error that feeds the integral step, so one far-off estimate can't dominate. */
		constexpr double MAX_LOG_ERROR = 2;

		/** Caps each decision's change to the coefficient at 5%. */
		constexpr double MAX_RELATIVE_STEP = 0.05;

		/** Keeps the log finite when the upper ratio bound is zero. */
		constexpr double MIN_RATIO_FOR_LOG = 1e-12;

		/** The gain is per million timesteps. */
		constexpr double STEPS_PER_MILLION = 1e6;

		/** A metric in the Entropy Controller section; suffix is empty or a team size such as " 2v2". */
		std::string ControllerMetric(const char* name, const std::string& suffix) {
			return std::string("Entropy Controller/") + name + suffix;
		}

		/** One of the controller's internals, which only reach W&B when debug metrics are on. */
		std::string ControllerDebugMetric(const char* name, const std::string& suffix) {
			return std::string("Debug/Entropy Controller ") + name + suffix;
		}

		/**
		 * Version 3: the identity names only the policy architecture, a calibrated flag replaces the saved settings.
		 * One group's coefficient and window, with the group's player count, which earlier builds left out.
		 * The training segment and the window of per-update estimates came later; a block without them loads an empty window.
		 */
		constexpr int POOLED_CHECKPOINT_VERSION = 3;

		/**
		 * Version 4: one coefficient and window per team size, saved only when several team sizes are controlled apart.
		 * A controller of one group still saves version 3, so its checkpoints stay readable by earlier builds.
		 */
		constexpr int TEAM_CHECKPOINT_VERSION = 4;

		/** Player counts of the team sizes that can have their own Entropy Scale. */
		constexpr int PLAYERS_1V1 = 2;
		constexpr int PLAYERS_2V2 = 4;
		constexpr int PLAYERS_3V3 = 6;

		double Ratio(double refinement, double perpendicularSquared) {
			if (refinement <= 0)
				return 0;

			return perpendicularSquared > 0 ? refinement / std::sqrt(perpendicularSquared) : std::numeric_limits<double>::infinity();
		}
	}

	EntropyDecision DecideEntropyCoefficient(
		const EntropyControllerConfig& config,
		double used,
		double entropy,
		const EntropyGradientEstimate& estimate,
		double timesteps
	) {
		const double refinementMargin = STANDARD_ERRORS * estimate.refinementSE;
		const double perpendicularMargin = STANDARD_ERRORS * estimate.perpendicularSE;
		const double upperSquared = estimate.perpendicularSquared + perpendicularMargin;

		EntropyDecision out{};
		out.proposedCoefficient = used;

		// An entirely nonpositive interval has no usable denominator.
		// Treating it as an infinite ratio would force a maximum decrease on a failed measurement.
		if (!estimate.valid || !std::isfinite(entropy) || upperSquared <= 0) {
			out.invalidWindow = true;

			return out;
		}

		out.lowerRatio = Ratio(estimate.refinement - refinementMargin, upperSquared);
		out.upperRatio = Ratio(estimate.refinement + refinementMargin, estimate.perpendicularSquared - perpendicularMargin);

		double error;

		if (out.lowerRatio > config.targetRatio) {
			out.direction = -1;
			error = std::max(std::log(config.targetRatio) - std::log(out.lowerRatio), -MAX_LOG_ERROR);
			out.gated = config.minEntropy > 0 && entropy < config.minEntropy;
		} else if (out.upperRatio < config.targetRatio) {
			out.direction = 1;
			error = std::min(std::log(config.targetRatio) - std::log(std::max(out.upperRatio, MIN_RATIO_FOR_LOG)), MAX_LOG_ERROR);
			out.gated = entropy > config.maxEntropy;
		} else {
			return out;
		}

		if (!out.gated) {
			const double cap = std::log1p(MAX_RELATIVE_STEP);
			const double logStep = config.gainPerMillionSteps * error * timesteps / STEPS_PER_MILLION;
			const double step = std::exp(std::clamp(logStep, -cap, cap));
			out.proposedCoefficient = std::clamp(used * step, config.minCoefficient, config.maxCoefficient);
		}

		return out;
	}

	EntropyController::EntropyController(const LearnerConfig& config) :
			_settings(*config.PPO().useEntropyController),
			_segmentId(config.runtime.segmentId),
			_initialCoefficient(config.policyUpdate.entropyScale.Get()) {
		// AlgorithmValidationError rejects these settings before the learner builds the controller.
		RG_ASSERT(_settings.ValidationError(config.policyUpdate.entropyScale) == nullptr);
		_initialCoefficient = std::clamp(_initialCoefficient, _settings.minCoefficient, _settings.maxCoefficient);

		const auto& update = config.policyUpdate;
		for (const auto& [players, scale] :
			 {std::pair{PLAYERS_1V1, update.entropyScale1v1}, {PLAYERS_2V2, update.entropyScale2v2}, {PLAYERS_3V3, update.entropyScale3v3}
			 }) {
			if (scale)
				_teamStarts[players] = std::clamp(static_cast<double>(*scale), _settings.minCoefficient, _settings.maxCoefficient);
		}

		Reset();
	}

	double EntropyController::StartingCoefficient(int players) const {
		const auto start = _teamStarts.find(players);
		return start == _teamStarts.end() ? _initialCoefficient : start->second;
	}

	double EntropyController::CoefficientFor(int players) const {
		const auto team = _teams.find(players);
		return team == _teams.end() ? StartingCoefficient(players) : team->second.coefficient;
	}

	double EntropyController::Coefficient() const {
		std::vector<int> keys = _active;

		if (keys.empty()) {
			for (const auto& [players, team] : _teams)
				keys.push_back(players);
		}

		if (keys.empty())
			return _initialCoefficient;

		double sum = 0;
		for (int players : keys)
			sum += CoefficientFor(players);

		return sum / static_cast<double>(keys.size());
	}

	torch::Tensor EntropyController::RowCoefficients(const torch::Tensor& playerCounts) {
		std::vector<int> present;

		const torch::Tensor modes =
			playerCounts.defined() ? EntropyModePlayerCounts(playerCounts.reshape({-1}).to(torch::kCPU)) : torch::Tensor();

		if (modes.defined() && modes.numel() > 0) {
			const torch::Tensor unique = std::get<0>(torch::_unique(modes));
			for (const int64_t players : TENSOR_TO_VEC<int64_t>(unique))
				present.push_back(static_cast<int>(players));
		}

		if (present.empty())
			present.push_back(0);

		_active = present;

		// Rows without team sizes, or from before any rollout, form one group that the team sizes now replace.
		const auto ungrouped = _teams.find(0);
		const bool replaceUngrouped = ungrouped != _teams.end() && present != std::vector<int>{0};

		for (int players : present) {
			if (_teams.contains(players))
				continue;

			TeamControl team;
			team.coefficient = StartingCoefficient(players);

			if (replaceUngrouped) {
				// A restored coefficient carries over to every team size, but its window measured all of them together.
				if (ungrouped->second.restored) {
					team.coefficient = ungrouped->second.coefficient;
					team.restored = true;
				}

				if (present.size() == 1) {
					team.window = ungrouped->second.window;
					team.windowTimesteps = ungrouped->second.windowTimesteps;
					team.invalidWindows = ungrouped->second.invalidWindows;
				}
			}

			_teams.emplace(players, std::move(team));
		}

		if (replaceUngrouped)
			_teams.erase(0);

		if (present.size() == 1)
			return {};

		torch::Tensor coefficients = torch::empty({modes.numel()}, torch::kFloat32);
		for (int players : present)
			coefficients.masked_fill_(modes == players, _teams.at(players).coefficient);

		return coefficients;
	}

	void EntropyController::AddToWindow(TeamControl& team, const EntropyWindowSample& sample) const {
		const double values[] = {
			sample.refinement,
			sample.perpendicularSquared,
			sample.rawPerpendicularSquared,
			sample.directionCorrection,
			sample.entropyGradientNorm
		};

		if (!(sample.timesteps > 0) || !std::all_of(std::begin(values), std::end(values), [](double x) { return std::isfinite(x); }))
			return;

		team.window.push_back(sample);
		team.windowTimesteps += sample.timesteps;

		// Updates can hold a few more rows than an iteration's timesteps, so a window at its smallest allowed size
		// keeps the updates a decision needs rather than trimming below them.
		while (team.window.size() > static_cast<size_t>(MIN_WINDOW_UPDATES) &&
			   team.windowTimesteps - team.window.front().timesteps >= _settings.windowTimesteps) {
			team.windowTimesteps -= team.window.front().timesteps;
			team.window.pop_front();
		}
	}

	EntropyDecision EntropyController::Evaluate(
		TeamControl& team,
		const EntropyGradientEstimate& estimate,
		double entropy,
		double timesteps,
		const std::string& suffix,
		Report& report
	) {
		const EntropyDecision decision = DecideEntropyCoefficient(_settings, team.coefficient, entropy, estimate, timesteps);

		if (decision.invalidWindow)
			++team.invalidWindows;

		report[ControllerDebugMetric("Evaluated", suffix)] = 1;
		report[ControllerMetric("Invalid Window", suffix)] = decision.invalidWindow;
		report[ControllerDebugMetric("Invalid Windows", suffix)] = static_cast<double>(team.invalidWindows);
		report[ControllerMetric("Decision", suffix)] = decision.direction;
		report[ControllerMetric("Gated", suffix)] = decision.gated;
		report[ControllerDebugMetric("Proposed Coefficient", suffix)] = decision.proposedCoefficient;

		if (!estimate.valid)
			return decision;

		// The window averages updates that trained under earlier coefficients.
		// Pressure applies the current coefficient, before this decision changes it, to their mean entropy gradient norm.
		const double pressure = team.coefficient * estimate.entropyGradientNorm;
		report[ControllerDebugMetric("Entropy Gradient Norm", suffix)] = estimate.entropyGradientNorm;
		report[ControllerDebugMetric("Entropy Pressure", suffix)] = pressure;
		report[ControllerDebugMetric("Net Refinement", suffix)] = estimate.refinement - pressure;
		report[ControllerDebugMetric("Refinement", suffix)] = estimate.refinement;
		report[ControllerDebugMetric("Refinement SE", suffix)] = estimate.refinementSE;
		report[ControllerDebugMetric("Raw Perpendicular Squared", suffix)] = estimate.rawPerpendicularSquared;
		report[ControllerDebugMetric("Direction Correction", suffix)] = estimate.directionCorrection;
		report[ControllerDebugMetric("Perpendicular Squared", suffix)] = estimate.perpendicularSquared;
		report[ControllerDebugMetric("Perpendicular SE", suffix)] = estimate.perpendicularSE;

		if (pressure > 0)
			report[ControllerMetric("Refinement To Pressure", suffix)] = estimate.refinement / pressure;

		if (!decision.invalidWindow && std::isfinite(decision.lowerRatio))
			report[ControllerDebugMetric("Ratio Lower", suffix)] = decision.lowerRatio;
		if (!decision.invalidWindow && std::isfinite(decision.upperRatio))
			report[ControllerDebugMetric("Ratio Upper", suffix)] = decision.upperRatio;

		return decision;
	}

	void EntropyController::Observe(
		const ExperienceTensors& rollout,
		const std::vector<ExperienceTensors>& batches,
		NetworkSet& models,
		const LearnerConfig& config,
		Report& report,
		PolicyUpdateState* recordings
	) {
		// A rollout that RowCoefficients hasn't seen, as in a direct test, is one group of every row.
		if (_active.empty()) {
			_active = {_teams.contains(0) || _teams.empty() ? 0 : _teams.begin()->first};
			_teams.try_emplace(_active.front(), TeamControl{.coefficient = StartingCoefficient(_active.front())});
		}

		if (_active.size() == 1) {
			// One team size measures every row, exactly as a controller of a single group does.
			const int players = _active.front();
			const std::string suffix = players > 0 ? " " + TeamSizeLabel(players) : "";
			ObserveTeam(_teams.at(players), 0, suffix, rollout, batches, models, config, report, recordings);
			return;
		}

		for (int players : _active) {
			ObserveTeam(_teams.at(players), players, " " + TeamSizeLabel(players), rollout, batches, models, config, report, recordings);
		}
	}

	void EntropyController::ObserveTeam(
		TeamControl& team,
		int players,
		const std::string& suffix,
		const ExperienceTensors& rollout,
		const std::vector<ExperienceTensors>& batches,
		NetworkSet& models,
		const LearnerConfig& config,
		Report& report,
		PolicyUpdateState* recordings
	) {
		report[ControllerMetric("Coefficient", suffix)] = team.coefficient;
		report[ControllerMetric("Next Coefficient", suffix)] = team.coefficient;
		report[ControllerDebugMetric("Evaluated", suffix)] = 0;
		if (batches.empty() || !rollout.arenaIndices.defined())
			return;

		EntropyGradientSample sample =
			MeasureEntropyGradients(rollout, batches, models, config, _settings.arenaGroups, recordings, players);

		// Pooling gradients across updates would cancel the perpendicular component, whose direction changes as training moves the policy.
		// Each update is estimated on its own, and the window averages those estimates.
		const EntropyGradientEstimate update =
			sample.groupSums.defined() ? EstimatePooledEntropyGradients(sample.groupSums) : EntropyGradientEstimate{};

		if (!update.valid) {
			// A poisoned estimate would contaminate every decision until it aged out.
			report[ControllerDebugMetric("Rejected Sample", suffix)] = 1;

			return;
		}

		const double timesteps = static_cast<double>(sample.rows);

		report[ControllerDebugMetric("Probe Entropy", suffix)] = sample.meanEntropy;
		report[ControllerDebugMetric("Gate Entropy", suffix)] = sample.shareOfMaxEntropy;
		report[ControllerDebugMetric("All Actions Entropy", suffix)] = sample.allActionsEntropy;
		report[ControllerDebugMetric("Probe Rows", suffix)] = sample.rows;

		if (sample.allActionsEntropy > 0)
			report[ControllerDebugMetric("Gate To All Actions", suffix)] = sample.shareOfMaxEntropy / sample.allActionsEntropy;

		const EntropyWindowSample windowSample{
			.refinement = update.refinement,
			.perpendicularSquared = update.perpendicularSquared,
			.rawPerpendicularSquared = update.rawPerpendicularSquared,
			.directionCorrection = update.directionCorrection,
			.entropyGradientNorm = update.entropyGradientNorm,
			.timesteps = timesteps,
		};
		AddToWindow(team, windowSample);

		report[ControllerMetric("Window Updates", suffix)] = static_cast<double>(team.window.size());
		report[ControllerDebugMetric("Window Timesteps", suffix)] = team.windowTimesteps;

		// Decisions need a quarter of the window and at least four updates, enough for their spread to give a usable standard error.
		const bool filled = team.windowTimesteps >= MIN_WINDOW_FILL * static_cast<double>(_settings.windowTimesteps);

		if (!filled || team.window.size() < static_cast<size_t>(MIN_WINDOW_UPDATES))
			return;

		const EntropyDecision decision =
			Evaluate(team, EstimateEntropyWindow(team.window), sample.shareOfMaxEntropy, timesteps, suffix, report);

		if (_settings.mode == EntropyControlMode::Adaptive)
			team.coefficient = decision.proposedCoefficient;

		report[ControllerMetric("Next Coefficient", suffix)] = team.coefficient;
	}

	void EntropyController::Reset() {
		_teams.clear();
		_active.clear();
		_teams.emplace(0, TeamControl{.coefficient = _initialCoefficient});
	}

	namespace {
		/** One team size's saved state; player count 0 is the group of every row. */
		struct SavedTeam {
			int players = 0;
			double coefficient = std::numeric_limits<double>::quiet_NaN();
			std::vector<EntropyWindowSample> window;

			void Serialize(JsonArchive& ar) {
				ar.Field("players", players);
				ar.Field("coefficient", coefficient);
				ar.Field("window", window);
			}
		};
	}

	void EntropyController::SerializeCheckpoint(JsonArchive& ar, const std::string& identity) {
		if (ar.IsLoading())
			Reset();

		const bool savesTeams = ar.IsSaving() && _teams.size() > 1;
		std::string savedIdentity = ar.IsSaving() ? identity : "";
		int version = ar.IsSaving() ? (savesTeams ? TEAM_CHECKPOINT_VERSION : POOLED_CHECKPOINT_VERSION) : 0;

		// Only an adaptive run calibrates its coefficients; a shadow run's are the configured ones.
		bool calibrated = ar.IsSaving() ? _settings.mode == EntropyControlMode::Adaptive : false;
		std::string savedSegment = ar.IsSaving() ? _segmentId : "";
		ar.Field("version", version);
		ar.Field("identity", savedIdentity);
		ar.Field("calibrated", calibrated);
		ar.Field("segment", savedSegment);

		std::vector<SavedTeam> teams;

		if (savesTeams) {
			for (const auto& [players, team] : _teams)
				teams.push_back({players, team.coefficient, std::vector<EntropyWindowSample>(team.window.begin(), team.window.end())});

			ar.Field("teams", teams);
			return;
		}

		if (ar.IsSaving()) {
			const auto& [group, team] = *_teams.begin();
			int players = group;
			double coefficient = team.coefficient;
			std::vector<EntropyWindowSample> window(team.window.begin(), team.window.end());
			ar.Field("players", players);
			ar.Field("coefficient", coefficient);
			ar.Field("window", window);
			return;
		}

		// A run without a saved block has nothing to restore.
		const nlohmann::json* saved = ar.RawLoad();
		if (!saved || saved->empty())
			return;

		if (version == TEAM_CHECKPOINT_VERSION) {
			ar.Field("teams", teams);
		} else if (version == POOLED_CHECKPOINT_VERSION) {
			// A block without its player count may have measured several team sizes together, so it loads as the group of every row.
			SavedTeam pooled;
			ar.Field("players", pooled.players);
			ar.Field("coefficient", pooled.coefficient);
			ar.Field("window", pooled.window);
			teams.push_back(std::move(pooled));
		}

		const bool adaptive = _settings.mode == EntropyControlMode::Adaptive;
		const char* discardReason = nullptr;
		if (!ar.GetErrors().empty())
			discardReason = "it can't be read";
		else if (version != TEAM_CHECKPOINT_VERSION && version != POOLED_CHECKPOINT_VERSION)
			discardReason = "its version differs";
		else if (savedIdentity != identity)
			discardReason = "it belongs to a different policy architecture";

		if (discardReason) {
			if (adaptive)
				RG_LOG("Entropy controller: discarded the saved coefficients because " << discardReason << "; using " << Coefficient());

			return;
		}

		_teams.clear();

		for (const SavedTeam& savedTeam : teams) {
			// Uneven matchups share their larger team's control, so a separate 1v2 or 2v3 that an earlier build saved is dropped.
			if (EntropyModePlayers(savedTeam.players) != savedTeam.players)
				continue;

			TeamControl& team = _teams[savedTeam.players];
			team.coefficient = StartingCoefficient(savedTeam.players);

			// A new segment can train toward different rewards, so only a resume of the same segment continues the average.
			// Any other start refills the window.
			if (savedSegment == _segmentId) {
				for (const EntropyWindowSample& sample : savedTeam.window)
					AddToWindow(team, sample);
			}

			// Shadow mode always trains with the configured coefficients.
			if (!adaptive)
				continue;

			const char* teamDiscardReason = nullptr;
			if (!calibrated)
				teamDiscardReason = "a shadow-mode run saved it";
			else if (!(std::isfinite(savedTeam.coefficient) && savedTeam.coefficient > 0))
				teamDiscardReason = "its coefficient is missing";

			if (teamDiscardReason) {
				const std::string label = savedTeam.players > 0 ? TeamSizeLabel(savedTeam.players) + " " : "";
				RG_LOG(
					"Entropy controller: discarded the saved " << label << "coefficient because " << teamDiscardReason << "; using "
															   << team.coefficient
				);
				continue;
			}

			// Changed settings keep the policy's coefficient and steer it toward their own targets from there.
			team.coefficient = std::clamp(savedTeam.coefficient, _settings.minCoefficient, _settings.maxCoefficient);
			team.restored = true;
		}

		if (_teams.empty())
			Reset();
	}
}
