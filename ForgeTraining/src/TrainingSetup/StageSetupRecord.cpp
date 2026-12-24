#include "TrainingStage.h"

#include <RLGymCPP/TypeName.h>

#include <memory>
#include <set>
#include <string>
#include <typeinfo>
#include <utility>

namespace RocketForge {

	namespace {
		using Settings = std::map<std::string, std::string>;

		/** Adds value under name, or under "name (2)" and so on when the name is taken. */
		void AddNumbered(Settings& settings, const std::string& name, const std::string& value) {
			std::string key = name;

			for (int copy = 2; settings.contains(key); ++copy)
				key = name + " (" + std::to_string(copy) + ")";

			settings.emplace(key, value);
		}

		std::string JoinText(const std::vector<std::string>& parts) {
			std::string text;

			for (const std::string& part : parts) {
				if (!part.empty())
					text += (text.empty() ? "" : ", ") + part;
			}

			return text;
		}

		std::string DescribeAdaptiveWeight(const RLGC::AdaptiveWeightSettings& adaptive) {
			if (!adaptive.enabled)
				return {};

			return RLGC::SettingsText({
				{"adaptive target", adaptive.normalizedTargetPerStep},
				{"min weight", adaptive.minWeight},
				{"max weight", adaptive.maxWeight},
				{"ema half-life", adaptive.emaHalfLifeSteps},
				{"weight half-life", adaptive.weightHalfLifeSteps},
				{"max aggregation", adaptive.aggregation == RLGC::AdaptiveAggregation::Max ? 1.f : 0.f},
				{"regulate", adaptive.mode == RLGC::AdaptiveMode::Regulate ? 1.f : 0.f},
				{"punishment", adaptive.punishment ? 1.f : 0.f},
				{"mastered ratio", adaptive.masteredRatio},
				{"relearn ratio", adaptive.relearnRatio},
				{"sustain steps", adaptive.sustainSteps},
				{"deadband", adaptive.regulateDeadband},
				{"ease start", adaptive.easeStartRatio},
				{"ease end", adaptive.easeEndRatio},
				{"ease exponent", adaptive.easeExponent},
			});
		}

		Settings RecordRewards(const TrainingStage& stage, int maxTeamSize) {
			// The setup's reward table already compares these weights, so listing them here would report each change twice.
			// A stage that overrides only GetRewards(int) gives the table different ones.
			std::set<std::pair<std::string, float>> weightsInTable;

			if (maxTeamSize == 1) {
				for (const RLGC::WeightedReward& weighted : stage.GetConfiguredRewards()) {
					const std::unique_ptr<RLGC::Reward> reward(weighted.reward);
					weightsInTable.emplace(reward->GetName(), weighted.weight);
				}
			}

			Settings settings;

			for (const RLGC::WeightedReward& weighted : stage.GetConfiguredRewards(maxTeamSize)) {
				const std::unique_ptr<RLGC::Reward> reward(weighted.reward);
				if (weighted.weight == 0.f)
					continue;

				const bool weightIsInTable = weightsInTable.contains({reward->GetName(), weighted.weight});
				const std::string weight = weightIsInTable ? std::string() : RLGC::SettingsText({{"weight", weighted.weight}});
				AddNumbered(
					settings,
					reward->GetName(),
					JoinText({weight, reward->DescribeSettings(), DescribeAdaptiveWeight(weighted.adaptiveSettings)})
				);
			}

			return settings;
		}

		Settings RecordStateSetters(const std::vector<WeightedStateSetter>& setters) {
			Settings settings;

			for (const WeightedStateSetter& weighted : setters) {
				const std::unique_ptr<RLGC::StateSetter> setter(weighted.stateSetter);
				if (!setter || weighted.weight == 0.f)
					continue;

				const std::string timeLimit =
					setter->maxEpisodeSeconds > 0.f ? RLGC::SettingsText({{"max seconds", setter->maxEpisodeSeconds}}) : std::string();
				AddNumbered(
					settings,
					RLGC::StableTypeName(typeid(*setter)),
					JoinText({RLGC::SettingsText({{"weight", weighted.weight}}), timeLimit, setter->DescribeSettings()})
				);
			}

			return settings;
		}

		void AddPhaseOffset(Settings& settings, const std::string& name, const ScheduledFloat& schedule) {
			if (schedule.IsScheduled() && schedule.phaseOffsetRadians != 0.f)
				settings.emplace(name + " Phase Offset", RLGC::SettingsText({{"radians", schedule.phaseOffsetRadians}}));
		}
	}

	StageSetupRecord TrainingStage::RecordSetup() const {
		StageSetupRecord record;

		for (const int maxTeamSize : TrainedMaxTeamSizes())
			record["Rewards (Team Size " + std::to_string(maxTeamSize) + ")"] = RecordRewards(*this, maxTeamSize);

		record["State Setters"] = RecordStateSetters(GetStateSetters());

		Settings& endConditions = record["End Conditions"];
		for (const std::unique_ptr<RLGC::TerminalCondition>& condition : GetTerminalConditions())
			AddNumbered(endConditions, RLGC::StableTypeName(typeid(*condition)), condition->DescribeSettings());

		// Each group is written even when it's empty: a group that only one side has is one that side's build didn't record.
		Settings& options = record["Stage Options"];
		options["Kickoffs In Uneven Matchups"] = disableKickoffsForUnfairMatchups ? "off" : "on";

		// The policy's folder name alone, because the folders above it differ between machines.
		if (const std::optional<GuidingPolicyConfig>& guiding = learnerConfig.policyUpdate.guidingPolicy) {
			const std::string folder = (guiding->path / "").parent_path().filename().string();
			options["Guiding Policy"] = folder + ", " + RLGC::SettingsText({{"strength", guiding->strength}});
		}

		if (!learnerConfig.opponents.staticOpponentSelectionKey.empty())
			options["Static Opponent"] = learnerConfig.opponents.staticOpponentSelectionKey;

		AddPhaseOffset(options, "Entropy Scale", learnerConfig.policyUpdate.entropyScale);
		AddPhaseOffset(options, "Policy LR", learnerConfig.training.policy.learningRate);
		AddPhaseOffset(options, "Critic LR", learnerConfig.training.critic.learningRate);

		return record;
	}
}
