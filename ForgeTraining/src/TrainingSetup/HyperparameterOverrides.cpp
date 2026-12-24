#include "HyperparameterOverrides.h"

#include "TrainingStage.h"
#include "TrainingSetupSnapshot.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <RocketForgeInference/Agents/AgentComponentRegistry.h>
#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>
#include <RocketForgeLearner/Critic/DecomposedCriticConfig.h>
#include <RocketForgeLearner/Optimizers/CustomOptimizer.h>
#include <RocketForgeLearner/Training/ScheduledValue.h>
#include <RLGymCPP/Framework.h>

#include <cctype>
#include <charconv>
#include <cstdint>
#include <optional>
#include <regex>
#include <stdexcept>
#include <type_traits>

using namespace std;

namespace RocketForge
{
	namespace
	{
		string Trim(const string& text)
		{
			const size_t first = text.find_first_not_of(" \t\r\n");
			if (first == string::npos)
				return {};

			const size_t last = text.find_last_not_of(" \t\r\n");
			return text.substr(first, last - first + 1);
		}

		/**
		 * Trims a number and drops the separators of one such as 1,000,000 or 1_000_000.
		 * A comma that doesn't separate thousands, such as the one in 0,5, stays, so the text doesn't parse.
		 */
		string CleanNumberText(const string& text)
		{
			static const regex THOUSANDS(R"([+-]?[1-9][0-9]{0,2}(,[0-9]{3})+([.eE][^,]*)?)");

			const string trimmed = Trim(text);
			const bool dropCommas = regex_match(trimmed, THOUSANDS);
			string result;
			result.reserve(trimmed.size());

			for (char ch : trimmed) {
				if ((ch == ',' && dropCommas) || ch == '\'' || ch == '_')
					continue;
				result.push_back(ch);
			}

			return result;
		}

		string Lower(const string& text)
		{
			string result = Trim(text);
			for (char& ch : result)
				ch = static_cast<char>(tolower(static_cast<unsigned char>(ch)));

			return result;
		}

		bool TryParseInt64(const string& text, int64_t& out)
		{
			const string cleaned = CleanNumberText(text);
			try {
				size_t consumed = 0;
				const int64_t value = stoll(cleaned, &consumed);
				if (consumed == cleaned.size()) {
					out = value;
					return true;
				}
			} catch (...) {}

			return false;
		}

		bool TryParseUint64(const string& text, uint64_t& out)
		{
			const string cleaned = CleanNumberText(text);

			// stoull wraps a negative number around instead of rejecting it.
			if (cleaned.starts_with('-'))
				return false;

			try {
				size_t consumed = 0;
				const uint64_t value = stoull(cleaned, &consumed);
				if (consumed == cleaned.size()) {
					out = value;
					return true;
				}
			} catch (...) {}

			return false;
		}

		bool TryParseBool(const string& text, bool& out)
		{
			const string lowered = Lower(text);
			if (lowered == "true" || lowered == "1" || lowered == "yes" || lowered == "on") {
				out = true;
				return true;
			}

			if (lowered == "false" || lowered == "0" || lowered == "no" || lowered == "off") {
				out = false;
				return true;
			}

			return false;
		}

		string JoinChoices(const vector<string>& choices)
		{
			string joined;
			for (size_t i = 0; i < choices.size(); i++) {
				if (i > 0)
					joined += (i + 1 == choices.size()) ? " or " : ", ";
				joined += choices[i];
			}

			return joined;
		}

		// The apply functions only run on values DescribeOverrideValueError accepted, so these fail only if a caller skips that check.
		int64_t ParseInt64(const string& text)
		{
			int64_t value = 0;
			if (!TryParseInt64(text, value))
				RG_ERR_CLOSE("Not an integer override value: \"" << text << "\"");
			return value;
		}

		uint64_t ParseUint64(const string& text)
		{
			uint64_t value = 0;
			if (!TryParseUint64(text, value))
				RG_ERR_CLOSE("Not an unsigned integer override value: \"" << text << "\"");
			return value;
		}

		float ParseFloat(const string& text)
		{
			float value = 0.f;
			if (!TryParseOverrideFloat(text, value))
				RG_ERR_CLOSE("Not a float override value: \"" << text << "\"");
			return value;
		}

		bool ParseBool(const string& text)
		{
			bool value = false;
			if (!TryParseBool(text, value))
				RG_ERR_CLOSE("Not a bool override value: \"" << text << "\"");
			return value;
		}

		HyperparameterOverrideSpec MakeSpec(
			const string& group,
			const string& name,
			OverrideValueKind valueKind,
			function<void(TrainingStage&, const string&)> apply)
		{
			HyperparameterOverrideSpec spec;
			spec.group = group;
			spec.name = name;
			spec.valueKind = valueKind;
			spec.apply = std::move(apply);
			return spec;
		}

		template <typename Setter>
		HyperparameterOverrideSpec IntSpec(const string& group, const string& name, Setter set)
		{
			return MakeSpec(group, name, OverrideValueKind::Int, [set](TrainingStage& stage, const string& value) {
				set(stage, ParseInt64(value));
			});
		}

		/** An integer spec that rejects negative values, both when validating text and when applying. */
		template <typename Setter>
		HyperparameterOverrideSpec CountSpec(const string& group, const string& name, Setter set) {
			constexpr const char* NEGATIVE_ERROR = "must be at least 0";

			HyperparameterOverrideSpec spec = IntSpec(group, name, [set](TrainingStage& stage, int64_t value) {
				if (value < 0)
					throw OverrideTargetError(NEGATIVE_ERROR);
				set(stage, value);
			});

			spec.describeValueError = [](const string& text) -> string {
				int64_t value = 0;
				const string error = !TryParseInt64(text, value) ? "requires an integer" : value < 0 ? NEGATIVE_ERROR : "";
				return error.empty() ? error : error + ", got \"" + text + "\"";
			};

			return spec;
		}

		/** An integer spec that rejects values outside minimum to maximum, both when validating text and when applying. */
		template <typename Setter>
		HyperparameterOverrideSpec Int32Spec(
			const string& group,
			const string& name,
			Setter set,
			int minimum = std::numeric_limits<int>::min(),
			int maximum = std::numeric_limits<int>::max()
		) {
			const auto rangeError = [minimum, maximum](int64_t value) -> string {
				if (value < minimum)
					return "must be at least " + std::to_string(minimum);
				if (value > maximum)
					return "must be at most " + std::to_string(maximum);
				return {};
			};
			auto spec = IntSpec(group, name, [set, rangeError](TrainingStage& stage, int64_t value) {
				if (string error = rangeError(value); !error.empty())
					throw OverrideTargetError(error);
				set(stage, static_cast<int>(value));
			});
			spec.describeValueError = [rangeError](const string& text) -> string {
				int64_t value;
				string error = TryParseInt64(text, value) ? rangeError(value) : "requires an integer";
				return error.empty() ? error : error + ", got \"" + text + "\"";
			};
			return spec;
		}

		template <typename Setter>
		HyperparameterOverrideSpec UintSpec(const string& group, const string& name, Setter set)
		{
			return MakeSpec(group, name, OverrideValueKind::Uint, [set](TrainingStage& stage, const string& value) {
				set(stage, ParseUint64(value));
			});
		}

		template <typename Setter>
		HyperparameterOverrideSpec FloatSpec(const string& group, const string& name, Setter set)
		{
			return MakeSpec(group, name, OverrideValueKind::Float, [set](TrainingStage& stage, const string& value) {
				set(stage, ParseFloat(value));
			});
		}

		HyperparameterOverrideSpec PolicyClipSpec(const string& name, float& (*select)(RocketForge::PolicyUpdateConfig&))
		{
			auto spec = FloatSpec("Training", name, [select](TrainingStage& stage, float value) {
				select(stage.learnerConfig.policyUpdate) = value;
			});
			spec.describeValueError = [select](const string& text) -> string {
				RocketForge::PolicyUpdateConfig config;

				// The stage's own objective isn't known here, so the offsets are checked as CISPO's.
				config.policyObjective.mode = RocketForge::PolicyObjective::CispoPositive;
				if (!TryParseOverrideFloat(text, select(config)))
					return "requires a number";

				const char* error = config.policyObjective.ClipValidationError(config.clipRange);
				return error ? error : "";
			};
			return spec;
		}

		template <typename Setter>
		HyperparameterOverrideSpec BoolSpec(const string& group, const string& name, Setter set)
		{
			return MakeSpec(group, name, OverrideValueKind::Bool, [set](TrainingStage& stage, const string& value) {
				set(stage, ParseBool(value));
			});
		}

		HyperparameterOverrideSpec ExecutionSetting(HyperparameterOverrideSpec spec) {
			spec.executionSetting = true;
			return spec;
		}

		constexpr int MIN_GAMES = 1;
		constexpr int MIN_TIMESTEPS_PER_ITERATION = 1;

		const char* const PROCESS_SETTING_GROUP = "Environment";
		const char* const PERFORMANCE_CORES_ONLY = "Performance Cores Only";
		const char* const COLLECTION_THREADS = "Collection Threads";
		const char* const IDLE_SPIN_MICROSECONDS = "Idle Spin Microseconds";

		/** Far more threads than any machine collects well with, and few enough that a typo can't exhaust it. */
		constexpr int MAX_COLLECTION_THREADS = 1024;

		RocketForge::EntropyControllerConfig& EntropyControllerOf(TrainingStage& stage) {
			std::optional<RocketForge::EntropyControllerConfig>& controller = stage.learnerConfig.PPO().useEntropyController;
			if (!controller)
				throw OverrideTargetError("Entropy controller settings need the entropy controller on (\"Entropy Controller\" is off)");
			return *controller;
		}

		RocketForge::HlGaussConfig& HlGaussOf(TrainingStage& stage) {
			if (!stage.learnerConfig.UsesHlGauss())
				throw OverrideTargetError("HL-Gauss settings require HL-Gauss to be enabled");
			return *stage.learnerConfig.critic.useHlGauss;
		}

		RocketForge::ReachabilityConfig& ReachabilityOf(TrainingStage& stage) {
			if (!stage.learnerConfig.UsesReachability())
				throw OverrideTargetError("Reach settings require reachability to be enabled");
			return *stage.learnerConfig.PPO().useReachability;
		}

		RocketForge::ReachEncoderCoupling& ReachCouplingOf(TrainingStage& stage) {
			std::optional<RocketForge::ReachEncoderCoupling>& coupling = ReachabilityOf(stage).encoderCoupling;
			if (!coupling)
				throw OverrideTargetError("Reach coupling settings require Reach Encoder Coupling to be enabled");
			return *coupling;
		}

		RocketForge::SelfImitationConfig& SelfImitationOf(TrainingStage& stage)
		{
			std::optional<RocketForge::SelfImitationConfig>& selfImitation = stage.learnerConfig.PPO().useSelfImitation;
			if (!selfImitation)
				throw OverrideTargetError("SIL settings need self-imitation on (\"Self Imitation\" is false)");
			return *selfImitation;
		}

		template <typename T>
		HyperparameterOverrideSpec SilNumberSpec(const string& name, T RocketForge::SelfImitationConfig::*field)
		{
			if constexpr (std::is_same_v<T, int>)
				return Int32Spec("Training", name, [field](TrainingStage& s, int v) { SelfImitationOf(s).*field = v; });
			else if constexpr (std::is_integral_v<T>)
				return IntSpec("Training", name, [field](TrainingStage& s, int64_t v) { SelfImitationOf(s).*field = v; });
			else
				return FloatSpec("Training", name, [field](TrainingStage& s, float v) { SelfImitationOf(s).*field = static_cast<T>(v); });
		}

		HyperparameterOverrideSpec EntropyNumberSpec(const string& name, double RocketForge::EntropyControllerConfig::*field) {
			return MakeSpec("Training", name, OverrideValueKind::Float, [field](TrainingStage& stage, const string& value) {
				// Checkpoint compatibility compares exact settings, including defaults entered as text.
				EntropyControllerOf(stage).*field = stod(CleanNumberText(value));
			});
		}

		RocketForge::FisherPenaltyConfig& FisherOf(TrainingStage& stage) {
			std::optional<RocketForge::FisherPenaltyConfig>& fisher = stage.learnerConfig.policyUpdate.useFisherPenalty;
			if (!fisher)
				throw OverrideTargetError("Fisher settings need the Fisher penalty on (\"Fisher Penalty\" is false)");
			return *fisher;
		}

		RocketForge::GoalReplayConfig& GoalReplayOf(TrainingStage& stage) {
			OptionalFeature<RocketForge::GoalReplayConfig>& goalReplay = stage.learnerConfig.rollout.useGoalReplay;
			if (!goalReplay)
				throw OverrideTargetError("Goal replay settings need goal replay on (\"Goal Replay\" is false)");
			return *goalReplay;
		}

		/** Checks the value on its own, with the other goal replay settings at their defaults. */
		template <typename T>
		HyperparameterOverrideSpec GoalReplayNumberSpec(const string& name, T RocketForge::GoalReplayConfig::* field) {
			HyperparameterOverrideSpec spec;
			if constexpr (std::is_same_v<T, int>)
				spec = Int32Spec("Training", name, [field](TrainingStage& stage, int value) { GoalReplayOf(stage).*field = value; });
			else if constexpr (std::is_integral_v<T>)
				spec = IntSpec("Training", name, [field](TrainingStage& stage, int64_t value) { GoalReplayOf(stage).*field = value; });
			else
				spec = FloatSpec("Training", name, [field](TrainingStage& stage, float value) { GoalReplayOf(stage).*field = value; });

			spec.describeValueError = [field](const string& text) -> string {
				RocketForge::GoalReplayConfig config;

				if constexpr (std::is_integral_v<T>) {
					int64_t value = 0;
					if (!TryParseInt64(text, value) || value < std::numeric_limits<T>::min() || value > std::numeric_limits<T>::max())
						return "requires an integer";
					config.*field = static_cast<T>(value);
				} else if (!TryParseOverrideFloat(text, config.*field)) {
					return "requires a number";
				}

				const char* error = config.FieldValidationError();
				return error ? error : "";
			};
			return spec;
		}

		RocketForge::GoalCriticConfig& GoalCriticOf(TrainingStage& stage)
		{
			std::optional<RocketForge::GoalCriticConfig>& goalCritic = stage.learnerConfig.PPO().useGoalCritic;
			if (!goalCritic)
				throw OverrideTargetError("Goal critic settings need the goal critic on (\"Goal Critic\" is false)");
			return *goalCritic;
		}

		/**
		 * Any negative count turns pruning off and keeps every checkpoint; -1 is the usual spelling.
		 * 0 is rejected, since a save always keeps the checkpoint it just wrote.
		 */
		HyperparameterOverrideSpec CheckpointsToKeepSpec() {
			const string zeroError = "must be negative (keep all) or at least 1";

			const auto setCount = [zeroError](TrainingStage& stage, int count) {
				if (count == 0)
					throw OverrideTargetError(zeroError);

				stage.learnerConfig.checkpointsToKeep = count;
			};
			auto spec = Int32Spec("Saving", "Checkpoints To Keep", setCount);

			spec.describeValueError = [rangeError = spec.describeValueError, zeroError](const string& text) -> string {
				int64_t value;
				if (TryParseInt64(text, value) && value == 0)
					return zeroError + ", got \"" + text + "\"";
				return rangeError(text);
			};
			return spec;
		}

		HyperparameterOverrideSpec CriticNetworksSpec()
		{
			// The algorithm is applied first, so a PPG stage is known here whichever order the list gives.
			return Int32Spec(
				"Training",
				"Critic Networks",
				[](TrainingStage& stage, int count) {
					if (count != 1 && stage.learnerConfig.Algorithm() == RocketForge::LearnerAlgorithm::PPG)
						throw OverrideTargetError(
							"\"Training / Critic Networks\" is " + std::to_string(count) + ", but PPG trains one critic network"
						);
					stage.learnerConfig.critic.networkCount = count;
				},
				0
			);
		}

		template <typename T>
		HyperparameterOverrideSpec FisherNumberSpec(const string& name, T RocketForge::FisherPenaltyConfig::*field) {
			const auto assign = [field](TrainingStage& stage, T value) { FisherOf(stage).*field = value; };
			HyperparameterOverrideSpec spec;
			if constexpr (std::is_integral_v<T>)
				spec = IntSpec("Training", name, assign);
			else
				spec = FloatSpec("Training", name, assign);

			spec.describeValueError = [field](const string& text) -> string {
				RocketForge::FisherPenaltyConfig config;
				if constexpr (std::is_integral_v<T>) {
					if (!TryParseInt64(text, config.*field))
						return "requires an integer";
				} else if (!TryParseOverrideFloat(text, config.*field)) {
					return "requires a number";
				}

				const char* error = config.FieldValidationError();
				return error ? error : "";
			};
			return spec;
		}

		template <typename T>
		HyperparameterOverrideSpec WienerNumberSpec(const string& name, T RocketForge::WienerConfig::*field) {
			constexpr bool integer = std::is_integral_v<T>;
			const auto parse = [](const string& text) -> T {
				const string cleaned = CleanNumberText(text);
				size_t consumed = 0;
				T result;
				if constexpr (std::is_integral_v<T>)
					result = stoll(cleaned, &consumed);
				else
					result = stod(cleaned, &consumed);

				if (consumed != cleaned.size())
					throw invalid_argument("Trailing characters in Wiener setting");

				return result;
			};

			auto spec = MakeSpec("Training", name, integer ? OverrideValueKind::Int : OverrideValueKind::Float,
				[field, parse](TrainingStage& stage, const string& value) { stage.learnerConfig.training.optimizer.wiener.*field = parse(value); });
			spec.describeValueError = [field, parse](const string& value) -> string {
				RocketForge::WienerConfig config;
				try {
					config.*field = parse(value);
				} catch (const std::logic_error&) {
					return string(integer ? "requires an integer" : "requires a number") + ", got \"" + value + "\"";
				}

				const char* error = config.ValidationError();
				return error ? "rejects \"" + value + "\" (" + error + ")" : string();
			};
			return spec;
		}

		// The apply lambda captures names by reference, so it must outlive the table; the enum name tables are inline globals.
		template <typename E, typename Setter>
		HyperparameterOverrideSpec ChoiceSpec(const string& group, const string& name, const RocketForge::EnumNames<E>& names, Setter set) {
			HyperparameterOverrideSpec spec = MakeSpec(group, name, OverrideValueKind::Choice, [&names, set](TrainingStage& stage, const string& value) {
				const string wanted = Lower(value);
				for (const auto& [entryValue, entryName] : names.entries) {
					if (Lower(entryName) == wanted) {
						set(stage, entryValue);
						return;
					}
				}

				RG_ERR_CLOSE("Not a valid choice override value: \"" << value << "\"");
			});

			for (const auto& [entryValue, entryName] : names.entries)
				spec.choices.push_back(entryName);

			return spec;
		}

		// "off" clears the controller's config; a mode turns the controller on, keeping any settings it already has.
		HyperparameterOverrideSpec EntropyControllerSpec()
		{
			constexpr const char* OFF = "off";
			HyperparameterOverrideSpec spec =
				MakeSpec("Training", "Entropy Controller", OverrideValueKind::Choice, [](TrainingStage& stage, const string& value) {
					std::optional<RocketForge::EntropyControllerConfig>& controller = stage.learnerConfig.PPO().useEntropyController;
					const string wanted = Lower(value);

					if (wanted == OFF) {
						controller.reset();
						return;
					}

					for (const auto& [mode, modeName] : RocketForge::ENTROPY_CONTROL_MODE_NAMES.entries) {
						if (Lower(modeName) == wanted) {
							if (!controller)
								controller.emplace();
							controller->mode = mode;
							return;
						}
					}

					RG_ERR_CLOSE("Not a valid choice override value: \"" << value << "\"");
				});

			spec.choices.push_back(OFF);
			for (const auto& [mode, modeName] : RocketForge::ENTROPY_CONTROL_MODE_NAMES.entries)
				spec.choices.push_back(modeName);
			return spec;
		}

		// Every optimizer but WienerAdam, which only the policy group can use.
		const RocketForge::EnumNames<RocketForge::ModelOptimType> DEFAULT_OPTIMIZER_NAMES = [] {
			RocketForge::EnumNames<RocketForge::ModelOptimType> names = RocketForge::MODEL_OPTIM_TYPE_NAMES;
			std::erase_if(names.entries, [](const auto& entry) { return entry.first == RocketForge::ModelOptimType::WIENER_ADAM; });
			return names;
		}();

		HyperparameterOverrideSpec AlgorithmSpec()
		{
			// Choosing the stage's own algorithm keeps its settings (see UsePPO and UsePPG).
			return ChoiceSpec("Training", "Algorithm", RocketForge::LEARNER_ALGORITHM_NAMES, [](TrainingStage& s, RocketForge::LearnerAlgorithm algorithm) {
				if (algorithm == RocketForge::LearnerAlgorithm::PPO)
					s.learnerConfig.UsePPO();
				else
					s.learnerConfig.UsePPG();
			});
		}

		// "default" clears the policy group's own choice, leaving it to ResolveGroupOptimizer.
		// Every value also replaces a custom optimizer, which would otherwise train in place of the one asked for.
		HyperparameterOverrideSpec PolicyOptimizerSpec()
		{
			constexpr const char* DEFAULT = "default";
			HyperparameterOverrideSpec spec =
				MakeSpec("Training", "Policy Optimizer", OverrideValueKind::Choice, [](TrainingStage& stage, const string& value) {
					std::optional<RocketForge::ModelOptimType>& optimizer = stage.learnerConfig.training.policy.optimizer;
					const string wanted = Lower(value);
					stage.learnerConfig.training.policy.customOptimizer.reset();

					if (wanted == DEFAULT) {
						optimizer.reset();
						return;
					}

					for (const auto& [type, typeName] : RocketForge::MODEL_OPTIM_TYPE_NAMES.entries) {
						if (Lower(typeName) == wanted) {
							optimizer = type;
							return;
						}
					}

					RG_ERR_CLOSE("Not a valid choice override value: \"" << value << "\"");
				});

			spec.choices.push_back(DEFAULT);
			for (const auto& [type, typeName] : RocketForge::MODEL_OPTIM_TYPE_NAMES.entries)
				spec.choices.push_back(typeName);
			return spec;
		}

		/** Marks the specs only one algorithm has, and the ones that apply ahead of the rest. */
		void SetAlgorithmsAndApplyOrder(vector<HyperparameterOverrideSpec>& specs)
		{
			const auto ppoOnly = [](const HyperparameterOverrideSpec& spec) {
				const string& name = spec.name;
				const bool goalCritic = name.starts_with("Goal ") && !name.starts_with("Goal Replay");
				return spec.group == "Training" && name != "Entropy Scale" &&
					(name == "Epochs" || name.starts_with("Self Imitation") || name.starts_with("SIL ") || name.starts_with("Entropy ") ||
					 goalCritic || name.starts_with("HL-Gauss") || name.starts_with("Reach") || name == "Critic Target Lambda");
			};

			for (HyperparameterOverrideSpec& spec : specs) {
				if (spec.group == "PPG")
					spec.algorithm = RocketForge::LearnerAlgorithm::PPG;
				else if (ppoOnly(spec))
					spec.algorithm = RocketForge::LearnerAlgorithm::PPO;

				if (spec.group == "Environment" &&
					(spec.name == "Game Mode" || spec.name == "Max Team Size" || spec.name == "Team Sizes"))
					spec.applyOrder = OverrideApplyOrder::ModeAndTeamSize;
				else if (spec.group == "Environment" &&
						 (spec.name == "Obs Builder" || spec.name == "Action Parser" || spec.name == "Use Ball Prediction"))
					spec.applyOrder = OverrideApplyOrder::AgentComponent;
				else if (spec.group == "Training" && spec.name == "Algorithm")
					spec.applyOrder = OverrideApplyOrder::Algorithm;
				else if (spec.group == "Training" &&
						 (spec.name == "Self Imitation" || spec.name == "Entropy Controller" || spec.name == "Goal Critic" ||
						  spec.name == "Fisher Penalty" || spec.name == "HL-Gauss" || spec.name == "Reachability" ||
						  spec.name == "Goal Replay"))
					spec.applyOrder = OverrideApplyOrder::AddOnSwitch;
				else if (spec.group == "Training" && spec.name == "Reach Encoder Coupling")
					spec.applyOrder = OverrideApplyOrder::AddOnPartSwitch;
				else if (spec.group == "Training" &&
						 (spec.name == "Timesteps / Iteration" || spec.name == "Learning Rate" || spec.name == "Entropy Scale"))
					spec.applyOrder = OverrideApplyOrder::GeneralSetting;
			}
		}

		using ScheduleGetter = function<RocketForge::ScheduledFloat&(TrainingStage&)>;

		void AddScheduleSpecs(vector<HyperparameterOverrideSpec>& table, const string& scheduleName, const ScheduleGetter& schedule)
		{
			const string group = "Schedules";
			const size_t firstSpec = table.size();

			table.push_back(ChoiceSpec(
				group,
				scheduleName + " Shape",
				RocketForge::SCHEDULE_SHAPE_NAMES,
				[schedule](TrainingStage& stage, RocketForge::ScheduleShape shape) { schedule(stage).shape = shape; }
			));
			table.push_back(FloatSpec(group, scheduleName + " Target",
				[schedule](TrainingStage& stage, float value) { schedule(stage).target = value; }));
			table.push_back(FloatSpec(group, scheduleName + " Amplitude",
				[schedule](TrainingStage& stage, float value) { schedule(stage).amplitude = value; }));
			table.push_back(UintSpec(group, scheduleName + " Period Timesteps",
				[schedule](TrainingStage& stage, uint64_t value) { schedule(stage).period = value; }));
			table.push_back(UintSpec(group, scheduleName + " Start Timestep",
				[schedule](TrainingStage& stage, uint64_t value) { schedule(stage).startTimestep = value; }));

			for (size_t i = firstSpec; i < table.size(); ++i)
				table[i].applyOrder = OverrideApplyOrder::Schedule;
		}

		const char* const ADD_ON_GROUP = "Add-Ons";
		const char* const CUSTOM_OPTIMIZER_GROUP = "Custom Optimizers";

		// The override names persist in presets, and so do these names of the network groups in them.
		struct NetworkGroup {
			const char* name;
			TrainableGroup::Kind kind;
		};

		constexpr NetworkGroup NETWORK_GROUPS[] = {
			{"Policy", TrainableGroup::Kind::POLICY},
			{"Critic", TrainableGroup::Kind::CRITIC},
			{"Shared Head", TrainableGroup::Kind::SHARED_HEAD}
		};

		string AddOnSettingName(const string& addOn, const string& setting) {
			return addOn + "/" + setting;
		}

		string OptimizerSettingName(const NetworkGroup& group, const string& optimizer, const string& setting) {
			return string(group.name) + "/" + optimizer + "/" + setting;
		}

		// Reads override text as the type of the setting's default; null when the text isn't one.
		nlohmann::json ParseTunableSetting(const TunableSetting& setting, const string& text) {
			if (setting.defaultValue.is_boolean()) {
				bool value = false;
				return TryParseBool(text, value) ? nlohmann::json(value) : nlohmann::json();
			}

			if (setting.defaultValue.is_number_integer()) {
				int64_t value = 0;
				return TryParseInt64(text, value) ? nlohmann::json(value) : nlohmann::json();
			}

			if (setting.defaultValue.is_number()) {
				float value = 0.f;
				return TryParseOverrideFloat(text, value) ? nlohmann::json(value) : nlohmann::json();
			}

			const string wanted = Lower(text);
			for (const string& choice : setting.choices)
				if (Lower(choice) == wanted)
					return choice;

			return Trim(text);
		}

		string FormatTunableSetting(const TunableSetting& setting, const nlohmann::json& value) {
			if (value.is_string())
				return value.get<string>();

			// A number setting takes an integer too, so the setting's type decides how its values read.
			// The text is the shortest one of the value as a float, since a float written into JSON has the digits of its double.
			if (!setting.defaultValue.is_number_float())
				return value.dump();

			char text[64];
			const auto written = std::to_chars(text, text + sizeof(text), value.get<float>());

			return string(text, written.ptr);
		}

		OverrideValueKind TunableSettingKind(const TunableSetting& setting) {
			if (setting.defaultValue.is_boolean())
				return OverrideValueKind::Bool;
			if (setting.defaultValue.is_number_integer())
				return OverrideValueKind::Int;
			if (setting.defaultValue.is_number())
				return OverrideValueKind::Float;

			return setting.choices.empty() ? OverrideValueKind::Text : OverrideValueKind::Choice;
		}

		// settingsOf returns the settings object that a stage gives the setting's part,
		// and throws when the stage doesn't train with the part.
		HyperparameterOverrideSpec TunableSettingSpec(
			const string& group,
			const string& name,
			const TunableSetting& setting,
			const function<nlohmann::json&(TrainingStage&)>& settingsOf
		) {
			const auto apply = [setting, settingsOf](TrainingStage& stage, const string& text) {
				nlohmann::json& settings = settingsOf(stage);

				// The settings feed the setup hash, so an override to the value the stage already uses leaves them as written.
				const nlohmann::json value = ParseTunableSetting(setting, text);
				const nlohmann::json current = settings.value(setting.name, setting.defaultValue);
				if (FormatTunableSetting(setting, value) != FormatTunableSetting(setting, current))
					settings[setting.name] = value;
			};

			HyperparameterOverrideSpec spec = MakeSpec(group, name, TunableSettingKind(setting), apply);
			spec.choices = setting.choices;
			spec.describeValueError = [setting](const string& text) -> string {
				const string error = setting.ValueError(ParseTunableSetting(setting, text));
				return error.empty() ? error : error + ", got \"" + text + "\"";
			};

			return spec;
		}

		HyperparameterOverrideSpec AddOnSettingSpec(const string& addOnName, const TunableSetting& setting) {
			const auto settingsOf = [addOnName](TrainingStage& stage) -> nlohmann::json& {
				vector<TrainingAddOnConfig>& addOns = stage.learnerConfig.PPO().addOns;
				const auto sameName = [&](const TrainingAddOnConfig& config) { return config.name == addOnName; };
				const auto addOn = find_if(addOns.begin(), addOns.end(), sameName);

				if (addOn == addOns.end())
					throw OverrideTargetError("this stage doesn't train with the add-on \"" + addOnName + "\"");

				return addOn->settings;
			};

			HyperparameterOverrideSpec spec =
				TunableSettingSpec(ADD_ON_GROUP, AddOnSettingName(addOnName, setting.name), setting, settingsOf);
			spec.algorithm = LearnerAlgorithm::PPO;

			return spec;
		}

		HyperparameterOverrideSpec OptimizerSettingSpec(
			const NetworkGroup& group,
			const string& optimizerName,
			const TunableSetting& setting
		) {
			const auto settingsOf = [group, optimizerName](TrainingStage& stage) -> nlohmann::json& {
				optional<CustomOptimizerConfig>& optimizer = GroupConfig(stage.learnerConfig, group.kind).customOptimizer;

				if (!optimizer || optimizer->name != optimizerName)
					throw OverrideTargetError(
						"this stage doesn't train its " + Lower(group.name) + " with the optimizer \"" + optimizerName + "\""
					);

				return optimizer->settings;
			};

			return TunableSettingSpec(
				CUSTOM_OPTIMIZER_GROUP,
				OptimizerSettingName(group, optimizerName, setting.name),
				setting,
				settingsOf
			);
		}

		// Built at the first lookup, once every part in the program has registered.
		const vector<HyperparameterOverrideSpec>& CustomPartSettingSpecs() {
			static const vector<HyperparameterOverrideSpec> table = [] {
				vector<HyperparameterOverrideSpec> specs;
				for (const string& addOn : TrainingAddOnRegistry::Names())
					for (const TunableSetting& setting : TrainingAddOnRegistry::Settings(addOn))
						specs.push_back(AddOnSettingSpec(addOn, setting));

				for (const string& optimizer : CustomOptimizerRegistry::Names())
					for (const TunableSetting& setting : CustomOptimizerRegistry::Settings(optimizer))
						for (const NetworkGroup& group : NETWORK_GROUPS)
							specs.push_back(OptimizerSettingSpec(group, optimizer, setting));

				return specs;
			}();

			return table;
		}
	}

	bool TryParseOverrideBool(const string& text, bool& out) {
		return TryParseBool(text, out);
	}

	bool TryParseOverrideFloat(const string& text, float& out)
	{
		const string cleaned = CleanNumberText(text);

		try {
			size_t consumed = 0;
			const float value = stof(cleaned, &consumed);

			if (consumed == cleaned.size() && std::isfinite(value)) {
				out = value;
				return true;
			}
		} catch (...) {}

		return false;
	}

	string DescribeOverrideValueError(const HyperparameterOverrideSpec& spec, const string& value)
	{
		if (spec.describeValueError)
			return spec.describeValueError(value);

		const string got = ", got \"" + value + "\"";
		switch (spec.valueKind) {
		case OverrideValueKind::Int: {
			int64_t parsed = 0;
			return TryParseInt64(value, parsed) ? string() : "requires an integer value" + got;
		}
		case OverrideValueKind::Uint: {
			uint64_t parsed = 0;
			return TryParseUint64(value, parsed) ? string() : "requires an unsigned integer value" + got;
		}
		case OverrideValueKind::Float: {
			float parsed = 0.f;
			return TryParseOverrideFloat(value, parsed) ? string() : "requires a float value" + got;
		}
		case OverrideValueKind::Bool: {
			bool parsed = false;
			return TryParseBool(value, parsed) ? string() : "requires a bool value (true/false, 1/0, yes/no or on/off)" + got;
		}
		case OverrideValueKind::Choice: {
			const string wanted = Lower(value);
			for (const string& choice : spec.choices)
				if (Lower(choice) == wanted)
					return {};
			return "must be " + JoinChoices(spec.choices) + got;
		}

		case OverrideValueKind::Text:
			{
				return Trim(value).empty() ? "requires a non-empty value" + got : string();
			}
		}

		return {};
	}

	bool TryParseWeightedTeamSizes(const string& text, vector<WeightedTeamSize>& out, string* error) {
		out.clear();
		const string trimmed = Trim(text);

		if (trimmed.empty()) {
			if (error)
				*error = "requires one or more matchups such as \"1v1\" or \"1v1 x1, 2v2 x1\"";
			return false;
		}

		size_t start = 0;

		while (start <= trimmed.size()) {
			size_t comma = trimmed.find(',', start);
			if (comma == string::npos)
				comma = trimmed.size();

			const string item = Trim(trimmed.substr(start, comma - start));

			if (item.empty()) {
				if (error)
					*error = "contains an empty team-size entry in \"" + text + "\"";
				return false;
			}

			string matchupPart = item;
			float weight = 1.f;

			const string loweredItem = Lower(item);
			const size_t xPos = loweredItem.find('x');

			if (xPos != string::npos) {
				matchupPart = Trim(item.substr(0, xPos));
				const string weightPart = Trim(item.substr(xPos + 1));

				if (weightPart.empty() || !TryParseOverrideFloat(weightPart, weight) || !std::isfinite(weight) || weight <= 0.f) {
					if (error)
						*error = "team-size weight must be a finite positive number in \"" + item + "\"";
					return false;
				}
			}

			const string loweredMatchup = Lower(matchupPart);
			const size_t vPos = loweredMatchup.find('v');

			if (vPos == string::npos || loweredMatchup.find('v', vPos + 1) != string::npos) {
				if (error)
					*error = "expected '<size>v<size>' (optional 'x<weight>') in \"" + item + "\"";
				return false;
			}

			constexpr int MAX_TEAM_SIZE_OVERRIDE = 64;
			int64_t teamA = 0;
			int64_t teamB = 0;

			if (!TryParseInt64(matchupPart.substr(0, vPos), teamA) || !TryParseInt64(matchupPart.substr(vPos + 1), teamB) || teamA <= 0 ||
				teamB <= 0 || teamA > MAX_TEAM_SIZE_OVERRIDE || teamB > MAX_TEAM_SIZE_OVERRIDE) {
				if (error)
					*error = "team sizes must be integers between 1 and " + to_string(MAX_TEAM_SIZE_OVERRIDE) + " in \"" + item + "\"";
				return false;
			}

			out.push_back(WeightedTeamSize{static_cast<int>(teamA), static_cast<int>(teamB), weight});
			if (comma == trimmed.size())
				break;
			start = comma + 1;
		}

		return !out.empty();
	}

	bool IsGamesOverride(const RocketForgeTraining::StageParameterOverride& override) {
		return override.kind == RocketForgeTraining::StageParameterOverrideKind::Hyperparameter && override.group == "Environment" &&
			override.name == "Games";
	}

	const HyperparameterOverrideSpec* FindHyperparameterOverride(const string& group, const string& name)
	{
		for (const HyperparameterOverrideSpec& spec : TrainingStage::HyperparameterOverrides())
			if (spec.group == group && spec.name == name)
				return &spec;

		for (const HyperparameterOverrideSpec& spec : CustomPartSettingSpecs())
			if (spec.group == group && spec.name == name)
				return &spec;

		return nullptr;
	}

	vector<StageCustomSetting> CustomSettingsOf(const LearnerConfig& config) {
		vector<StageCustomSetting> result;
		const auto add = [&](const char* group, const string& name, const TunableSetting& setting, const nlohmann::json& settings) {
			const string value = FormatTunableSetting(setting, settings.value(setting.name, setting.defaultValue));
			result.push_back({FindHyperparameterOverride(group, name), value});
		};

		if (config.Algorithm() == LearnerAlgorithm::PPO)
			for (const TrainingAddOnConfig& addOn : config.PPO().addOns)
				for (const TunableSetting& setting : TrainingAddOnRegistry::Settings(addOn.name))
					add(ADD_ON_GROUP, AddOnSettingName(addOn.name, setting.name), setting, addOn.settings);

		for (const NetworkGroup& group : NETWORK_GROUPS) {
			const optional<CustomOptimizerConfig>& optimizer = GroupConfig(config, group.kind).customOptimizer;
			const bool hasNetwork = group.kind != TrainableGroup::Kind::SHARED_HEAD || config.networks.sharedHead.IsValid();
			if (!optimizer || !hasNetwork)
				continue;

			for (const TunableSetting& setting : CustomOptimizerRegistry::Settings(optimizer->name)) {
				const string name = OptimizerSettingName(group, optimizer->name, setting.name);
				add(CUSTOM_OPTIMIZER_GROUP, name, setting, optimizer->settings);
			}
		}

		return result;
	}

	const vector<HyperparameterOverrideSpec>& ProcessExecutionSettings() {
		static const vector<HyperparameterOverrideSpec> table = {
			ExecutionSetting(BoolSpec(PROCESS_SETTING_GROUP, PERFORMANCE_CORES_ONLY, [](TrainingStage&, bool) {})),
			ExecutionSetting(Int32Spec(
				PROCESS_SETTING_GROUP,
				COLLECTION_THREADS,
				[](TrainingStage&, int) {},
				0,
				MAX_COLLECTION_THREADS
			)),
			ExecutionSetting(Int32Spec(
				PROCESS_SETTING_GROUP,
				IDLE_SPIN_MICROSECONDS,
				[](TrainingStage&, int) {},
				0
			)),
		};
		return table;
	}

	const HyperparameterOverrideSpec* FindStageOrProcessSetting(const string& group, const string& name) {
		for (const HyperparameterOverrideSpec& spec : ProcessExecutionSettings())
			if (spec.group == group && spec.name == name)
				return &spec;

		return FindHyperparameterOverride(group, name);
	}

	ProcessSettings ReadProcessSettings(const vector<RocketForgeTraining::StageParameterOverride>& overrides) {
		ProcessSettings settings;

		for (const RocketForgeTraining::StageParameterOverride& override : overrides) {
			if (override.group != PROCESS_SETTING_GROUP)
				continue;

			if (override.name == PERFORMANCE_CORES_ONLY)
				settings.performanceCoresOnly = ParseBool(override.value);
			else if (override.name == COLLECTION_THREADS)
				settings.collectionThreads = static_cast<int>(ParseInt64(override.value));
			else if (override.name == IDLE_SPIN_MICROSECONDS)
				settings.idleSpinMicroseconds = static_cast<int>(ParseInt64(override.value));
		}

		return settings;
	}

	bool IsExecutionSetting(const string& group, const string& name) {
		const HyperparameterOverrideSpec* spec = FindStageOrProcessSetting(group, name);
		return spec && spec->executionSetting;
	}

	string DescribeExecutionOverrideError(const RocketForgeTraining::StageParameterOverride& override) {
		if (override.kind != RocketForgeTraining::StageParameterOverrideKind::Hyperparameter)
			return "reward weight \"" + override.name + "\" changes training results, so it can't be an execution override";

		const string label = override.group + " / " + override.name;
		const HyperparameterOverrideSpec* spec = FindStageOrProcessSetting(override.group, override.name);
		if (!spec)
			return label + " is not a setting that can be overridden";
		if (!spec->executionSetting)
			return label + " changes training results, so it can't be an execution override";

		const string valueError = DescribeOverrideValueError(*spec, override.value);
		return valueError.empty() ? valueError : label + " " + valueError;
	}

	string DescribeAlgorithmMismatch(const HyperparameterOverrideSpec& spec, RocketForge::LearnerAlgorithm stageAlgorithm)
	{
		if (!spec.algorithm || *spec.algorithm == stageAlgorithm)
			return {};

		return "\"" + spec.group + " / " + spec.name + "\" is a " + RocketForge::LEARNER_ALGORITHM_NAMES.NameOf(*spec.algorithm)
			+ " setting, but this stage trains with " + RocketForge::LEARNER_ALGORITHM_NAMES.NameOf(stageAlgorithm);
	}

	// Defined here, as a member, so the writers can reach the stage's protected fields.
	const vector<HyperparameterOverrideSpec>& TrainingStage::HyperparameterOverrides()
	{
		static const vector<HyperparameterOverrideSpec> table = [] {
			vector<HyperparameterOverrideSpec> specs = {
				ExecutionSetting(Int32Spec(
					"Environment",
					"Games",
					[](TrainingStage& s, int v) { s.learnerConfig.numGames = v; },
					MIN_GAMES
				)),
				ChoiceSpec(
					"Environment",
					"Game Mode",
					RocketForge::GAME_MODE_NAMES,
					[](TrainingStage& s, RocketSim::GameMode mode) {
						if (s.agent)
							s.agent->gameMode = mode;
						s.learnerConfig.gameMode = static_cast<uint8_t>(mode);
					}

				),

				Int32Spec(
					"Environment",
					"Max Team Size",
					[](TrainingStage& s, int v) {
						if (s.agent)
							s.agent->maxTeamSize = v;
					},
					1
				),
				[]() {
					HyperparameterOverrideSpec spec =
						MakeSpec("Environment", "Team Sizes", OverrideValueKind::Text, [](TrainingStage& s, const string& value) {
							vector<WeightedTeamSize> parsed;
							string error;
							if (!TryParseWeightedTeamSizes(value, parsed, &error))
								RG_ERR_CLOSE("Invalid Team Sizes override: " << error);
							s.weightedTeamSizes = std::move(parsed);
						});
					spec.describeValueError = [](const string& value) -> string {
						vector<WeightedTeamSize> parsed;
						string error;
						return TryParseWeightedTeamSizes(value, parsed, &error) ? string() : error;
					};
					return spec;
				}(),
				[]() {
					HyperparameterOverrideSpec spec =
						MakeSpec("Environment", "Obs Builder", OverrideValueKind::Choice, [](TrainingStage& s, const string& value) {
							if (s.agent)
								s.agent->obsBuilderName = Trim(value);
						});
					spec.choices = ObsBuilderRegistry::GetAvailableObsBuilders();
					spec.describeValueError = [](const string& value) -> string {
						const string trimmed = Trim(value);
						if (trimmed.empty() || !ObsBuilderRegistry::Has(trimmed))
							return "must be a registered observation builder, got \"" + value + "\"";
						return {};
					};
					return spec;
				}(),
				[]() {
					HyperparameterOverrideSpec spec =
						MakeSpec("Environment", "Action Parser", OverrideValueKind::Choice, [](TrainingStage& s, const string& value) {
							if (s.agent)
								s.agent->actionParserName = Trim(value);
						});
					spec.choices = ActionParserRegistry::GetAvailableActionParsers();
					spec.describeValueError = [](const string& value) -> string {
						const string trimmed = Trim(value);
						if (trimmed.empty() || !ActionParserRegistry::Has(trimmed))
							return "must be a registered action parser, got \"" + value + "\"";
						return {};
					};
					return spec;
				}(),
				BoolSpec(
					"Environment",
					"Use Ball Prediction",
					[](TrainingStage& s, bool v) {
						if (s.agent)
							s.agent->useBallPrediction = v;
					}

				),

				Int32Spec(TIMING_PARAMETER_GROUP, TICK_SKIP_PARAMETER, [](TrainingStage& s, int v) { s.learnerConfig.tickSkip = v; }),
				Int32Spec(TIMING_PARAMETER_GROUP, ACTION_DELAY_PARAMETER, [](TrainingStage& s, int v) { s.learnerConfig.actionDelay = v; }),

				Int32Spec(
					"Training",
					"Timesteps / Iteration",
					[](TrainingStage& s, int v) {
						s.timestepsPerIteration = v;
						s.learnerConfig.rollout.timestepsPerIteration = s.timestepsPerIteration;
						s.learnerConfig.rollout.batchSize = s.timestepsPerIteration;
					},
					MIN_TIMESTEPS_PER_ITERATION
				),
				IntSpec("Training", "Batch Size", [](TrainingStage& s, int64_t v) { s.learnerConfig.rollout.batchSize = v; }),
				ExecutionSetting(
					IntSpec("Training", "Micro Batch Size", [](TrainingStage& s, int64_t v) { s.learnerConfig.rollout.microBatchSize = v; })
				),
				Int32Spec("Training", "Epochs", [](TrainingStage& s, int v) { s.learnerConfig.PPO().epochs = v; }),
				AlgorithmSpec(),
				IntSpec("Training", "Random Seed", [](TrainingStage& s, int64_t v) { s.learnerConfig.randomSeed = v; }),

				FloatSpec(
					"Training",
					"Learning Rate",
					[](TrainingStage& s, float v) {
						s.learningRate = v;
						s.learnerConfig.training.policy.learningRate = s.learningRate;
						s.learnerConfig.training.critic.learningRate = s.learningRate;
					}

				),
				FloatSpec("Training", "Policy LR", [](TrainingStage& s, float v) { s.learnerConfig.training.policy.learningRate = v; }),
				FloatSpec("Training", "Critic LR", [](TrainingStage& s, float v) { s.learnerConfig.training.critic.learningRate = v; }),
				FloatSpec(
					"Training",
					"Entropy Scale",
					[](TrainingStage& s, float v) {
						PolicyUpdateConfig& update = s.learnerConfig.policyUpdate;
						update.entropyScale = v;

						// A stage's own per-team-size values would hide this one.
						update.entropyScale1v1.reset();
						update.entropyScale2v2.reset();
						update.entropyScale3v3.reset();
					}
				),

				EntropyControllerSpec(),

				IntSpec(
					"Training",
					"Entropy Window Timesteps",
					[](TrainingStage& s, int64_t v) { EntropyControllerOf(s).windowTimesteps = v; }
				),
				Int32Spec("Training", "Entropy Arena Groups", [](TrainingStage& s, int v) { EntropyControllerOf(s).arenaGroups = v; }),
				EntropyNumberSpec("Entropy Target Ratio", &RocketForge::EntropyControllerConfig::targetRatio),
				EntropyNumberSpec("Entropy Gain Per Million Steps", &RocketForge::EntropyControllerConfig::gainPerMillionSteps),
				EntropyNumberSpec("Entropy Minimum Coefficient", &RocketForge::EntropyControllerConfig::minCoefficient),
				EntropyNumberSpec("Entropy Maximum Coefficient", &RocketForge::EntropyControllerConfig::maxCoefficient),
				EntropyNumberSpec("Entropy Upper Gate", &RocketForge::EntropyControllerConfig::maxEntropy),
				EntropyNumberSpec("Entropy Lower Gate", &RocketForge::EntropyControllerConfig::minEntropy),

				FloatSpec("Training", "GAE Gamma", [](TrainingStage& s, float v) { s.learnerConfig.advantages.gamma = v; }),
				FloatSpec("Training", "GAE Lambda", [](TrainingStage& s, float v) { s.learnerConfig.advantages.lambda = v; }),
				PolicyClipSpec("Clip Range", [](RocketForge::PolicyUpdateConfig& config) -> float& { return config.clipRange; }),

				ChoiceSpec(
					"Training",
					"Policy Objective",
					RocketForge::POLICY_OBJECTIVE_NAMES,
					[](TrainingStage& s, RocketForge::PolicyObjective v) { s.learnerConfig.policyUpdate.policyObjective.mode = v; }
				),

				PolicyClipSpec(
					"CISPO Lower Clip",
					[](RocketForge::PolicyUpdateConfig& config) -> float& { return config.policyObjective.lowerClip; }
				),
				PolicyClipSpec(
					"CISPO Upper Clip",
					[](RocketForge::PolicyUpdateConfig& config) -> float& { return config.policyObjective.upperClip; }
				),

				BoolSpec(
					"Training",
					"Self Imitation",
					[](TrainingStage& s, bool v) {
						std::optional<RocketForge::SelfImitationConfig>& selfImitation = s.learnerConfig.PPO().useSelfImitation;
						if (!v)
							selfImitation.reset();
						else if (!selfImitation)
							selfImitation.emplace();
					}

				),
				BoolSpec(
					"Training",
					"Goal Critic",
					[](TrainingStage& s, bool v) {
						std::optional<RocketForge::GoalCriticConfig>& goalCritic = s.learnerConfig.PPO().useGoalCritic;
						if (!v)
							goalCritic.reset();
						else if (!goalCritic)
							goalCritic.emplace();
					}

				),
				FloatSpec("Training", "Goal Critic Beta", [](TrainingStage& s, float v) { GoalCriticOf(s).beta = v; }),
				FloatSpec("Training", "Goal Critic LR", [](TrainingStage& s, float v) { GoalCriticOf(s).learningRate = v; }),

				FloatSpec(
					"Training",
					"Goal Gamma At Eight Ticks",
					[](TrainingStage& s, float v) { GoalCriticOf(s).gammaAtEightTicks = v; }
				),
				CriticNetworksSpec(),

				BoolSpec("Training", "Goal Replay", [](TrainingStage& s, bool v) { s.learnerConfig.rollout.useGoalReplay = v; }),
				GoalReplayNumberSpec("Goal Replay Probability", &RocketForge::GoalReplayConfig::replayProbability),
				GoalReplayNumberSpec("Goal Replay First Lead Seconds", &RocketForge::GoalReplayConfig::firstLeadSeconds),
				GoalReplayNumberSpec("Goal Replay Bucket Seconds", &RocketForge::GoalReplayConfig::bucketSeconds),
				GoalReplayNumberSpec("Goal Replay Buckets", &RocketForge::GoalReplayConfig::bucketCount),
				GoalReplayNumberSpec("Goal Replay States Per Bucket", &RocketForge::GoalReplayConfig::statesPerBucket),
				GoalReplayNumberSpec("Goal Replay Max Uses", &RocketForge::GoalReplayConfig::maxUses),
				GoalReplayNumberSpec("Goal Replay Max Age Timesteps", &RocketForge::GoalReplayConfig::maxAgeTimesteps),

				BoolSpec(
					"Training",
					"Fisher Penalty",
					[](TrainingStage& s, bool v) {
						std::optional<RocketForge::FisherPenaltyConfig>& fisher = s.learnerConfig.policyUpdate.useFisherPenalty;
						if (!v)
							fisher.reset();
						else if (!fisher)
							fisher.emplace();
					}

				),
				BoolSpec(
					"Training",
					"Reach Reward Gate",
					[](TrainingStage& s, bool v) {
						// Turning the gate off is a no-op when reachability is off, which saved override lists can hold.
						std::optional<RocketForge::ReachabilityConfig>& reachability = s.learnerConfig.PPO().useReachability;
						if (v || reachability)
							ReachabilityOf(s).gateEnabled = v;
					}

				),
				BoolSpec(
					"Training",
					"Reachability",
					[](TrainingStage& s, bool v) {
						std::optional<RocketForge::ReachabilityConfig>& reachability = s.learnerConfig.PPO().useReachability;
						if (!v)
							reachability.reset();
						else if (!reachability)
							reachability.emplace();
					}

				),
				BoolSpec("Training", "Reach Car State", [](TrainingStage& s, bool v) { ReachabilityOf(s).carStateHead = v; }),

				BoolSpec(
					"Training",
					"Reach Encoder Coupling",
					[](TrainingStage& s, bool v) {
						// Turning coupling off is a no-op when reachability is off, which saved override lists can hold.
						const bool reachabilityOn = s.learnerConfig.PPO().useReachability.has_value();
						if (!v && !reachabilityOn)
							return;

						std::optional<RocketForge::ReachEncoderCoupling>& coupling = ReachabilityOf(s).encoderCoupling;
						if (!v)
							coupling.reset();
						else if (!coupling)
							coupling.emplace();
					}

				),
				UintSpec(
					"Training",
					"Reach Detached Steps",
					[](TrainingStage& s, uint64_t v) { ReachCouplingOf(s).detachedTimesteps = v; }
				),
				UintSpec("Training", "Reach Ramp Steps", [](TrainingStage& s, uint64_t v) { ReachCouplingOf(s).rampTimesteps = v; }),
				FloatSpec("Training", "Reach Grad Share", [](TrainingStage& s, float v) { ReachCouplingOf(s).gradShare = v; }),

				ChoiceSpec(
					"Training",
					"Reach Activation",
					RocketForge::MODEL_ACTIVATION_NAMES,
					[](TrainingStage& s, RocketForge::ModelActivationType v) { ReachabilityOf(s).activationType = v; }
				),

				ChoiceSpec(
					"Training",
					"Self Imitation Return Activation",
					RocketForge::MODEL_ACTIVATION_NAMES,
					[](TrainingStage& s, RocketForge::ModelActivationType v) { SelfImitationOf(s).returnActivation = v; }
				),

				FloatSpec("Training", "Reach LR", [](TrainingStage& s, float v) { ReachabilityOf(s).learningRate = v; }),
				FloatSpec("Training", "Reach Loss Weight", [](TrainingStage& s, float v) { ReachabilityOf(s).lossWeight = v; }),

				IntSpec(
					"Training",
					"Reach Diagnostic Interval",
					[](TrainingStage& stage, int64_t interval) {
						auto& reachability = ReachabilityOf(stage);
						if (interval < 0 || interval > std::numeric_limits<int>::max())
							throw OverrideTargetError("Reach Diagnostic Interval must be a nonnegative 32-bit integer");
						reachability.diagnosticInterval = static_cast<int>(interval);
					}

				),

				BoolSpec(
					"Training",
					"HL-Gauss",
					[](TrainingStage& s, bool v) {
						std::optional<RocketForge::HlGaussConfig>& hlGauss = s.learnerConfig.critic.useHlGauss;
						if (v && s.learnerConfig.critic.decomposed.enabled)
							throw OverrideTargetError("HL-Gauss requires a scalar PPO critic");
						if (!v)
							hlGauss.reset();
						else if (!hlGauss)
							hlGauss.emplace();
					}

				),
				IntSpec("Training", "HL-Gauss Bins", [](TrainingStage& s, int64_t v) { HlGaussOf(s).bins = v; }),
				FloatSpec("Training", "HL-Gauss Support", [](TrainingStage& s, float v) { HlGaussOf(s).support = v; }),
				FloatSpec("Training", "HL-Gauss Sigma Ratio", [](TrainingStage& s, float v) { HlGaussOf(s).sigmaRatio = v; }),
				IntSpec("Training", "HL-Gauss Warm Passes", [](TrainingStage& s, int64_t v) { HlGaussOf(s).warmPasses = v; }),
				FloatSpec("Training", "HL-Gauss Tolerance", [](TrainingStage& s, float v) { HlGaussOf(s).tolerance = v; }),
				FloatSpec("Training", "HL-Gauss LR", [](TrainingStage& s, float v) { HlGaussOf(s).learningRate = v; }),
				BoolSpec("Training", "HL-Gauss Fresh Start", [](TrainingStage& s, bool v) { HlGaussOf(s).freshStart = v; }),

				FloatSpec(
					"Training",
					"Critic Target Lambda",
					[](TrainingStage& s, float v) { s.learnerConfig.advantages.criticTargetLambda = v; }
				),

				FisherNumberSpec("Fisher Coefficient", &RocketForge::FisherPenaltyConfig::coefficient),
				FisherNumberSpec("Fisher Rows Per Batch", &RocketForge::FisherPenaltyConfig::rowsPerBatch),
				ExecutionSetting(FisherNumberSpec("Fisher Rows Per Chunk", &RocketForge::FisherPenaltyConfig::rowsPerChunk)),
				BoolSpec("Training", "Fisher Gradient Probe", [](TrainingStage& s, bool v) { FisherOf(s).gradientProbe = v; }),
				ChoiceSpec(
					"Training",
					"Fisher Estimator",
					RocketForge::FISHER_ESTIMATOR_NAMES,
					[](TrainingStage& s, RocketForge::FisherEstimator estimator) { FisherOf(s).estimator = estimator; }
				),
				ChoiceSpec(
					"Training",
					"Fisher Control",
					RocketForge::FISHER_CONTROL_MODE_NAMES,
					[](TrainingStage& s, RocketForge::FisherControlMode mode) { FisherOf(s).control = mode; }
				),
				FisherNumberSpec("Fisher Target Channel KL", &RocketForge::FisherPenaltyConfig::targetChannelKL),
				FisherNumberSpec("Fisher Max Grad Share", &RocketForge::FisherPenaltyConfig::maxGradShare),
				FisherNumberSpec("Fisher Min Grad Share", &RocketForge::FisherPenaltyConfig::minGradShare),
				FisherNumberSpec("Fisher Adapt Rate", &RocketForge::FisherPenaltyConfig::adaptRate),
				FisherNumberSpec("Fisher Smoothing Updates", &RocketForge::FisherPenaltyConfig::smoothingUpdates),
				FisherNumberSpec("Fisher Minimum Coefficient", &RocketForge::FisherPenaltyConfig::minCoefficient),
				FisherNumberSpec("Fisher Maximum Coefficient", &RocketForge::FisherPenaltyConfig::maxCoefficient),

				BoolSpec(
					"Training",
					"Normalize Advantages",
					[](TrainingStage& s, bool v) { s.learnerConfig.policyUpdate.normalizeAdvantages = v; }
				),

				FloatSpec(
					"Training",
					"Policy Grad Clip Norm",
					[](TrainingStage& s, float v) { s.learnerConfig.training.policy.gradClipNorm = v; }
				),

				FloatSpec(
					"Training",
					"Critic Grad Clip Norm",
					[](TrainingStage& s, float v) { s.learnerConfig.training.critic.gradClipNorm = v; }
				),

				FloatSpec(
					"Training",
					"Shared Head Grad Clip Norm",
					[](TrainingStage& s, float v) { s.learnerConfig.training.sharedHead.gradClipNorm = v; }
				),

				SilNumberSpec("SIL Coefficient", &RocketForge::SelfImitationConfig::coefficient),
				SilNumberSpec("SIL Return Warmup Updates", &RocketForge::SelfImitationConfig::returnWarmupUpdates),
				SilNumberSpec("SIL Scoring Warmup Updates", &RocketForge::SelfImitationConfig::scoringWarmupUpdates),
				SilNumberSpec("SIL Admission Quantile", &RocketForge::SelfImitationConfig::admissionQuantile),
				SilNumberSpec("SIL Return Expectile", &RocketForge::SelfImitationConfig::returnExpectile),
				SilNumberSpec("SIL Scoring Expectile", &RocketForge::SelfImitationConfig::scoringExpectile),
				SilNumberSpec("SIL Return LR", &RocketForge::SelfImitationConfig::returnLearningRate),
				SilNumberSpec("SIL Max Return Rows", &RocketForge::SelfImitationConfig::maxReturnRows),
				SilNumberSpec("SIL Scoring Grad Clip Norm", &RocketForge::SelfImitationConfig::scoringGradClipNorm),

				ChoiceSpec(
					"Training",
					"Critic Head Loss Weighting",
					RocketForge::CRITIC_HEAD_LOSS_WEIGHTING_NAMES,
					[](TrainingStage& s, RocketForge::CriticHeadLossWeighting v) { s.learnerConfig.critic.decomposed.lossWeighting = v; }
				),

				FloatSpec(
					"Training",
					"Reward Clip Range",
					[](TrainingStage& s, float v) { s.learnerConfig.advantages.rewardClipRange = v; }
				),

				FloatSpec(
					"Training",
					"Policy Temperature",
					[](TrainingStage& s, float v) { s.learnerConfig.networks.inference.temperature = v; }
				),

				FloatSpec(
					"Training",
					"Min Action Probability",
					[](TrainingStage& s, float v) { s.learnerConfig.networks.inference.minActionProbability = v; }
				),

				BoolSpec("Training", "Mask Entropy", [](TrainingStage& s, bool v) { s.learnerConfig.policyUpdate.maskEntropy = v; }),

				FloatSpec(
					"Training",
					"1v1 Entropy Scale",
					[](TrainingStage& s, float v) { s.learnerConfig.policyUpdate.entropyScale1v1 = v; }
				),

				FloatSpec(
					"Training",
					"2v2 Entropy Scale",
					[](TrainingStage& s, float v) { s.learnerConfig.policyUpdate.entropyScale2v2 = v; }
				),

				FloatSpec(
					"Training",
					"3v3 Entropy Scale",
					[](TrainingStage& s, float v) { s.learnerConfig.policyUpdate.entropyScale3v3 = v; }
				),

				BoolSpec(
					"Training",
					"Deterministic",
					[](TrainingStage& s, bool v) { s.learnerConfig.networks.inference.deterministic = v; }
				),

				BoolSpec("Training", "Use TF32 Matmul", [](TrainingStage& s, bool v) { s.learnerConfig.compute.useTF32Matmul = v; }),

				ExecutionSetting(BoolSpec(
					"Training",
					"Training CUDA Graphs",
					[](TrainingStage& s, bool v) { s.learnerConfig.compute.useTrainingGraphs = v; }
				)),
				ExecutionSetting(BoolSpec(
					"Training",
					"Fit Micro Batch To Memory",
					[](TrainingStage& s, bool v) { s.learnerConfig.compute.fitMicroBatchToMemory = v; }
				)),

				ChoiceSpec(
					"Training",
					"Training Precision",
					RocketForge::TRAINING_PRECISION_NAMES,
					[](TrainingStage& s, RocketForge::TrainingPrecision precision) {
						s.learnerConfig.compute.trainingPrecision = precision;
					}
				),

				ChoiceSpec(
					"Training",
					"Optimizer Type",
					DEFAULT_OPTIMIZER_NAMES,
					[](TrainingStage& s, RocketForge::ModelOptimType v) { s.learnerConfig.training.defaultOptimizer = v; }
				),

				FloatSpec(
					"Training",
					"Adam Epsilon",
					[](TrainingStage& s, float v) { s.learnerConfig.training.optimizer.adamEpsilon = v; }
				),

				PolicyOptimizerSpec(),

				WienerNumberSpec("Wiener Floor", &RocketForge::WienerConfig::floor),
				WienerNumberSpec("Wiener Horizon", &RocketForge::WienerConfig::horizon),
				WienerNumberSpec("Wiener Lag", &RocketForge::WienerConfig::lag),
				WienerNumberSpec("Wiener Warmup", &RocketForge::WienerConfig::warmup),
				WienerNumberSpec("Wiener Steps Per Measurement", &RocketForge::WienerConfig::stepsPerMeasurement),

				FloatSpec(
					"Training",
					"Muon Momentum",
					[](TrainingStage& s, float v) { s.learnerConfig.training.optimizer.muon.momentum = v; }
				),

				BoolSpec(
					"Training",
					"Muon Nesterov",
					[](TrainingStage& s, bool v) { s.learnerConfig.training.optimizer.muon.nesterov = v; }
				),

				Int32Spec(
					"Training",
					"Muon Newton-Schulz Steps",
					[](TrainingStage& s, int v) { s.learnerConfig.training.optimizer.muon.newtonSchulzSteps = v; }
				),

				FloatSpec(
					"Training",
					"Muon Weight Decay",
					[](TrainingStage& s, float v) { s.learnerConfig.training.optimizer.muon.weightDecay = v; }
				),

				Int32Spec("PPG", "Policy Epochs", [](TrainingStage& s, int v) { s.learnerConfig.PPG().policyEpochs = v; }),
				Int32Spec("PPG", "Critic Epochs", [](TrainingStage& s, int v) { s.learnerConfig.PPG().criticEpochs = v; }),

				Int32Spec("PPG", "Aux Phase Interval", [](TrainingStage& s, int v) { s.learnerConfig.PPG().auxiliary.phaseInterval = v; }),
				Int32Spec("PPG", "Aux Epochs", [](TrainingStage& s, int v) { s.learnerConfig.PPG().auxiliary.epochs = v; }),
				IntSpec("PPG", "Aux Batch Size", [](TrainingStage& s, int64_t v) { s.learnerConfig.PPG().auxiliary.batchSize = v; }),
				FloatSpec("PPG", "Aux Policy LR", [](TrainingStage& s, float v) { s.learnerConfig.PPG().auxiliary.policyLR = v; }),
				FloatSpec("PPG", "Aux Critic LR", [](TrainingStage& s, float v) { s.learnerConfig.PPG().auxiliary.criticLR = v; }),

				FloatSpec(
					"PPG",
					"Aux Value Loss Scale",
					[](TrainingStage& s, float v) { s.learnerConfig.PPG().auxiliary.valueLossScale = v; }
				),

				FloatSpec(
					"PPG",
					"Aux Policy Clone Loss Scale",
					[](TrainingStage& s, float v) { s.learnerConfig.PPG().auxiliary.policyCloneLossScale = v; }
				),

				FloatSpec(
					"PPG",
					"Aux True Critic Loss Scale",
					[](TrainingStage& s, float v) { s.learnerConfig.PPG().auxiliary.trueCriticLossScale = v; }
				),
				FloatSpec("PPG", "Aux Grad Clip", [](TrainingStage& s, float v) { s.learnerConfig.PPG().auxiliary.gradClip = v; }),

				CountSpec("Saving", "Timesteps / Save", [](TrainingStage& s, int64_t v) { s.learnerConfig.tsPerSave = v; }),
				CountSpec("Saving", "Timesteps / Version", [](TrainingStage& s, int64_t v) { s.learnerConfig.tsPerVersion = v; }),
				CheckpointsToKeepSpec(),
				BoolSpec("Saving", "Save Policy Versions", [](TrainingStage& s, bool v) { s.learnerConfig.savePolicyVersions = v; }),
				Int32Spec("Saving", "Max Recent Versions", [](TrainingStage& s, int v) { s.learnerConfig.maxRecentVersions = v; }),
				BoolSpec(
					"Saving",
					"Train Against Recent Versions",
					[](TrainingStage& s, bool v) { s.learnerConfig.opponents.trainAgainstRecentVersions = v; }
				),
				FloatSpec(
					"Saving",
					"Train Against Recent Percent",
					[](TrainingStage& s, float v) { s.learnerConfig.opponents.trainAgainstRecentPercent = v; }
				),
				ChoiceSpec(
					"Saving",
					"Recent Opponent Sampling",
					RocketForge::RECENT_OPPONENT_SAMPLING_NAMES,
					[](TrainingStage& s, RocketForge::RecentOpponentSampling v) { s.learnerConfig.opponents.recentSampling = v; }
				),
				BoolSpec("Saving", "PFSP Kickoff Only", [](TrainingStage& s, bool v) { s.learnerConfig.opponents.pfspKickoffOnly = v; }),
				Int32Spec(
					"Saving",
					"Recent Opponent Cohort Size",
					[](TrainingStage& s, int v) { s.learnerConfig.opponents.recentOpponentCohortSize = v; }
				),
				UintSpec(
					"Saving",
					"Recent Opponent Rotation Timesteps",
					[](TrainingStage& s, uint64_t v) { s.learnerConfig.opponents.recentOpponentRotationTimesteps = v; }
				),
				BoolSpec(
					"Saving",
					"Train Against Static Opponents",
					[](TrainingStage& s, bool v) { s.learnerConfig.opponents.trainAgainstStaticOpponents = v; }
				),
				FloatSpec(
					"Saving",
					"Train Against Static Percent",
					[](TrainingStage& s, float v) { s.learnerConfig.opponents.trainAgainstStaticPercent = v; }
				),
				Int32Spec(
					"Saving",
					"Static Opponent Cohort Size",
					[](TrainingStage& s, int v) { s.learnerConfig.opponents.staticOpponentCohortSize = v; }
				),
				UintSpec(
					"Saving",
					"Static Opponent Rotation Timesteps",
					[](TrainingStage& s, uint64_t v) { s.learnerConfig.opponents.staticOpponentRotationTimesteps = v; }
				),
				BoolSpec("Saving", "Warm Start Policy", [](TrainingStage& s, bool v) { s.learnerConfig.training.warmStart.enabled = v; }),
				Int32Spec(
					"Saving",
					"Warm Start Iterations",
					[](TrainingStage& s, int v) { s.learnerConfig.training.warmStart.iterations = v; },
					/*minimum=*/0
				),
				FloatSpec(
					"Saving",
					"Warm Start Policy LR Multiplier",
					[](TrainingStage& s, float v) { s.learnerConfig.training.warmStart.policyLRMultiplier = v; }
				),

				BoolSpec(
					"Normalization",
					"Standardize Obs",
					[](TrainingStage& s, bool v) { s.learnerConfig.obsStandardization.enabled = v; }
				),

				BoolSpec(
					"Normalization",
					"Standardize Returns",
					[](TrainingStage& s, bool v) { s.learnerConfig.advantages.standardizeReturns = v; }
				),
				FloatSpec("Normalization", "Min Obs STD", [](TrainingStage& s, float v) { s.learnerConfig.obsStandardization.minStd = v; }),

				FloatSpec(
					"Normalization",
					"Max Obs Mean Range",
					[](TrainingStage& s, float v) { s.learnerConfig.obsStandardization.maxMeanRange = v; }
				),

				Int32Spec(
					"Normalization",
					"Max Obs Samples",
					[](TrainingStage& s, int v) { s.learnerConfig.obsStandardization.maxSamples = v; }
				),

				Int32Spec(
					"Normalization",
					"Max Return Samples",
					[](TrainingStage& s, int v) { s.learnerConfig.advantages.maxReturnSamples = v; }
				),

				FloatSpec(
					"Skill Test",
					"Target Confidence",
					[](TrainingStage& s, float v) { s.learnerConfig.skillTracker.targetConfidence = v; }
				),

				Int32Spec(
					"Skill Test",
					"Reference Games",
					[](TrainingStage& s, int v) { s.learnerConfig.skillTracker.referenceGamesPerOpponent = v; }
				),

				Int32Spec(
					"Skill Test",
					"Reference Calibration Games",
					[](TrainingStage& s, int v) { s.learnerConfig.skillTracker.referenceCalibrationGames = v; }
				),

				FloatSpec(
					"Skill Test",
					"MMR Drift Per 100M",
					[](TrainingStage& s, float v) { s.learnerConfig.skillTracker.ratingDriftSigmaPer100MTimesteps = v; }
				),
				FloatSpec(
					"Skill Test",
					"Anchor Retire Win Prob",
					[](TrainingStage& s, float v) { s.learnerConfig.skillTracker.anchorRetireExpectedWinProb = v; }
				),

				// False samples each action from the policy, which separates close models with fewer games than greedy play.
				BoolSpec("Skill Test", "Deterministic", [](TrainingStage& s, bool v) { s.learnerConfig.skillTracker.deterministic = v; }),
			};

			SetAlgorithmsAndApplyOrder(specs);
			AddScheduleSpecs(specs, "PPO/Entropy Scale", [](TrainingStage& s) -> RocketForge::ScheduledFloat& {
				return s.learnerConfig.policyUpdate.entropyScale;
			});
			AddScheduleSpecs(specs, "PPO/Policy LR", [](TrainingStage& s) -> RocketForge::ScheduledFloat& {
				return s.learnerConfig.training.policy.learningRate;
			});
			AddScheduleSpecs(specs, "PPO/Critic LR", [](TrainingStage& s) -> RocketForge::ScheduledFloat& {
				return s.learnerConfig.training.critic.learningRate;
			});
			return specs;
		}();

		return table;
	}
}
