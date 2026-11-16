#include "HyperparameterOverrides.h"

#include "TrainingStage.h"

#include <GigaLearnCPP/PPO/DecomposedCriticConfig.h>
#include <GigaLearnCPP/ScheduledValue.h>
#include <RLGymCPP/Framework.h>

#include <cctype>
#include <cstdint>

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

		string CleanNumberText(const string& text)
		{
			string result;
			result.reserve(text.size());

			for (char ch : Trim(text)) {
				if (ch == ',' || ch == '\'' || ch == '_')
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

		template <typename Setter>
		HyperparameterOverrideSpec BoolSpec(const string& group, const string& name, Setter set)
		{
			return MakeSpec(group, name, OverrideValueKind::Bool, [set](TrainingStage& stage, const string& value) {
				set(stage, ParseBool(value));
			});
		}

		// The apply lambda captures names by reference, so it must outlive the table; the enum name tables are inline globals.
		template <typename E, typename Setter>
		HyperparameterOverrideSpec ChoiceSpec(const string& group, const string& name, const GGL::EnumNames<E>& names, Setter set)
		{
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

		using ScheduleGetter = function<GGL::ScheduledFloat&(TrainingStage&)>;

		void AddScheduleSpecs(vector<HyperparameterOverrideSpec>& table, const string& scheduleName, const ScheduleGetter& schedule)
		{
			const string group = "Schedules";
			table.push_back(ChoiceSpec(group, scheduleName + " Shape", GGL::SCHEDULE_SHAPE_NAMES,
				[schedule](TrainingStage& stage, GGL::ScheduleShape shape) { schedule(stage).shape = shape; }));
			table.push_back(FloatSpec(group, scheduleName + " Target",
				[schedule](TrainingStage& stage, float value) { schedule(stage).target = value; }));
			table.push_back(FloatSpec(group, scheduleName + " Amplitude",
				[schedule](TrainingStage& stage, float value) { schedule(stage).amplitude = value; }));
			table.push_back(UintSpec(group, scheduleName + " Period Timesteps",
				[schedule](TrainingStage& stage, uint64_t value) { schedule(stage).period = value; }));
			table.push_back(UintSpec(group, scheduleName + " Start Timestep",
				[schedule](TrainingStage& stage, uint64_t value) { schedule(stage).startTimestep = value; }));
		}
	}

	bool TryParseOverrideFloat(const string& text, float& out)
	{
		const string cleaned = CleanNumberText(text);
		try {
			size_t consumed = 0;
			const float value = stof(cleaned, &consumed);
			if (consumed == cleaned.size()) {
				out = value;
				return true;
			}
		} catch (...) {}

		return false;
	}

	string DescribeOverrideValueError(const HyperparameterOverrideSpec& spec, const string& value)
	{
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
		}

		return {};
	}

	const HyperparameterOverrideSpec* FindHyperparameterOverride(const string& group, const string& name)
	{
		for (const HyperparameterOverrideSpec& spec : TrainingStage::HyperparameterOverrides())
			if (spec.group == group && spec.name == name)
				return &spec;

		return nullptr;
	}

	// Defined here, as a member, so the writers can reach the stage's protected fields.
	const vector<HyperparameterOverrideSpec>& TrainingStage::HyperparameterOverrides()
	{
		static const vector<HyperparameterOverrideSpec> table = [] {
			vector<HyperparameterOverrideSpec> specs = {
				IntSpec("Environment", "Games", [](TrainingStage& s, int64_t v) { s.learnerConfig.numGames = static_cast<int>(v); }),
				IntSpec("Environment", "Tick Skip", [](TrainingStage& s, int64_t v) { s.learnerConfig.tickSkip = static_cast<int>(v); }),
				IntSpec("Environment", "Action Delay", [](TrainingStage& s, int64_t v) { s.learnerConfig.actionDelay = static_cast<int>(v); }),

				IntSpec("Training", "Timesteps / Iteration", [](TrainingStage& s, int64_t v) {
					s.timestepsPerIteration = static_cast<int>(v);
					s.learnerConfig.ppo.tsPerItr = s.timestepsPerIteration;
					s.learnerConfig.ppo.batchSize = s.timestepsPerIteration;
				}),
				IntSpec("Training", "Batch Size", [](TrainingStage& s, int64_t v) { s.learnerConfig.ppo.batchSize = v; }),
				IntSpec("Training", "Micro Batch Size", [](TrainingStage& s, int64_t v) { s.learnerConfig.ppo.microBatchSize = v; }),
				IntSpec("Training", "Epochs", [](TrainingStage& s, int64_t v) { s.learnerConfig.ppo.epochs = static_cast<int>(v); }),
				IntSpec("Training", "Random Seed", [](TrainingStage& s, int64_t v) { s.learnerConfig.randomSeed = v; }),
				FloatSpec("Training", "Learning Rate", [](TrainingStage& s, float v) {
					s.learningRate = v;
					s.learnerConfig.ppo.policyLR = s.learningRate;
					s.learnerConfig.ppo.criticLR = s.learningRate;
				}),
				FloatSpec("Training", "Policy LR", [](TrainingStage& s, float v) { s.learnerConfig.ppo.policyLR = v; }),
				FloatSpec("Training", "Critic LR", [](TrainingStage& s, float v) { s.learnerConfig.ppo.criticLR = v; }),
				FloatSpec("Training", "Entropy Scale", [](TrainingStage& s, float v) { s.learnerConfig.ppo.entropyScale = v; }),
				FloatSpec("Training", "GAE Gamma", [](TrainingStage& s, float v) { s.learnerConfig.ppo.gaeGamma = v; }),
				FloatSpec("Training", "GAE Lambda", [](TrainingStage& s, float v) { s.learnerConfig.ppo.gaeLambda = v; }),
				FloatSpec("Training", "Clip Range", [](TrainingStage& s, float v) { s.learnerConfig.ppo.clipRange = v; }),
				BoolSpec("Training", "Normalize Advantages", [](TrainingStage& s, bool v) { s.learnerConfig.ppo.normalizeAdvantages = v; }),
				FloatSpec("Training", "Policy Grad Clip Norm", [](TrainingStage& s, float v) { s.learnerConfig.ppo.policyGradClipNorm = v; }),
				ChoiceSpec("Training", "Critic Head Loss Weighting", GGL::CRITIC_HEAD_LOSS_WEIGHTING_NAMES,
					[](TrainingStage& s, GGL::CriticHeadLossWeighting v) { s.learnerConfig.ppo.decomposedCritic.lossWeighting = v; }),
				FloatSpec("Training", "Reward Clip Range", [](TrainingStage& s, float v) { s.learnerConfig.ppo.rewardClipRange = v; }),
				FloatSpec("Training", "Policy Temperature", [](TrainingStage& s, float v) { s.learnerConfig.ppo.policyTemperature = v; }),
				FloatSpec("Training", "Min Action Probability", [](TrainingStage& s, float v) { s.learnerConfig.ppo.minActionProbability = v; }),
				BoolSpec("Training", "Mask Entropy", [](TrainingStage& s, bool v) { s.learnerConfig.ppo.maskEntropy = v; }),
				BoolSpec("Training", "Deterministic", [](TrainingStage& s, bool v) { s.learnerConfig.ppo.deterministic = v; }),
				BoolSpec("Training", "Use Half Precision", [](TrainingStage& s, bool v) { s.learnerConfig.ppo.useHalfPrecision = v; }),
				BoolSpec("Training", "Use TF32 Matmul", [](TrainingStage& s, bool v) { s.learnerConfig.ppo.useTF32Matmul = v; }),
				BoolSpec("Training", "Use Half Precision Training", [](TrainingStage& s, bool v) { s.learnerConfig.ppo.useHalfPrecisionTraining = v; }),
				ChoiceSpec("Training", "Optimizer Type", GGL::MODEL_OPTIM_TYPE_NAMES, [](TrainingStage& s, GGL::ModelOptimType v) {
					s.agent->otimType = v;
					s.learnerConfig.ppo.policy.optimType = v;
					s.learnerConfig.ppo.critic.optimType = v;
					s.learnerConfig.ppo.sharedHead.optimType = v;
				}),
				FloatSpec("Training", "Adam Epsilon", [](TrainingStage& s, float v) { s.learnerConfig.ppo.optimizer.adamEpsilon = v; }),
				FloatSpec("Training", "Muon Momentum", [](TrainingStage& s, float v) { s.learnerConfig.ppo.optimizer.muon.momentum = v; }),
				BoolSpec("Training", "Muon Nesterov", [](TrainingStage& s, bool v) { s.learnerConfig.ppo.optimizer.muon.nesterov = v; }),
				IntSpec("Training", "Muon Newton-Schulz Steps", [](TrainingStage& s, int64_t v) {
					s.learnerConfig.ppo.optimizer.muon.newtonSchulzSteps = static_cast<int>(v);
				}),
				FloatSpec("Training", "Muon Weight Decay", [](TrainingStage& s, float v) { s.learnerConfig.ppo.optimizer.muon.weightDecay = v; }),
				BoolSpec("Training", "Overbatching", [](TrainingStage& s, bool v) { s.learnerConfig.ppo.overbatching = v; }),
				FloatSpec("Training", "Max Episode Duration", [](TrainingStage& s, float v) { s.learnerConfig.ppo.maxEpisodeDuration = v; }),

				IntSpec("PPG", "Policy Epochs", [](TrainingStage& s, int64_t v) { s.learnerConfig.ppg.policyEpochs = static_cast<int>(v); }),
				IntSpec("PPG", "Critic Epochs", [](TrainingStage& s, int64_t v) { s.learnerConfig.ppg.criticEpochs = static_cast<int>(v); }),
				IntSpec("PPG", "Aux Phase Interval", [](TrainingStage& s, int64_t v) { s.learnerConfig.ppg.auxPhaseInterval = static_cast<int>(v); }),
				IntSpec("PPG", "Aux Epochs", [](TrainingStage& s, int64_t v) { s.learnerConfig.ppg.auxEpochs = static_cast<int>(v); }),
				IntSpec("PPG", "Aux Batch Size", [](TrainingStage& s, int64_t v) { s.learnerConfig.ppg.auxBatchSize = v; }),
				FloatSpec("PPG", "Aux Policy LR", [](TrainingStage& s, float v) { s.learnerConfig.ppg.auxPolicyLR = v; }),
				FloatSpec("PPG", "Aux Critic LR", [](TrainingStage& s, float v) { s.learnerConfig.ppg.auxCriticLR = v; }),
				FloatSpec("PPG", "Aux Value Loss Scale", [](TrainingStage& s, float v) { s.learnerConfig.ppg.auxValueLossScale = v; }),
				FloatSpec("PPG", "Aux Policy Clone Loss Scale", [](TrainingStage& s, float v) { s.learnerConfig.ppg.auxPolicyCloneLossScale = v; }),
				FloatSpec("PPG", "Aux True Critic Loss Scale", [](TrainingStage& s, float v) { s.learnerConfig.ppg.auxTrueCriticLossScale = v; }),
				FloatSpec("PPG", "Aux Grad Clip", [](TrainingStage& s, float v) { s.learnerConfig.ppg.auxGradClip = v; }),

				IntSpec("Saving", "Timesteps / Save", [](TrainingStage& s, int64_t v) { s.learnerConfig.tsPerSave = v; }),
				IntSpec("Saving", "Timesteps / Version", [](TrainingStage& s, int64_t v) { s.learnerConfig.tsPerVersion = v; }),
				IntSpec("Saving", "Checkpoints To Keep", [](TrainingStage& s, int64_t v) { s.learnerConfig.checkpointsToKeep = static_cast<int>(v); }),
				BoolSpec("Saving", "Save Policy Versions", [](TrainingStage& s, bool v) { s.learnerConfig.savePolicyVersions = v; }),
				IntSpec("Saving", "Max Recent Versions", [](TrainingStage& s, int64_t v) { s.learnerConfig.maxRecentVersions = static_cast<int>(v); }),
				BoolSpec("Saving", "Train Against Recent Versions", [](TrainingStage& s, bool v) { s.learnerConfig.trainAgainstRecentVersions = v; }),
				FloatSpec("Saving", "Train Against Recent Percent", [](TrainingStage& s, float v) { s.learnerConfig.trainAgainstRecentPercent = v; }),
				IntSpec("Saving", "Recent Opponent Cohort Size", [](TrainingStage& s, int64_t v) {
					s.learnerConfig.recentOpponentCohortSize = static_cast<int>(v);
				}),
				UintSpec("Saving", "Recent Opponent Rotation Timesteps", [](TrainingStage& s, uint64_t v) {
					s.learnerConfig.recentOpponentRotationTimesteps = v;
				}),
				BoolSpec("Saving", "Train Against Static Opponents", [](TrainingStage& s, bool v) { s.learnerConfig.trainAgainstStaticOpponents = v; }),
				FloatSpec("Saving", "Train Against Static Percent", [](TrainingStage& s, float v) { s.learnerConfig.trainAgainstStaticPercent = v; }),
				IntSpec("Saving", "Static Opponent Cohort Size", [](TrainingStage& s, int64_t v) {
					s.learnerConfig.staticOpponentCohortSize = static_cast<int>(v);
				}),
				UintSpec("Saving", "Static Opponent Rotation Timesteps", [](TrainingStage& s, uint64_t v) {
					s.learnerConfig.staticOpponentRotationTimesteps = v;
				}),
				BoolSpec("Saving", "Warm Start Policy", [](TrainingStage& s, bool v) { s.learnerConfig.warmStartPolicy = v; }),
				IntSpec("Saving", "Warm Start Iterations", [](TrainingStage& s, int64_t v) { s.learnerConfig.warmStartIterations = static_cast<int>(v); }),
				FloatSpec("Saving", "Warm Start Policy LR Multiplier", [](TrainingStage& s, float v) { s.learnerConfig.warmStartPolicyLRMult = v; }),

				BoolSpec("Normalization", "Standardize Obs", [](TrainingStage& s, bool v) { s.learnerConfig.standardizeObs = v; }),
				BoolSpec("Normalization", "Standardize Returns", [](TrainingStage& s, bool v) { s.learnerConfig.standardizeReturns = v; }),
				FloatSpec("Normalization", "Min Obs STD", [](TrainingStage& s, float v) { s.learnerConfig.minObsSTD = v; }),
				FloatSpec("Normalization", "Max Obs Mean Range", [](TrainingStage& s, float v) { s.learnerConfig.maxObsMeanRange = v; }),
				IntSpec("Normalization", "Max Obs Samples", [](TrainingStage& s, int64_t v) { s.learnerConfig.maxObsSamples = static_cast<int>(v); }),
				IntSpec("Normalization", "Max Return Samples", [](TrainingStage& s, int64_t v) { s.learnerConfig.maxReturnSamples = static_cast<int>(v); }),

				FloatSpec("Skill Test", "Target Confidence", [](TrainingStage& s, float v) { s.learnerConfig.skillTracker.targetConfidence = v; }),
				IntSpec("Skill Test", "Reference Games", [](TrainingStage& s, int64_t v) {
					s.learnerConfig.skillTracker.referenceGamesPerOpponent = static_cast<int>(v);
				}),
				IntSpec("Skill Test", "Reference Calibration Games", [](TrainingStage& s, int64_t v) {
					s.learnerConfig.skillTracker.referenceCalibrationGames = static_cast<int>(v);
				}),
				FloatSpec("Skill Test", "Rating Drift Per 100M", [](TrainingStage& s, float v) {
					s.learnerConfig.skillTracker.ratingDriftSigmaPer100MTimesteps = v;
				}),
				FloatSpec("Skill Test", "Anchor Retire Win Prob", [](TrainingStage& s, float v) {
					s.learnerConfig.skillTracker.anchorRetireExpectedWinProb = v;
				}),
			};

			AddScheduleSpecs(specs, "PPO/Entropy Scale", [](TrainingStage& s) -> GGL::ScheduledFloat& { return s.learnerConfig.ppo.entropyScale; });
			AddScheduleSpecs(specs, "PPO/Policy LR", [](TrainingStage& s) -> GGL::ScheduledFloat& { return s.learnerConfig.ppo.policyLR; });
			AddScheduleSpecs(specs, "PPO/Critic LR", [](TrainingStage& s) -> GGL::ScheduledFloat& { return s.learnerConfig.ppo.criticLR; });
			return specs;
		}();

		return table;
	}
}
