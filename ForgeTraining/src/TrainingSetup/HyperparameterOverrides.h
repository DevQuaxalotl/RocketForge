#pragma once

#include "TrainingStageTypes.h"
#include "TrainingSetup/TrainingParameterOverride.h"

#include <RocketForgeLearner/LearnerConfig.h>

#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace RocketForge
{
	class TrainingStage;

	/** Whether the override sets the number of parallel games. */
	bool IsGamesOverride(const RocketForgeTraining::StageParameterOverride& override);

	enum class OverrideValueKind { Int, Uint, Float, Bool, Choice, Text };

	/**
	 * When an override applies, relative to the others in its list.
	 * Mode and team-size overrides run first so opt-in ConfigureForMode hooks can run before explicit component or learner overrides.
	 * Then agent components (obs builder, action parser, ball prediction), then algorithm, add-on switches, and remaining settings.
	 * A GeneralSetting also sets more specific settings, which apply after it so that their own overrides win in any list order.
	 * A Schedule changes one field of a value that a plain setting replaces whole.
	 */
	enum class OverrideApplyOrder {
		ModeAndTeamSize,
		AgentComponent,
		Algorithm,
		AddOnSwitch,
		AddOnPartSwitch,
		GeneralSetting,
		Setting,
		Schedule
	};

	/** Thrown when an override can't apply to its stage: the stage's algorithm has no such setting, or the add-on it configures is off. */
	class OverrideTargetError : public std::runtime_error {
	public:
		using std::runtime_error::runtime_error;
	};

	/** One hyperparameter a StageParameterOverride can replace. */
	struct HyperparameterOverrideSpec {
		std::string group;
		std::string name;
		OverrideValueKind valueKind = OverrideValueKind::Float;

		/** Choice only; matched case-insensitively. */
		std::vector<std::string> choices;

		/** Writes a value that DescribeOverrideValueError accepted. */
		std::function<void(TrainingStage& stage, const std::string& value)> apply;

		/** Replaces syntax-only validation for settings with additional constraints. */
		std::function<std::string(const std::string& value)> describeValueError;

		/** Set for a setting only one algorithm has. */
		std::optional<LearnerAlgorithm> algorithm;

		OverrideApplyOrder applyOrder = OverrideApplyOrder::Setting;

		/**
		 * Fits training to a machine's speed or memory, and never decides which segment a run continues.
		 * Such a setting can be overridden per machine and per launch, and setup comparison ignores it.
		 */
		bool executionSetting = false;
	};

	/** Empty when a stage training with stageAlgorithm has the setting spec names; otherwise why not. */
	std::string DescribeAlgorithmMismatch(const HyperparameterOverrideSpec& spec, LearnerAlgorithm stageAlgorithm);

	/** Empty when value is acceptable for spec; otherwise why it is not, naming the accepted form. */
	std::string DescribeOverrideValueError(const HyperparameterOverrideSpec& spec, const std::string& value);

	/**
	 * Covers TrainingStage::HyperparameterOverrides and the listed settings of every registered add-on and optimizer.
	 * Returns nullptr for any other pair.
	 */
	const HyperparameterOverrideSpec* FindHyperparameterOverride(const std::string& group, const std::string& name);

	/** An overridable setting of an add-on or a custom optimizer that a stage trains with, and the value the stage gives it. */
	struct StageCustomSetting {
		const HyperparameterOverrideSpec* spec;
		std::string value;
	};

	/** The settings that the config's add-ons, in the stage's order, and then its networks' custom optimizers list in Settings(). */
	std::vector<StageCustomSetting> CustomSettingsOf(const LearnerConfig& config);

	/**
	 * Execution settings of the whole process rather than of a stage, so stage overrides don't offer them and their apply does nothing.
	 * The machine settings file and train --exec accept them beside the stages' execution settings.
	 */
	const std::vector<HyperparameterOverrideSpec>& ProcessExecutionSettings();

	/** FindHyperparameterOverride that also finds the process's execution settings. */
	const HyperparameterOverrideSpec* FindStageOrProcessSetting(const std::string& group, const std::string& name);

	/** The values of ProcessExecutionSettings. The defaults are what a process uses when nothing sets them. */
	struct ProcessSettings {
		/** Keeps training on a Windows hybrid CPU's performance cores, with power throttling off. */
		bool performanceCoresOnly = false;

		/** 0 sizes the collection pool from the CPU limits. */
		int collectionThreads = 0;

		/** See RLGC::ThreadPoolConfig::idleSpinMicros. */
		int idleSpinMicroseconds = 0;
	};

	/** The last value of each process setting wins; other overrides are ignored. */
	ProcessSettings ReadProcessSettings(const std::vector<RocketForgeTraining::StageParameterOverride>& overrides);

	/** Covers a stage's and the process's settings; false for a pair that is neither. */
	bool IsExecutionSetting(const std::string& group, const std::string& name);

	/** Empty when override is an execution setting with an acceptable value; otherwise why it can't be an execution override. */
	std::string DescribeExecutionOverrideError(const RocketForgeTraining::StageParameterOverride& override);

	/** Parses a bool override value: true/false, 1/0, yes/no or on/off, in any case. */
	bool TryParseOverrideBool(const std::string& text, bool& out);

	/** Parses a float override value, ignoring the digit separators comma, apostrophe and underscore. Returns false unless all of the text is a number. */
	bool TryParseOverrideFloat(const std::string& text, float& out);

	/** Parses weighted team-size entries such as "1v1", "1v1 x1, 2v2 x1", or "1v3 x0.5, 2v2". */
	bool TryParseWeightedTeamSizes(const std::string& text, std::vector<WeightedTeamSize>& out, std::string* error = nullptr);
}
