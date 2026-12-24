#include "SettingsMigrations.h"

#include "TrainingSetup/HyperparameterOverrides.h"

#include <RocketForgeLearner/Ratings/MmrScale.h>
#include <RocketForgeLearner/Optimizers/ModelOptimizerSettings.h>

#include <algorithm>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string_view>
#include <utility>

using nlohmann::json;
using RocketForgeTraining::StageParameterOverride;
using RocketForgeTraining::StageParameterOverrideKind;

namespace {
	constexpr const char* HYPERPARAMETER_KIND = "hyperparameter";
	constexpr const char* REWARD_WEIGHT_KIND = "rewardWeight";

	// Classes that development builds had beside the originals until the originals took over their behaviour.
	constexpr std::pair<std::string_view, std::string_view> RENAMED_REWARDS[] = {
		{"TouchBallRewardV2", "TouchBallReward"},
		{"VelocityPlayerToBallRewardV2", "VelocityPlayerToBallReward"},
	};

	bool IsTrainingParameter(const RocketForge::TrainingSetupParameter& parameter) {
		return parameter.group == "Training";
	}

	bool IsTrainingParameter(const StageParameterOverride& parameter) {
		return parameter.group == "Training" && parameter.kind == StageParameterOverrideKind::Hyperparameter;
	}

	bool IsSkillTestParameter(const RocketForge::TrainingSetupParameter& parameter) {
		return parameter.group == "Skill Test";
	}

	bool IsSkillTestParameter(const StageParameterOverride& parameter) {
		return parameter.group == "Skill Test" && parameter.kind == StageParameterOverrideKind::Hyperparameter;
	}

	/**
	 * "Rating Drift Per 100M" held the drift in the original Gaussian units; "MMR Drift Per 100M" holds it on the MMR scale.
	 * A value that isn't a number keeps its old name, so the loader reports it.
	 */
	template <typename Parameter>
	void UpgradeDriftUnits(std::vector<Parameter>& parameters) {
		for (Parameter& parameter : parameters) {
			if (!IsSkillTestParameter(parameter) || parameter.name != "Rating Drift Per 100M")
				continue;

			std::istringstream input(parameter.value);
			double drift = 0;
			if (!(input >> drift))
				continue;

			// Written as the setup snapshot writes a float, so a converted snapshot matches a fresh one.
			std::ostringstream output;
			output << std::setprecision(6) << std::defaultfloat << static_cast<float>(drift * RocketForge::LEGACY_MMR_MULTIPLIER);
			parameter.name = "MMR Drift Per 100M";
			parameter.value = output.str();
		}
	}

	bool LegacyPrecisionFlag(const std::string& name) {
		return name == "Use Half Precision Training" || name == "Auto BF16/FP16 Training" || name == "Use BF16 Training" ||
			name == "Use FP16 Training";
	}

	template <typename Parameter>
	void UpgradePrecisionFlags(std::vector<Parameter>& parameters) {
		int priority = 0;
		Parameter* selected = nullptr;
		std::string precision;

		for (Parameter& parameter : parameters) {
			if (!IsTrainingParameter(parameter))
				continue;

			// Explicit choices outrank enabled legacy flags, which outrank disabled flags.
			if (parameter.name == "Training Precision") {
				selected = &parameter;
				priority = 3;
				precision = parameter.value;
			} else if (LegacyPrecisionFlag(parameter.name)) {
				bool enabled;
				if (!RocketForge::TryParseOverrideBool(parameter.value, enabled))
					continue;

				const bool explicitFormat = enabled && parameter.name != "Auto BF16/FP16 Training";
				const int rank = explicitFormat ? 2 : 1;

				if (rank > priority) {
					selected = &parameter;
					priority = rank;
					precision = explicitFormat ? (parameter.name == "Use FP16 Training" ? "FP16" : "BF16") : "FP32";
				}
			}
		}

		if (!selected)
			return;

		selected->name = "Training Precision";
		selected->value = precision;
		std::erase_if(parameters, [](const Parameter& parameter) {
			bool enabled;
			return IsTrainingParameter(parameter) && LegacyPrecisionFlag(parameter.name) &&
				RocketForge::TryParseOverrideBool(parameter.value, enabled);
		});
	}

	/** Reads one saved override list, or nothing when an entry isn't one this build can migrate; the loader then reports it. */
	std::optional<std::vector<StageParameterOverride>> ReadOverrides(const json& saved) {
		std::vector<StageParameterOverride> overrides;

		for (const json& entry : saved) {
			if (!entry.is_object())
				return std::nullopt;

			const std::string kind = entry.value("kind", std::string(HYPERPARAMETER_KIND));
			if (kind != HYPERPARAMETER_KIND && kind != REWARD_WEIGHT_KIND)
				return std::nullopt;

			StageParameterOverride override = {};
			override.kind =
				kind == HYPERPARAMETER_KIND ? StageParameterOverrideKind::Hyperparameter : StageParameterOverrideKind::RewardWeight;

			for (auto [field, key] : {std::pair{&override.group, "group"}, {&override.name, "name"}, {&override.value, "value"}}) {
				const auto value = entry.find(key);
				if (value != entry.end() && !value->is_string())
					return std::nullopt;
				if (value != entry.end())
					*field = value->get<std::string>();
			}

			overrides.push_back(override);
		}

		return overrides;
	}

	void MigrateOverrideList(json& owner) {
		const auto saved = owner.find("parameterOverrides");
		if (saved == owner.end() || !saved->is_array())
			return;

		std::optional<std::vector<StageParameterOverride>> overrides = ReadOverrides(*saved);
		if (!overrides)
			return;

		const std::vector<StageParameterOverride> original = *overrides;
		RocketForge::MigrateHyperparameterOverrides(*overrides);

		const auto same = [](const StageParameterOverride& a, const StageParameterOverride& b) {
			return a.kind == b.kind && a.group == b.group && a.name == b.name && a.value == b.value;
		};

		if (std::equal(original.begin(), original.end(), overrides->begin(), overrides->end(), same))
			return;

		json rewritten = json::array();

		for (const StageParameterOverride& override : *overrides) {
			const char* kind = override.kind == StageParameterOverrideKind::Hyperparameter ? HYPERPARAMETER_KIND : REWARD_WEIGHT_KIND;
			rewritten.push_back({{"kind", kind}, {"group", override.group}, {"name", override.name}, {"value", override.value}});
		}

		*saved = rewritten;
	}

	template <typename Visit>
	void ForEachObject(json& owner, const char* key, Visit visit) {
		const auto list = owner.find(key);
		if (list == owner.end() || !list->is_array())
			return;

		for (json& item : *list)
			if (item.is_object())
				visit(item);
	}

	// Stages once recorded the segment they created as createdVersionId; an empty createdSegmentId still deferred to it.
	void MigrateCreatedSegmentId(json& stage) {
		const auto old = stage.find("createdVersionId");
		if (old == stage.end())
			return;

		if (stage.value("createdSegmentId", std::string()).empty())
			stage["createdSegmentId"] = *old;
		stage.erase("createdVersionId");
	}

	bool Holds(const json& list, int value) {
		return list.is_array() && std::find(list.begin(), list.end(), value) != list.end();
	}

	/**
	 * Engine 0 was the v2 simulator before simulators had their own versions, and its environment keys named legacy major 0.
	 * Its reuse selection merges into engine 2's; a missing entry selects all environments, so the merged entry stays missing then.
	 */
	void MigrateRetiredEngine(json& settings) {
		json& engines = settings["reuseEngineVersions"];
		json& keys = settings["reuseEnvironmentKeys"];
		if (!engines.is_array())
			engines = json::array();
		if (!keys.is_object())
			keys = json::object();

		if (Holds(engines, 0)) {
			const bool selectedV2 = Holds(engines, 2);
			const auto legacy = keys.find("0");
			const auto v2 = keys.find("2");

			if (legacy == keys.end() || !legacy->is_array() || (selectedV2 && v2 == keys.end())) {
				keys.erase("2");
			} else {
				std::vector<std::string> merged;
				for (const json& key : *legacy)
					if (key.is_string())
						merged.push_back(key == "legacy-major:0," ? std::string("legacy-major:2,") : key.get<std::string>());

				if (selectedV2 && v2->is_array())
					for (const json& key : *v2)
						if (key.is_string())
							merged.push_back(key.get<std::string>());

				std::sort(merged.begin(), merged.end());
				merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
				keys["2"] = merged;
			}

			std::vector<int> versions;
			for (const json& engine : engines)
				if (engine.is_number_integer())
					versions.push_back(engine == 0 ? 2 : engine.get<int>());

			std::sort(versions.begin(), versions.end());
			versions.erase(std::unique(versions.begin(), versions.end()), versions.end());
			engines = versions;
		}

		keys.erase("0");
	}
}

void RocketForge::MigrateTrainingSetupParameters(std::vector<TrainingSetupParameter>& parameters) {
	UpgradePrecisionFlags(parameters);
	UpgradeDriftUnits(parameters);
	std::erase_if(parameters, [](const TrainingSetupParameter& parameter) {
		return IsRetiredHyperparameter(parameter.group, parameter.name);
	});

	// FP32 was left out of snapshots taken before the precision was always recorded.
	const bool hasPrecision = std::any_of(parameters.begin(), parameters.end(), [](const TrainingSetupParameter& parameter) {
		return IsTrainingParameter(parameter) && parameter.name == "Training Precision";
	});

	if (!hasPrecision)
		parameters.push_back({"Training", "Training Precision", "FP32"});
}

bool RocketForge::IsRetiredHyperparameter(const std::string& group, const std::string& name) {
	// "Use BF16 Inference", once "Use Half Precision", is half-precision inference, which is no longer supported.
	// It isn't the "Training Precision" setting.
	// "Wiener Policy Adam" became the "Policy Optimizer" choice WIENER_ADAM; MigrateHyperparameterOverrides rewrites it.
	// "Max Episode Duration" went with fixed-T collection, which cuts every column at T and has no episode cap.
	// "Overbatching" went with packed minibatches, which train every valid row and pad only the last batch.
	return group == "Training" &&
		(name == "Use BF16 Inference" || name == "Use Half Precision" || name == "Wiener Policy Adam" || name == "Max Episode Duration" ||
		 name == "Overbatching");
}

std::string RocketForge::CurrentRewardName(const std::string& name) {
	for (const auto& [retired, current] : RENAMED_REWARDS)
		if (name == retired)
			return std::string(current);

	return name;
}

void RocketForge::MigrateHyperparameterOverrides(std::vector<StageParameterOverride>& overrides) {
	UpgradePrecisionFlags(overrides);
	UpgradeDriftUnits(overrides);

	for (StageParameterOverride& override : overrides)
		if (override.kind == StageParameterOverrideKind::RewardWeight)
			override.name = CurrentRewardName(override.name);

	const auto isTraining = [](const StageParameterOverride& override, const char* name) {
		return override.kind == StageParameterOverrideKind::Hyperparameter && override.group == "Training" && override.name == name;
	};

	// Off meant the stage's optimizer type.
	// Only the list's own "Optimizer Type" is visible here, so a type a stage set in code reads as Adam.
	std::string stageOptimizer = RocketForge::MODEL_OPTIM_TYPE_NAMES.NameOf(RocketForge::ModelOptimType::ADAM);
	for (const StageParameterOverride& override : overrides)
		if (isTraining(override, "Optimizer Type"))
			stageOptimizer = override.value;

	bool fisherTurnedOff = false;

	for (StageParameterOverride& override : overrides) {
		bool flag = false;
		float coefficient = 0.f;

		if (isTraining(override, "Wiener Policy Adam") && TryParseOverrideBool(override.value, flag)) {
			override.name = "Policy Optimizer";
			override.value = flag ? RocketForge::MODEL_OPTIM_TYPE_NAMES.NameOf(RocketForge::ModelOptimType::WIENER_ADAM) : stageOptimizer;
		} else if (isTraining(override, "Twin Critics") && TryParseOverrideBool(override.value, flag)) {
			override.name = "Critic Networks";
			override.value = flag ? "2" : "1";
		} else if (isTraining(override, "Fisher Coefficient") && TryParseOverrideFloat(override.value, coefficient) && coefficient == 0.f) {
			// A zero coefficient was how the penalty was turned off before it had its own switch.
			override.name = "Fisher Penalty";
			override.value = "false";
			fisherTurnedOff = true;
		}
	}

	// The other Fisher settings were harmless beside a zero coefficient, but are an error once the penalty is off.
	std::erase_if(overrides, [&](const StageParameterOverride& override) {
		return override.kind == StageParameterOverrideKind::Hyperparameter &&
			(IsRetiredHyperparameter(override.group, override.name) ||
			 (fisherTurnedOff && override.group == "Training" && override.name.starts_with("Fisher ") && override.name != "Fisher Penalty")
			);
	});
}

void RocketForge::MigrateForgeSettings(json& settings) {
	if (!settings.is_object())
		return;

	ForEachObject(settings, "stages", [](json& stage) {
		MigrateOverrideList(stage);
		MigrateCreatedSegmentId(stage);
	});

	const auto paramTest = settings.find("paramTest");
	if (paramTest == settings.end() || !paramTest->is_object())
		return;

	ForEachObject(*paramTest, "chain", MigrateOverrideList);
	ForEachObject(*paramTest, "arms", MigrateOverrideList);
}

void RocketForge::MigrateModelBenchmarkSettings(json& settings) {
	if (!settings.is_object())
		return;

	// "Include other simulators' results" became a choice of engines to reuse.
	const auto includeOthers = settings.find("includeOtherSimulatorResults");

	if (includeOthers != settings.end()) {
		if (!settings.contains("reuseSelectedEngine") && *includeOthers == true) {
			settings["reuseSelectedEngine"] = false;
			settings["reuseEngineVersions"] = {2, 3};
		}

		settings.erase("includeOtherSimulatorResults");
	}

	MigrateRetiredEngine(settings);

	// The roster's model roles decide the matchups; allMatchups, which overrode them, is retired.
	settings.erase("allMatchups");

	// The old keys held a width on the benchmark's logistic Elo scale, which MMR matches at an even matchup, and a confidence level,
	// so both keep their values.
	for (const auto& [oldKey, newKey] :
		 {std::pair{"maxEloUncertaintyRange", "maxMmrUncertaintyRange"}, std::pair{"eloRangeConfidence", "mmrRangeConfidence"}}) {
		const auto old = settings.find(oldKey);
		if (old == settings.end())
			continue;

		if (!settings.contains(newKey))
			settings[newKey] = *old;
		settings.erase(oldKey);
	}

	// Models saved without skillMmr hold skillRating in the Gaussian units the MMR scale replaced.
	ForEachObject(settings, "selectedModels", [](json& model) {
		const auto rating = model.find("skillRating");
		if (rating == model.end())
			return;

		if (!model.contains("skillMmr") && rating->is_number())
			model["skillMmr"] = rating->get<double>() * LEGACY_MMR_MULTIPLIER;
		model.erase("skillRating");
	});
}
