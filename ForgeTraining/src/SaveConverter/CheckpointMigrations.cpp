#include "SaveMigrationSteps.h"

#include <RocketForgeInference/Networks/ModelNames.h>

#include <algorithm>
#include <charconv>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {
	constexpr const char* RUNNING_STATS_FILE_NAME = "RUNNING_STATS.json";

	bool SavedFile(const fs::path& folder, const std::string& stem) {
		return fs::is_regular_file(folder / (stem + ".lt")) || fs::is_regular_file(folder / (stem + "_OPTIM.lt"));
	}

	// Before the count was recorded, the extra critics were saved as CRITIC2.lt, CRITIC3.lt and so on.
	int CountCriticNetworks(const fs::path& folder) {
		int networks = 1;
		while (SavedFile(folder, "CRITIC" + std::to_string(networks + 1)))
			++networks;
		return networks;
	}

	// The goal critic was told apart by its files before it was recorded.
	bool HasGoalCriticFiles(const fs::path& folder) {
		return SavedFile(folder, "GOAL_CRITIC") || SavedFile(folder, "CRITIC_TRUNK");
	}

	/**
	 * Version 1 stored floats for decimal settings that are doubles.
	 * A value that survives a round trip through float is rewritten as the shortest decimal of that float,
	 * which is the double a stage that set the same decimal produces.
	 */
	void WidenFloatSettings(json& settings) {
		for (auto& [name, value] : settings.items()) {
			if (!value.is_number_float())
				continue;

			const double stored = value.get<double>();
			const float narrow = static_cast<float>(stored);
			if (static_cast<double>(narrow) != stored)
				continue;

			char text[32];
			const auto written = std::to_chars(text, text + sizeof(text), narrow);
			value = std::stod(std::string(text, written.ptr));
		}
	}

	/** Splits a version 1 identity, the identity's JSON array followed by the settings' JSON object. */
	bool SplitLegacyEntropyIdentity(const std::string& saved, std::string& identity, json& settings) {
		for (size_t start = saved.rfind('{'); start != std::string::npos && start > 0; start = saved.rfind('{', start - 1)) {
			const json key = json::parse(saved.substr(0, start), nullptr, false);
			const json tail = json::parse(saved.substr(start), nullptr, false);

			if (key.is_array() && tail.is_object()) {
				identity = saved.substr(0, start);
				settings = tail;
				return true;
			}
		}

		return false;
	}

	void MigrateTwinFlag(json& record) {
		const auto twin = record.find("twin_critics");
		if (twin == record.end())
			return;

		const auto count = record.find("critic_networks");
		if (twin->is_boolean() && (count == record.end() || !count->is_number_integer() || *count < 1))
			record["critic_networks"] = twin->get<bool>() ? 2 : 1;
		record.erase("twin_critics");
	}

	void MigrateEntropyController(json& controller) {
		const int version = controller.value("version", 0);

		if (version == 1) {
			std::string identity;
			json settings;
			if (!controller.contains("identity") || !controller.at("identity").is_string() ||
				!SplitLegacyEntropyIdentity(controller.at("identity").get<std::string>(), identity, settings))
				return;

			const json narrow = settings;
			WidenFloatSettings(settings);

			// Version 1 checked the coefficient against the rounded bounds, so one at a bound stays inside the widened one.
			const auto coefficient = controller.find("coefficient");
			const bool bounded = narrow.contains("min_coefficient") && narrow.contains("max_coefficient") &&
				narrow.at("min_coefficient").is_number() && narrow.at("max_coefficient").is_number();

			if (coefficient != controller.end() && coefficient->is_number() && bounded) {
				const double value = coefficient->get<double>();
				if (value >= narrow.at("min_coefficient").get<double>() && value <= narrow.at("max_coefficient").get<double>())
					*coefficient =
						std::clamp(value, settings.at("min_coefficient").get<double>(), settings.at("max_coefficient").get<double>());
			}

			controller["identity"] = identity;
			controller["settings"] = settings;
			controller["version"] = 2;
		}
	}

	// The observation statistics were saved as mean and var before they were batched.
	void MigrateObservationStatKeys(json& stat) {
		if (!stat.is_object())
			return;

		for (const auto& [legacy, current] : {std::pair{"mean", "means"}, std::pair{"var", "vars"}}) {
			if (stat.contains(legacy) && !stat.contains(current))
				stat[current] = stat.at(legacy);
			stat.erase(legacy);
		}
	}
}

void RocketForge::MigrateRunningStats(json& stats, const fs::path& folder) {
	MigrateTwinFlag(stats);
	if (!stats.contains("critic_networks"))
		stats["critic_networks"] = CountCriticNetworks(folder);
	if (!stats.contains("goal_critic"))
		stats["goal_critic"] = HasGoalCriticFiles(folder);

	if (stats.contains("entropy_controller") && stats.at("entropy_controller").is_object())
		MigrateEntropyController(stats.at("entropy_controller"));

	// The return statistic is still a scalar one, saved as mean and var.
	if (stats.contains("obs_stat"))
		MigrateObservationStatKeys(stats.at("obs_stat"));
}

void RocketForge::MigrateControllerCalibrations(json& stats) {
	const int previousVersion = 2;
	const int currentVersion = 3;

	for (const char* key : {"entropy_controller", "fisher_controller"}) {
		if (!stats.contains(key) || !stats.at(key).is_object())
			continue;

		json& controller = stats.at(key);
		if (controller.value("version", 0) != previousVersion || !controller.contains("identity") || !controller.at("identity").is_string())
			continue;

		// The policy-side model entries always ended the identity, after the stage, segment and settings it now leaves out.
		const json identity = json::parse(controller.at("identity").get<std::string>(), nullptr, false);
		if (!identity.is_array())
			continue;

		const auto isModelEntry = [](const json& field) {
			return field.is_array() && !field.empty() && field.front().is_string() &&
				(field.front() == POLICY_MODEL_NAME || field.front() == SHARED_HEAD_MODEL_NAME);
		};

		auto firstModel = identity.end();
		while (firstModel != identity.begin() && isModelEntry(*std::prev(firstModel)))
			--firstModel;

		controller["identity"] = json(firstModel, identity.end()).dump();

		// Only an adaptive entropy controller restored its coefficient; Fisher's always adapts.
		if (std::string(key) == "entropy_controller") {
			const json settings = controller.value("settings", json::object());
			controller["calibrated"] = settings.is_object() && settings.value("mode", std::string()) == "adaptive";
		}

		controller.erase("settings");
		controller["version"] = currentVersion;
	}
}

void RocketForge::MigrateControllerCheckpoints(SaveConversion& conversion) {
	for (const fs::path& path : conversion.FilesNamed(RUNNING_STATS_FILE_NAME)) {
		json stats = *conversion.ReadJson(path);
		const json original = stats;
		MigrateControllerCalibrations(stats);

		if (stats != original)
			conversion.WriteJson(path, stats);
	}
}

void RocketForge::MigrateCheckpointStats(SaveConversion& conversion) {
	for (const fs::path& path : conversion.FilesNamed(RUNNING_STATS_FILE_NAME)) {
		json stats = *conversion.ReadJson(path);
		const json original = stats;

		try {
			MigrateRunningStats(stats, path.parent_path());
		} catch (const std::exception& error) {
			throw std::runtime_error(conversion.Relative(path) + ": " + error.what());
		}

		if (stats != original)
			conversion.WriteJson(path, stats);
	}
}
