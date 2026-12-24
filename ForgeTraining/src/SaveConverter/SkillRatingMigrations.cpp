#include "SaveMigrationSteps.h"

#include <RocketForgeLearner/Ratings/MmrScale.h>
#include <RocketForgeLearner/Ratings/SkillReferenceRatings.h>
#include <RocketForgeLearner/Ratings/SkillTrackerConfig.h>

#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {
	constexpr const char* RUNNING_STATS_FILE_NAME = "RUNNING_STATS.json";
	constexpr const char* STATS_FILE_NAME = "STATS.json";
	constexpr const char* SEGMENT_FILE_NAME = "segment.json";
	constexpr const char* STATIC_OPPONENTS_FILE_NAME = "static_opponents.json";
	constexpr const char* SKILL_REFERENCES_FILE_NAME = "skill_references.json";

	constexpr const char* ESTIMATES_KEY = "skill_ratings";
	constexpr const char* SEGMENT_BASELINE_KEY = "skill_start_ratings";

	// Records without a scale version, and version 1, hold the original Gaussian units.
	constexpr int GAUSSIAN_SCALE_VERSION = 1;

	/** The factor that brings the record's ratings to the current scale; throws for a scale from a newer build. */
	double ScaleMultiplier(const json& record) {
		const auto version = record.find(RocketForge::MMR_SCALE_KEY);
		if (version == record.end() || *version == GAUSSIAN_SCALE_VERSION)
			return RocketForge::LEGACY_MMR_MULTIPLIER;
		if (*version == RocketForge::MMR_SCALE_VERSION)
			return 1.0;

		throw std::runtime_error(
			std::string("its skill ratings use ") + RocketForge::MMR_SCALE_KEY + " " + version->dump() + ", written by a newer build"
		);
	}

	void Scale(json& value, double multiplier) {
		if (value.is_number())
			value = value.get<double>() * multiplier;
	}

	// Reference entries and segment baselines hold one number per mode.
	void MigrateRatingNumbers(json& record, const char* key) {
		const auto ratings = record.find(key);
		if (ratings == record.end() || !ratings->is_object())
			return;

		const double multiplier = ScaleMultiplier(record);
		for (auto& [mode, rating] : ratings->items())
			Scale(rating, multiplier);
		record[RocketForge::MMR_SCALE_KEY] = RocketForge::MMR_SCALE_VERSION;
	}

	// Registries hold reference entries at any depth.
	void MigrateRegistryRatings(json& value) {
		if (value.is_array()) {
			for (json& item : value)
				MigrateRegistryRatings(item);
			return;
		}

		if (!value.is_object())
			return;

		if (value.contains(RocketForge::SKILL_REFERENCE_RATINGS_KEY))
			MigrateRatingNumbers(value, RocketForge::SKILL_REFERENCE_RATINGS_KEY);

		for (auto& [key, child] : value.items())
			if (key != RocketForge::SKILL_REFERENCE_RATINGS_KEY)
				MigrateRegistryRatings(child);
	}
}

void RocketForge::MigrateSkillEstimates(json& record) {
	const auto ratings = record.find(ESTIMATES_KEY);
	if (ratings == record.end() || !ratings->is_object())
		return;

	const double multiplier = ScaleMultiplier(record);
	const RocketForge::SkillTrackerConfig defaults = {};

	for (auto& [mode, estimate] : ratings->items()) {
		// A bare mean had the tracker's starting deviation, which was already on the current scale.
		if (estimate.is_number()) {
			estimate = {{"mu", estimate.get<double>() * multiplier}, {"sigma", defaults.initialSigma}};
			continue;
		}

		// A missing mean or deviation still reads as the tracker's starting value.
		if (estimate.is_object()) {
			for (const char* field : {"mu", "sigma"})
				if (estimate.contains(field))
					Scale(estimate.at(field), multiplier);
		}
	}

	record[MMR_SCALE_KEY] = MMR_SCALE_VERSION;
}

void RocketForge::MigrateSkillRatings(SaveConversion& conversion) {
	ConvertJsonFiles(conversion, conversion.FilesNamed(RUNNING_STATS_FILE_NAME), MigrateSkillEstimates);
	ConvertJsonFiles(conversion, conversion.FilesNamed(STATS_FILE_NAME), MigrateSkillEstimates);
	ConvertJsonFiles(conversion, conversion.FilesNamed(SEGMENT_FILE_NAME), [](json& segment) {
		MigrateRatingNumbers(segment, SEGMENT_BASELINE_KEY);
	});
	ConvertJsonFiles(conversion, conversion.FilesNamed(STATIC_OPPONENTS_FILE_NAME), MigrateRegistryRatings);
	ConvertJsonFiles(conversion, conversion.FilesNamed(SKILL_REFERENCES_FILE_NAME), MigrateRegistryRatings);
}
