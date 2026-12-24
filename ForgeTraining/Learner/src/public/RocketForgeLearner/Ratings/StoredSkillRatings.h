#pragma once

#include "SkillTrackerConfig.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>

namespace RocketForge {
	/**
	 * Whether the record's skill ratings are on the current scale.
	 * A record without a scale version is hand-written or converted, and uses it.
	 * Any other version comes from a newer build, so its ratings are skipped, never read as the current scale.
	 */
	inline bool IsCurrentMmrScale(const nlohmann::json& record) {
		const auto version = record.find(MMR_SCALE_KEY);
		return version == record.end() || *version == MMR_SCALE_VERSION;
	}

	/** IsCurrentMmrScale that also logs a warning naming the source and the version when the ratings are skipped. */
	inline bool ReadsStoredMmrScale(const nlohmann::json& record, const std::string& source) {
		if (IsCurrentMmrScale(record))
			return true;

		RG_LOG(
			"Warning: skipping the skill ratings in " << source << ": " << MMR_SCALE_KEY << " " << record.at(MMR_SCALE_KEY).dump()
													  << " is not one this build reads (current is " << MMR_SCALE_VERSION << ")"
		);
		return false;
	}

	/**
	 * For a caller that must stop rather than continue without the ratings, such as a training resume.
	 * Throws on a scale version other than the current one.
	 */
	inline void RequireCurrentMmrScale(const nlohmann::json& record, const std::string& source) {
		if (IsCurrentMmrScale(record))
			return;

		throw std::runtime_error(
			"The skill ratings in " + source + " use " + MMR_SCALE_KEY + " " + record.at(MMR_SCALE_KEY).dump() +
			", which this build can't read (current is " + std::to_string(MMR_SCALE_VERSION) + ")"
		);
	}

	/** The mean of a saved mean/deviation estimate, or empty when it has no finite one. */
	inline std::optional<double> StoredSkillMean(const nlohmann::json& estimate) {
		const auto mean = estimate.is_object() ? estimate.find("mu") : estimate.end();
		if (mean == estimate.end() || !mean->is_number())
			return std::nullopt;

		const double value = mean->get<double>();
		return std::isfinite(value) ? std::optional<double>(value) : std::nullopt;
	}

	/**
	 * A checkpoint's rating in each mode that a skill test has measured; untouched starting values are left out.
	 * source names the stats file in the warning for an unknown scale version.
	 */
	inline std::map<std::string, double> MeasuredCheckpointSkillRatings(const nlohmann::json& stats, const std::string& source) {
		const auto ratings = stats.find("skill_ratings");
		if (ratings == stats.end() || !ratings->is_object())
			return {};

		if (!ReadsStoredMmrScale(stats, source))
			return {};

		const RocketForge::SkillTrackerConfig defaults;
		std::map<std::string, double> measured;

		for (const auto& [mode, estimate] : ratings->items()) {
			if (!estimate.is_object())
				continue;

			// A missing mean or deviation reads as the tracker's starting value.
			const std::optional<double> mean = estimate.contains("mu") ? StoredSkillMean(estimate) : defaults.initialMu;
			if (!mean)
				continue;

			const auto sigma = estimate.find("sigma");
			if (sigma != estimate.end() && !sigma->is_number())
				continue;

			const double deviation = sigma == estimate.end() ? defaults.initialSigma : sigma->get<double>();
			if (std::abs(*mean - defaults.initialMu) < 0.001 && std::abs(deviation - defaults.initialSigma) < 0.001)
				continue;

			measured.emplace(mode, *mean);
		}

		return measured;
	}

	/** The mean over the modes, or empty when there are none. */
	inline std::optional<double> AverageSkillRating(const std::map<std::string, double>& ratings) {
		if (ratings.empty())
			return std::nullopt;

		double sum = 0.0;
		for (const auto& [mode, rating] : ratings)
			sum += rating;

		return sum / static_cast<double>(ratings.size());
	}

	/** The mean of a checkpoint's MeasuredCheckpointSkillRatings, or empty when no mode has been measured. */
	inline std::optional<double> AverageCheckpointSkillRating(const nlohmann::json& stats, const std::string& source) {
		return AverageSkillRating(MeasuredCheckpointSkillRatings(stats, source));
	}
}
