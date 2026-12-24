#pragma once

#include <RocketForgeLearner/Ratings/SkillLikelihood.h>
#include <RocketForgeLearner/Ratings/StoredSkillRatings.h>

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace RocketForge {

	/**
	 * Aggregated skill estimates for a policy version or benchmark.
	 * The map key is the playlist label (for example "1v1" or "2v2").
	 */
	struct SkillRating {
		std::map<std::string, RocketForge::SkillEstimate> data;

		static const std::vector<std::string>& ModeNames() {
			static const std::vector<std::string> modes = {"1v1", "2v2", "3v3"};
			return modes;
		}

		RocketForge::SkillEstimate& GetEstimate(const std::string& name, const SkillTrackerConfig& config) {
			if (data.contains(name)) {
				return data[name];
			} else {
				data[name] = RocketForge::SkillEstimate{config.initialMu, config.initialSigma};
				return data[name];
			}
		}

		void EnsureDefaultModes(const SkillTrackerConfig& config) {
			for (const std::string& mode : ModeNames())
				GetEstimate(mode, config);
		}

		/** Seeds a fresh skill test from prior means while resetting uncertainty. */
		void SeedForSkillTest(const SkillRating& previousRatings, const SkillTrackerConfig& config) {
			data = {};

			for (const std::string& mode : ModeNames()) {
				auto itr = previousRatings.data.find(mode);

				if (itr == previousRatings.data.end()) {
					data[mode] = RocketForge::SkillEstimate{config.initialMu, config.initialSigma};
				} else {
					data[mode] = RocketForge::SkillEstimate{itr->second.mu, config.initialSigma};
				}
			}
		}

		/**
		 * Seeds a skill test that follows an earlier one, carrying mu
		 * and growing sigma by the drift accumulated over elapsedTimesteps (in quadrature, capped at the unknown-prior sigma).
		 */
		void SeedForSkillTestWithDrift(const SkillRating& previousRatings, uint64_t elapsedTimesteps, const SkillTrackerConfig& config) {
			const double driftSigma = (double)config.ratingDriftSigmaPer100MTimesteps;
			const double driftVariance = driftSigma * driftSigma * ((double)elapsedTimesteps / 1e8);

			data = {};

			for (const std::string& mode : ModeNames()) {
				auto itr = previousRatings.data.find(mode);

				if (itr == previousRatings.data.end()) {
					data[mode] = RocketForge::SkillEstimate{config.initialMu, config.initialSigma};
				} else {
					const double previousSigma = itr->second.sigma;
					const float sigma = (float)std::sqrt(previousSigma * previousSigma + driftVariance);
					data[mode] = RocketForge::SkillEstimate{itr->second.mu, RS_MIN(config.initialSigma, sigma)};
				}
			}
		}

		/**
		 * NOTE: Intentionally not on JsonArchive.
		 * Reading needs a SkillTrackerConfig to fill in the per-mode defaults (mu, sigma) for keys that are present but incomplete,
		 * and Serialize(JsonArchive&) can't pass that config through the generic std::map<std::string, T> path.
		 */
		void WriteToJSON(nlohmann::json& record) const {
			record[RocketForge::MMR_SCALE_KEY] = RocketForge::MMR_SCALE_VERSION;
			nlohmann::json ratings = nlohmann::json::object();
			for (const auto& [mode, estimate] : data)
				ratings[mode] = {{"mu", estimate.mu}, {"sigma", estimate.sigma}};
			record["skill_ratings"] = std::move(ratings);
		}

		/** Reads the record's estimates, which must be on the current scale (RocketForge::IsCurrentMmrScale). */
		void ReadFromJSON(const nlohmann::json& record, const SkillTrackerConfig& config) {
			const auto& j = record.at("skill_ratings");
			data = {};

			for (auto& pair : j.items()) {
				if (pair.value().is_object()) {
					data[pair.key()] = RocketForge::SkillEstimate{
						pair.value().value("mu", config.initialMu),
						pair.value().value("sigma", config.initialSigma)
					};
				}
			}
		}
	};

	/** The mode's estimate in ratings; the unknown prior (initialMu, initialSigma) when ratings has none for it. */
	inline SkillEstimate GetEstimateOrDefault(const SkillRating& ratings, const std::string& mode, const SkillTrackerConfig& config) {
		auto itr = ratings.data.find(mode);
		if (itr != ratings.data.end())
			return itr->second;

		return SkillEstimate{config.initialMu, config.initialSigma};
	}
}
