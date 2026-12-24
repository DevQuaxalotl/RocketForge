#pragma once
#include <RocketForgeInference/Core/Framework.h>

#include <RocketForgeLearner/Util/Utils.h>

namespace RocketForge {
	/** Every phase timer of the training step reports under this prefix, as "Timing/Phase <stage> <phase>". */
	inline constexpr const char* PHASE_TIME_METRIC_PREFIX = "Timing/Phase ";

	/** One iteration's metrics by name, plus averages that Finish turns into values. */
	struct Report {
		using Val = double;
		std::unordered_map<std::string, Val> data;

		struct Avg {
			Val total = 0;
			uint64_t count = 0;
		};

		std::unordered_map<std::string, Avg> avgs;

		Val& operator[](const std::string& key) {
			return data[key];
		}

		Val operator[](const std::string& key) const {
			return data.at(key);
		}

		bool Has(const std::string& key) const {
			return data.find(key) != data.end();
		}

		void Add(const std::string& key, Val val) { data[key] += val; }

		/** Writes amount / seconds under key; leaves key unset when seconds isn't positive. */
		void SetPerSecond(const std::string& key, Val amount, Val seconds) {
			if (seconds > 0)
				data[key] = amount / seconds;
		}

		void AddAvg(const std::string& key, Val val) {
			auto& avg = avgs[key];
			avg.total += val;
			avg.count++;
		}

		/** Adds samples already totalled by the caller, so a hot loop can look the key up once. */
		void AddAvg(const std::string& key, const Avg& samples) {
			if (!samples.count)
				return;

			auto& avg = avgs[key];
			avg.total += samples.total;
			avg.count += samples.count;
		}

		std::string SingleToString(const std::string& key) const {
			Val val = (*this)[key];
			return key + ": " + Utils::NumToStr(val);
		}

		void Finish() {
			for (auto& pair : avgs)
				data[pair.first] = pair.second.total / (Val)pair.second.count;
			avgs.clear();
		}

		/**
		 * Prints the metrics named in keyRows to stdout, between "[Training metrics]" markers.
		 * Each leading '-' in a row indents it one level, an empty row prints a blank line, and keys the report lacks are skipped.
		 */
		void Display(const std::vector<std::string>& keyRows) const;
	};

	/** Metric label for a player count: "NvN" for an even count, otherwise "Np". */
	inline std::string TeamSizeLabel(int playerCount) {
		if (playerCount > 0 && playerCount % 2 == 0) {
			int perTeam = playerCount / 2;
			return std::to_string(perTeam) + "v" + std::to_string(perTeam);
		}

		return std::to_string(playerCount) + "p";
	}
}
