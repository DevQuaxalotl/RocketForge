#pragma once

#include <RocketForgeLearner/AddOns/Fisher/FisherPenaltyConfig.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include <string>
#include <vector>

namespace RocketForge {
	struct FisherPassStats;

	/**
	 * Moves the Fisher coefficient toward a target KL divergence for zeroing the most sensitive channel.
	 * The measured gradient share bounds the coefficient so the penalty neither dominates the primary loss nor fades away.
	 */
	class FisherController {
	public:
		explicit FisherController(const FisherPenaltyConfig& config);

		double Coefficient() const {
			return _coefficient;
		}

		/** Chooses the coefficient for the next learning pass from this pass's measurements. */
		void Update(const FisherPassStats& stats, Report& report);

		/**
		 * Restores the coefficient, clamped to the current limits, and the averages saved for the same policy (see PolicyCheckpointIdentity),
		 * whatever the stage, segment or Fisher settings.
		 */
		void SerializeCheckpoint(JsonArchive& ar, const std::string& identity);

	private:
		void Reset();

		FisherPenaltyConfig _settings;
		double _initialCoefficient, _coefficient;

		/** Per layer, each channel's score averaged over recent updates. */
		std::vector<std::vector<double>> _channelAverages;

		/** The gradient share per unit of coefficient, averaged in log space. Zero means none has been measured. */
		double _sharePerCoefficient = 0;

		/** Measurements so far, which weight the averages equally until the smoothing horizon is reached. */
		int64_t _channelSamples = 0, _shareSamples = 0;
	};
}
