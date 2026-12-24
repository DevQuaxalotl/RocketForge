#include "FisherController.h"
#include "FisherPenalty.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace RocketForge {
	namespace {
		constexpr double MAX_LOG_ERROR = 1;

		/** 3: the identity names only the policy architecture, and the saved settings are gone. */
		constexpr int CHECKPOINT_VERSION = 3;

		// Equal weights until the horizon is reached, then an exponential average over about that many updates.
		double SampleWeight(int64_t samples, int64_t horizon) {
			return 1.0 / static_cast<double>(std::min(samples, horizon));
		}
	}

	FisherController::FisherController(const FisherPenaltyConfig& config) :
		_settings(config), _initialCoefficient(config.coefficient), _coefficient(config.coefficient) {
		const char* error = _settings.ValidationError();
		TORCH_CHECK(!error, error);
		TORCH_CHECK(_settings.Adaptive(), "The Fisher controller requires adaptive control and a positive coefficient");
		_coefficient = _initialCoefficient = std::clamp<double>(_initialCoefficient, _settings.minCoefficient, _settings.maxCoefficient);
	}

	void FisherController::Update(const FisherPassStats& stats, Report& report) {
		report["Debug/Fisher Next Coefficient"] = _coefficient;
		if (stats.channelScores.empty())
			return;

		// A change of architecture invalidates the averages; within a run the layout never changes.
		bool sameLayout = _channelAverages.size() == stats.channelScores.size();
		for (size_t site = 0; sameLayout && site < _channelAverages.size(); ++site)
			sameLayout = _channelAverages[site].size() == stats.channelScores[site].size();
		if (!sameLayout) {
			_channelAverages.assign(stats.channelScores.size(), {});
			for (size_t site = 0; site < stats.channelScores.size(); ++site)
				_channelAverages[site].assign(stats.channelScores[site].size(), 0.0);
			_channelSamples = 0;
		}

		++_channelSamples;
		const double channelWeight = SampleWeight(_channelSamples, _settings.smoothingUpdates);
		double maxScore = 0;
		for (size_t site = 0; site < stats.channelScores.size(); ++site) {
			auto& averages = _channelAverages[site];
			for (size_t channel = 0; channel < averages.size(); ++channel) {
				averages[channel] += channelWeight * (stats.channelScores[site][channel] - averages[channel]);
				maxScore = std::max(maxScore, averages[channel]);
			}
		}

		// The share scales with the coefficient, so its per-coefficient average stays valid as the coefficient moves.
		// Averaging in log space keeps one several-fold reading of a noisy PPO gradient from dominating.
		if (std::isfinite(stats.gradShare) && stats.gradShare > 0) {
			const double sample = stats.gradShare / _coefficient;
			++_shareSamples;
			_sharePerCoefficient = _sharePerCoefficient > 0
				? _sharePerCoefficient * std::pow(sample / _sharePerCoefficient, SampleWeight(_shareSamples, _settings.smoothingUpdates))
				: sample;
		}

		const double smoothedKL = maxScore / 2;
		const double logError = std::log(std::max(smoothedKL, 1e-30) / _settings.targetChannelKL);
		double next = _coefficient * std::exp(_settings.adaptRate * std::clamp(logError, -MAX_LOG_ERROR, MAX_LOG_ERROR));
		next = std::clamp<double>(next, _settings.minCoefficient, _settings.maxCoefficient);

		if (_sharePerCoefficient > 0) {
			// Climb toward the share floor at the adapt rate rather than jumping, so turning it on is as smooth as any other change.
			const double shareFloor = std::min<double>(_settings.minGradShare / _sharePerCoefficient, _settings.maxCoefficient);
			report["Debug/Fisher Share Floor Coefficient"] = shareFloor;
			if (next < shareFloor)
				next = std::min(shareFloor, std::max(next, _coefficient * std::exp(_settings.adaptRate)));

			// The share cap protects the primary loss, so it takes priority over every other bound.
			const double shareCap = _settings.maxGradShare / _sharePerCoefficient;
			report["Debug/Fisher Share Cap Coefficient"] = shareCap;
			next = std::min(next, shareCap);
		}

		report["Optimizer/Fisher Smoothed Channel KL"] = smoothedKL;
		report["Debug/Fisher Next Coefficient"] = next;
		_coefficient = next;
	}

	void FisherController::Reset() {
		_coefficient = _initialCoefficient;
		_channelAverages.clear();
		_sharePerCoefficient = 0;
		_channelSamples = _shareSamples = 0;
	}

	void FisherController::SerializeCheckpoint(JsonArchive& ar, const std::string& identity) {
		if (ar.IsLoading())
			Reset();

		std::string savedIdentity = ar.IsSaving() ? identity : "";
		int version = ar.IsSaving() ? CHECKPOINT_VERSION : 0;
		double coefficient = ar.IsSaving() ? _coefficient : std::numeric_limits<double>::quiet_NaN();
		std::vector<std::vector<double>> channelAverages = _channelAverages;
		double sharePerCoefficient = _sharePerCoefficient;
		int64_t channelSamples = _channelSamples, shareSamples = _shareSamples;
		ar.Field("version", version);
		ar.Field("identity", savedIdentity);
		ar.Field("coefficient", coefficient);
		ar.Field("channel_averages", channelAverages);
		ar.Field("share_per_coefficient", sharePerCoefficient);
		ar.Field("channel_samples", channelSamples);
		ar.Field("share_samples", shareSamples);
		if (ar.IsSaving() || version != CHECKPOINT_VERSION || savedIdentity != identity || !ar.GetErrors().empty())
			return;

		bool valid = std::isfinite(coefficient) && coefficient > 0 && std::isfinite(sharePerCoefficient) && sharePerCoefficient >= 0 &&
			channelSamples >= 0 && shareSamples >= 0;
		for (const auto& channels : channelAverages) {
			for (double score : channels)
				valid = valid && std::isfinite(score) && score >= 0;
		}
		if (!valid)
			return;

		// Changed settings keep the measurements and coefficient, and steer toward their own targets from there.
		_coefficient = std::clamp<double>(coefficient, _settings.minCoefficient, _settings.maxCoefficient);
		_channelAverages = std::move(channelAverages);
		_sharePerCoefficient = sharePerCoefficient;
		_channelSamples = channelSamples;
		_shareSamples = shareSamples;
	}
}
