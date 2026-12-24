#include "ModelBenchmarkInternal.h"

#include <RocketForgeLearner/Ratings/SkillLikelihood.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace RocketForgeTraining::ModelBenchmarkInternal
{
	double InverseNormalCDF(double p) {
		p = std::clamp(p, 1e-9, 1.0 - 1e-9);
		static constexpr double a[] = {
			-3.969683028665376e+01,
			2.209460984245205e+02,
			-2.759285104469687e+02,
			1.383577518672690e+02,
			-3.066479806614716e+01,
			2.506628277459239e+00
		};
		static constexpr double b[] =
			{-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01};
		static constexpr double c[] = {
			-7.784894002430293e-03,
			-3.223964580411365e-01,
			-2.400758277161838e+00,
			-2.549732539343734e+00,
			4.374664141464968e+00,
			2.938163982698783e+00
		};
		static constexpr double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
		const double plow = 0.02425;
		const double phigh = 1.0 - plow;

		if (p < plow) {
			double q = std::sqrt(-2.0 * std::log(p));
			return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
				((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
		}

		if (p > phigh) {
			double q = std::sqrt(-2.0 * std::log(1.0 - p));
			return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
				((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
		}

		double q = p - 0.5;
		double r = q * q;
		return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
			(((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
	}

	namespace
	{
		std::string FormatPercent(double value) {
			std::ostringstream out;
			if (value > 0.999)
				out << ">99.9%";
			else
				out << std::fixed << std::setprecision(1) << (value * 100.0) << "%";
			return out.str();
		}
	}

	double ClampProbability(double p) {
		return std::clamp(p, 1e-4, 1.0 - 1e-4);
	}

	double NormalCDF(double x) {
		return 0.5 * std::erfc(-x / std::sqrt(2.0));
	}

	MmrFit FitMmr(int numModels, const std::vector<BenchmarkOutcome>& outcomes) {
		std::map<std::pair<int, int>, double> wins;

		for (const auto& outcome : outcomes) {
			if (outcome.winner >= 0 && outcome.winner < numModels && outcome.loser >= 0 && outcome.loser < numModels &&
				outcome.winner != outcome.loser && outcome.weight > 0 && std::isfinite(outcome.weight))
				wins[{outcome.winner, outcome.loser}] += outcome.weight;
		}

		auto fit = RocketForge::FitRelativeSkillRatings(numModels, wins, {});
		return {std::move(fit.means), std::move(fit.covariance)};
	}

	double DifferenceVariance(const std::vector<std::vector<double>>& covariance, int a, int b) {
		if (a < 0 || b < 0 || a >= (int)covariance.size() || b >= (int)covariance.size())
			return 1e9;
		double var = covariance[a][a] + covariance[b][b] - 2.0 * covariance[a][b];
		return std::max(var, 1e-6);
	}

	double ConfidenceBetter(const MmrFit& fit, int a, int b) {
		double diff = fit.mmr[a] - fit.mmr[b];
		double se = std::sqrt(DifferenceVariance(fit.covariance, a, b));
		return NormalCDF(diff / se);
	}

	std::string FormatConfidenceList(const MmrFit& fit, const std::vector<std::string>& names, int modelIdx) {
		std::ostringstream out;
		std::vector<int> lowerRatedModels;
		lowerRatedModels.reserve(names.size());
		for (int other = 0; other < (int)names.size(); other++) {
			if (other != modelIdx && fit.mmr[modelIdx] > fit.mmr[other])
				lowerRatedModels.push_back(other);
		}
		std::sort(lowerRatedModels.begin(), lowerRatedModels.end(), [&](int a, int b) {
			if (fit.mmr[a] != fit.mmr[b])
				return fit.mmr[a] > fit.mmr[b];
			return names[a] < names[b];
		});

		bool any = false;
		for (int other : lowerRatedModels) {
			double conf = ConfidenceBetter(fit, modelIdx, other);
			if (any)
				out << ", ";
			out << names[other] << " (";
			if (conf > 0.999)
				out << ">99.9%";
			else
				out << std::fixed << std::setprecision(1) << (conf * 100.0) << "%";
			out << ")";
			any = true;
		}
		if (!any)
			return "--";
		return out.str();
	}

	MmrFit MakeRelative(MmrFit fit) {
		if (fit.mmr.empty())
			return fit;
		double lowest = *std::min_element(fit.mmr.begin(), fit.mmr.end());
		for (double& mmr : fit.mmr)
			mmr -= lowest;
		return fit;
	}

	void AnchorFitsToOverallFloor(MmrFit& overallFit, MmrFit& kickoffFit, MmrFit& postKickoffFit) {
		if (overallFit.mmr.empty())
			return;

		const double overallFloor = *std::min_element(overallFit.mmr.begin(), overallFit.mmr.end());

		for (MmrFit* fit : {&overallFit, &kickoffFit, &postKickoffFit}) {
			for (double& mmr : fit->mmr)
				mmr -= overallFloor;
		}
	}

	std::vector<int> BuildRankOrderFromFit(int numModels, const MmrFit& fit, const std::vector<std::string>& names) {
		std::vector<int> order(numModels);
		std::iota(order.begin(), order.end(), 0);
		if (numModels <= 1)
			return order;

		std::sort(order.begin(), order.end(), [&](int a, int b) {
			// Fixed buckets keep the name tie-break transitive for nearly equal estimates.
			const double ratingA = std::round(fit.mmr[a] * 1e6);
			const double ratingB = std::round(fit.mmr[b] * 1e6);
			if (ratingA != ratingB)
				return ratingA > ratingB;
			return names[a] < names[b];
		});
		return order;
	}

	std::vector<int> BuildRankOrder(
		int numModels,
		const std::vector<BenchmarkOutcome>& outcomes,
		const std::vector<std::string>& names) {
		if (numModels <= 1 || outcomes.empty()
			|| !HasConnectedOutcomeGraph(numModels, outcomes)) {
			std::vector<int> order(numModels);
			std::iota(order.begin(), order.end(), 0);
			std::sort(order.begin(), order.end(), [&](int a, int b) {
				return names[a] < names[b];
			});
			return order;
		}

		return BuildRankOrderFromFit(numModels, MakeRelative(FitMmr(numModels, outcomes)), names);
	}

	LiveMmrEstimate BuildLiveMmrEstimate(
		int numModels,
		const std::vector<BenchmarkOutcome>& outcomes,
		const std::vector<std::string>& names
	) {
		LiveMmrEstimate estimate;
		estimate.hasEvidence = numModels > 1 && !outcomes.empty();
		estimate.connected = estimate.hasEvidence && HasConnectedOutcomeGraph(numModels, outcomes);
		if (estimate.connected) {
			estimate.fit = MakeRelative(FitMmr(numModels, outcomes));
			estimate.order = BuildRankOrderFromFit(numModels, estimate.fit, names);
		} else {
			estimate.order.resize(numModels);
			std::iota(estimate.order.begin(), estimate.order.end(), 0);
			std::sort(estimate.order.begin(), estimate.order.end(), [&](int a, int b) {
				return names[a] < names[b];
			});
		}

		return estimate;
	}

	std::string FormatLiveEstimateSummary(
		const LiveMmrEstimate& estimate,
		const std::vector<std::string>& names,
		double mmrRangeConfidence
	) {
		if (!estimate.hasEvidence)
			return "Benchmark estimates:\n  collecting evidence";
		if (!estimate.connected)
			return "Benchmark estimates:\n  collecting evidence to connect every model";

		const MmrFit& fit = estimate.fit;
		const std::vector<int>& order = estimate.order;
		const double z = ModelBenchmarkMath::ConfidenceToZ(mmrRangeConfidence);

		std::ostringstream out;
		out << "Benchmark MMR:";
		for (int i = 0; i < (int)order.size(); i++) {
			int modelIdx = order[i];
			double se = std::sqrt(std::max(1e-6, fit.covariance[modelIdx][modelIdx]));
			double low = fit.mmr[modelIdx] - z * se;
			double high = fit.mmr[modelIdx] + z * se;
			out << "\n  " << names[modelIdx] << " +" << std::fixed << std::setprecision(0) << fit.mmr[modelIdx] << " [" << low << ", "
				<< high << "]";
		}

		out << "\nBenchmark Ranking Confidence:";
		if (order.size() < 2) {
			out << "\n  collecting evidence";
			return out.str();
		}
		for (int i = 0; i + 1 < (int)order.size(); i++) {
			int better = order[i];
			int worse = order[i + 1];
			out << "\n  " << names[better] << " > " << names[worse] << " " << FormatPercent(ConfidenceBetter(fit, better, worse));
		}

		return out.str();
	}

	std::string FormatLiveEstimateSummary(
		int numModels,
		const std::vector<BenchmarkOutcome>& outcomes,
		const std::vector<std::string>& names,
		double mmrRangeConfidence
	) {
		return FormatLiveEstimateSummary(BuildLiveMmrEstimate(numModels, outcomes, names), names, mmrRangeConfidence);
	}

	bool AllRangesSmallEnough(const MmrFit& fit, double confidence, double maxRange) {
		if (fit.mmr.empty())
			return false;

		double z = ModelBenchmarkMath::ConfidenceToZ(confidence);

		for (int i = 0; i < (int)fit.mmr.size(); i++) {
			double se = std::sqrt(std::max(1e-6, fit.covariance[i][i]));
			if (2.0 * z * se > maxRange)
				return false;
		}
		return true;
	}

	bool HasMinimumRatedOutcomesForEarlyStop(int ratedOutcomeCount, int matchupCount) {
		return matchupCount > 0 && ratedOutcomeCount >= matchupCount * 2;
	}

	bool HasConnectedOutcomeGraph(int numModels, const std::vector<BenchmarkOutcome>& outcomes) {
		if (numModels < 2)
			return false;

		std::vector<std::vector<int>> neighbors(numModels);
		for (const BenchmarkOutcome& outcome : outcomes) {
			if (outcome.winner < 0 || outcome.winner >= numModels
				|| outcome.loser < 0 || outcome.loser >= numModels
				|| outcome.winner == outcome.loser) {
				continue;
			}
			neighbors[outcome.winner].push_back(outcome.loser);
			neighbors[outcome.loser].push_back(outcome.winner);
		}

		std::vector<bool> visited(numModels, false);
		std::vector<int> pending = { 0 };
		visited[0] = true;
		while (!pending.empty()) {
			const int model = pending.back();
			pending.pop_back();
			for (int neighbor : neighbors[model]) {
				if (visited[neighbor])
					continue;
				visited[neighbor] = true;
				pending.push_back(neighbor);
			}
		}
		return std::all_of(visited.begin(), visited.end(), [](bool value) { return value; });
	}
}

double RocketForgeTraining::ModelBenchmarkMath::ConfidenceToZ(double confidence) {
	confidence = std::clamp(confidence, 0.5, 0.9999);
	return ModelBenchmarkInternal::InverseNormalCDF(0.5 + confidence * 0.5);
}

double RocketForgeTraining::ModelBenchmarkMath::EloFromWinProbability(double winProbability) {
	winProbability = ModelBenchmarkInternal::ClampProbability(winProbability);
	return 400.0 * std::log10(winProbability / (1.0 - winProbability));
}

double RocketForgeTraining::ModelBenchmarkMath::MmrFromWinProbability(double winProbability) {
	winProbability = ModelBenchmarkInternal::ClampProbability(winProbability);
	return std::sqrt(RocketForge::MatchPerformanceVariance({})) * ModelBenchmarkInternal::InverseNormalCDF(winProbability);
}

bool RocketForgeTraining::ModelBenchmarkMath::IsFullRankingKnown(
	const std::vector<double>& mmr,
	const std::vector<std::vector<double>>& covariance,
	double confidence
) {
	if (mmr.size() < 2)
		return false;
	std::vector<int> order(mmr.size());
	std::iota(order.begin(), order.end(), 0);
	std::sort(order.begin(), order.end(), [&](int a, int b) { return mmr[a] > mmr[b]; });
	for (int i = 0; i + 1 < (int)order.size(); i++) {
		int a = order[i];
		int b = order[i + 1];
		double se = std::sqrt(ModelBenchmarkInternal::DifferenceVariance(covariance, a, b));
		if (ModelBenchmarkInternal::NormalCDF((mmr[a] - mmr[b]) / se) < confidence)
			return false;
	}
	return true;
}
