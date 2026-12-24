#include <RocketForgeLearner/Ratings/SkillLikelihood.h>

#include <algorithm>
#include <stdexcept>

namespace {
	// Derivatives of the log win probability for the standardized winner-minus-loser gap.
	struct SkillWinEvidence {
		double slope;
		double information;
	};

	SkillWinEvidence WinEvidence(double gap) {
		// The inverse Mills ratio cancels against the gap in the far negative tail.
		if (gap < -16.0) {
			const double inverse = -1.0 / gap;
			const double square = inverse * inverse;
			return {-gap + inverse * (1.0 - square * (2.0 - 10.0 * square)), 1.0 - square * (1.0 - 6.0 * square)};
		}

		const double probability = 0.5 * std::erfc(-gap / std::sqrt(2.0));
		const double density = 0.3989422804014327 * std::exp(-0.5 * gap * gap);
		const double slope = density / probability;
		return {slope, slope * (slope + gap)};
	}

	using Matrix = std::vector<std::vector<double>>;

	// Independent priors make the information positive definite even for disconnected rosters.
	void FactorInformation(Matrix& lower) {
		for (size_t row = 0; row < lower.size(); ++row) {
			for (size_t col = 0; col <= row; ++col) {
				double value = lower[row][col];
				for (size_t k = 0; k < col; ++k)
					value -= lower[row][k] * lower[col][k];

				if (row == col) {
					if (!(value > 0))
						throw std::runtime_error("Skill rating information lost positive definiteness");
					lower[row][col] = std::sqrt(value);
				} else {
					lower[row][col] = value / lower[col][col];
				}
			}
		}
	}

	std::vector<double> SolveFactored(const Matrix& lower, std::vector<double> rhs) {
		for (size_t i = 0; i < rhs.size(); ++i) {
			for (size_t j = 0; j < i; ++j)
				rhs[i] -= lower[i][j] * rhs[j];
			rhs[i] /= lower[i][i];
		}

		for (size_t i = rhs.size(); i-- > 0;) {
			for (size_t j = i + 1; j < rhs.size(); ++j)
				rhs[i] -= lower[j][i] * rhs[j];
			rhs[i] /= lower[i][i];
		}

		return rhs;
	}
}

float RocketForge::GetExpectedWinProbability(
	const SkillEstimate& a,
	const SkillEstimate& b,
	const RocketForge::SkillTrackerConfig& config
) {
	float variance = a.sigma * a.sigma + b.sigma * b.sigma + float(MatchPerformanceVariance(config));
	if (variance <= 0)
		return a.mu == b.mu ? 0.5f : static_cast<float>(a.mu > b.mu);

	return 0.5f * std::erfc((b.mu - a.mu) / std::sqrt(2.0f * variance));
}

void RocketForge::UpdateSkillEstimateAgainstFixedOpponent(
	RocketForge::SkillEstimate& current,
	const RocketForge::SkillEstimate& opponent,
	bool currentWon,
	const RocketForge::SkillTrackerConfig& config
) {
	const double currentVariance = double(current.sigma) * current.sigma;
	const double variance = currentVariance + double(opponent.sigma) * opponent.sigma + MatchPerformanceVariance(config);
	if (variance <= 0)
		return;

	const double scale = std::sqrt(variance);
	const double direction = currentWon ? 1.0 : -1.0;
	const auto evidence = WinEvidence(direction * (double(current.mu) - opponent.mu) / scale);
	current.mu += static_cast<float>(direction * currentVariance * evidence.slope / scale);

	const double posteriorVariance = currentVariance * (1.0 - currentVariance * evidence.information / variance);
	current.sigma = static_cast<float>(std::sqrt(std::max(double(config.minSigma) * config.minSigma, posteriorVariance)));
}

RocketForge::RelativeSkillRatings RocketForge::FitRelativeSkillRatings(
	int modelCount,
	const std::map<std::pair<int, int>, double>& wins,
	const RocketForge::SkillTrackerConfig& config
) {
	if (modelCount < 0 || !(config.initialSigma > 0) || !(config.beta > 0) || !std::isfinite(config.initialSigma) ||
		!std::isfinite(config.beta))
		throw std::invalid_argument("Relative skill fit needs a nonnegative roster size and positive rating scales");

	for (const auto& [pair, weight] : wins) {
		if (pair.first < 0 || pair.first >= modelCount || pair.second < 0 || pair.second >= modelCount || pair.first == pair.second ||
			!(weight > 0) || !std::isfinite(weight))
			throw std::invalid_argument("Invalid weighted skill matchup");
	}

	RelativeSkillRatings result = {};
	result.means.assign(modelCount, 0.0);
	result.covariance.assign(modelCount, std::vector<double>(modelCount, 0.0));
	if (modelCount <= 1)
		return result;

	const double variance = RocketForge::MatchPerformanceVariance(config);
	const double priorVariance = double(config.initialSigma) * config.initialSigma;

	if (wins.empty()) {
		// Without games the centered covariance is the independent prior minus the shared roster mean.
		for (int i = 0; i < modelCount; ++i) {
			std::fill(result.covariance[i].begin(), result.covariance[i].end(), -priorVariance / modelCount);
			result.covariance[i][i] += priorVariance;
		}

		return result;
	}

	const double priorPrecision = variance / priorVariance;
	std::vector<double> means(modelCount, 0.0);
	std::vector<std::vector<double>> information;

	for (int iteration = 0; iteration < 60; ++iteration) {
		information.assign(modelCount, std::vector<double>(modelCount, 0.0));
		std::vector<double> gradient(modelCount);

		for (int i = 0; i < modelCount; ++i) {
			information[i][i] = priorPrecision;
			gradient[i] = -means[i] * priorPrecision;
		}

		for (const auto& [pair, weight] : wins) {
			const auto [winner, loser] = pair;
			const auto evidence = WinEvidence(means[winner] - means[loser]);
			gradient[winner] += weight * evidence.slope;
			gradient[loser] -= weight * evidence.slope;

			const double precision = weight * evidence.information;
			information[winner][winner] += precision;
			information[loser][loser] += precision;
			information[winner][loser] -= precision;
			information[loser][winner] -= precision;
		}

		FactorInformation(information);
		const auto step = SolveFactored(information, std::move(gradient));

		double maxStep = 0.0;
		for (double delta : step)
			maxStep = std::max(maxStep, std::abs(delta));
		if (maxStep < 1e-8)
			break;
		for (int i = 0; i < modelCount; ++i)
			means[i] += step[i] / std::max(1.0, maxStep);
	}

	for (int i = 0; i < modelCount; ++i) {
		std::vector<double> unit(modelCount, 0.0);
		unit[i] = 1.0;
		result.covariance[i] = SolveFactored(information, std::move(unit));
		result.means[i] = means[i] * std::sqrt(variance);

		// Games give no information about the roster mean. Remove its prior variance from relative ratings.
		for (double& covariance : result.covariance[i])
			covariance = covariance * variance - priorVariance / modelCount;
	}

	return result;
}
