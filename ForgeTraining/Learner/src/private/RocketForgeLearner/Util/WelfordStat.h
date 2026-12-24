#pragma once
#include <RocketForgeInference/Core/FrameworkTorch.h>
#include <RocketForgeInference/Core/JsonArchive.h>

#include <cmath>
#include <string>

namespace RocketForge {
	/** Running mean and variance of a scalar stream (Welford's algorithm); saved and loaded through Serialize. */
	struct WelfordStat {
		double runningMean = 0;
		double runningVariance = 0;

		int64_t count = 0;

		void Increment(const FList& samples) {
			for (float sample : samples) {
				double delta = (double)sample - runningMean;
				double deltaN = delta / (count + 1);

				runningMean += deltaN;
				runningVariance += delta * deltaN * count;
				count++;
			}
		}

		void Reset() {
			*this = WelfordStat();
		}

		/**
		 * Sample standard deviation; 1 before two samples, and 1 in place of a zero variance, so dividing by it is always safe.
		 * ForgeDebugger's CriticValueMath repeats this rule for saved stats.
		 */
		double GetSTD() const {
			if (count < 2)
				return 1;

			double curVar = runningVariance / (count - 1);
			if (curVar == 0)
				curVar = 1;

			return std::sqrt(curVar);
		}

		void Serialize(JsonArchive& ar) {
			ar.Field("mean", runningMean);
			ar.Field("var", runningVariance);
			ar.Field("count", count);
		}
	};

	/** WelfordStat for each column of a fixed-width row, such as one observation. */
	struct BatchedWelfordStat {
		int width;
		std::vector<double> runningMeans;
		std::vector<double> runningVariances;

		int64_t count = 0;

		explicit BatchedWelfordStat(int width) : width(width) {
			runningMeans.resize(width);
			runningVariances.resize(width);
		}

		void IncrementRow(const float* samples) { IncrementRow(samples, width); }

		/**
		 * Adds the first prefixWidth columns of a row, keeping the checkpoint width when only a prefix needs running statistics.
		 * count still rises, so columns past the prefix hold no meaningful statistics and must not be read.
		 */
		void IncrementRow(const float* samples, int prefixWidth) {
			RG_ASSERT(prefixWidth <= width);
			for (int i = 0; i < prefixWidth; i++) {
				double delta = samples[i] - runningMeans[i];
				double deltaN = delta / (count + 1);
				runningMeans[i] += deltaN;
				runningVariances[i] += delta * deltaN * count;
			}

			count++;
		}

		void Reset() {
			*this = BatchedWelfordStat(width);
		}

		const std::vector<double>& GetMean() const { return runningMeans; }

		/** Per-column WelfordStat::GetSTD: 1 before two rows, and 1 in place of a zero variance. */
		std::vector<double> GetSTD() const {
			if (count < 2)
				return std::vector<double>(width, 1);

			std::vector<double> result = runningVariances;
			for (double& d : result) {
				d /= (count - 1);
				if (d == 0)
					d = 1;

				d = std::sqrt(d);
			}

			return result;
		}

		/** On load, records an error when the saved vectors don't hold width values; callers reset the stats on any load error. */
		void Serialize(JsonArchive& ar) {
			ar.Field("means", runningMeans);
			ar.Field("vars", runningVariances);
			ar.Field("count", count);

			const size_t expectedSize = (size_t)width;

			if (ar.IsLoading() && (runningMeans.size() != expectedSize || runningVariances.size() != expectedSize)) {
				ar.FieldError(
					"means",
					"holds " + std::to_string(runningMeans.size()) + " means and " + std::to_string(runningVariances.size()) +
						" variances; the width is " + std::to_string(width)
				);
			}
		}
	};
}
