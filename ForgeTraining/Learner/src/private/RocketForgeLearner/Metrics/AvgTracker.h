#pragma once
#include <RocketForgeInference/Core/Framework.h>

#include <cmath>

namespace RocketForge {
	/** Running mean of float samples; NaN samples are ignored. */
	struct AvgTracker {
		float total = 0;
		uint64_t count = 0;

		/** Returns 0 before the first sample. */
		float Get() const {
			if (count > 0) {
				return total / count;
			} else {
				return 0;
			}
		}

		void Add(float val) {
			if (!std::isnan(val)) {
				total += val;
				count++;
			}
		}

		AvgTracker& operator+=(float val) {
			Add(val);
			return *this;
		}

		void Add(float totalVal, uint64_t addedCount) {
			if (!std::isnan(totalVal)) {
				total += totalVal;
				count += addedCount;
			}
		}

		AvgTracker& operator+=(const AvgTracker& other) {
			Add(other.total, other.count);
			return *this;
		}

		void Reset() {
			total = 0;
			count = 0;
		}
	};
}
