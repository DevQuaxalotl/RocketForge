#pragma once
#include <RocketForgeInference/Core/Framework.h>

#include <chrono>

namespace RocketForge {
	struct Timer {
		std::chrono::steady_clock::time_point startTime;

		Timer() {
			Reset();
		}

		/** Seconds since construction or the last Reset. */
		double Elapsed() const {
			auto endTime = std::chrono::steady_clock::now();
			std::chrono::duration<double> elapsed = endTime - startTime;
			return elapsed.count();
		}

		void Reset() { startTime = std::chrono::steady_clock::now(); }
	};
}
