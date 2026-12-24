#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace RocketForge {
	/** How far training with CUDA graphs ended from training without them, from the same start and on the same rollouts. */
	struct TrainingGraphComparison {
		struct Difference {
			/** The network or the metric. */
			std::string name;

			/** How far a run with graphs, and a second run without them, ended from the first run without graphs. */
			double graphDifference = 0, repeatDifference = 0;
		};

		/** Every network the update trains, each difference as a share of how far the first run moved its weights. */
		std::vector<Difference> networks;

		/** The last update's metrics other than timings and counts of graph use, each difference as a share of the larger value. */
		std::vector<Difference> metrics;

		/** How many recorded passes the run with graphs replayed; 0 when the update couldn't use graphs. */
		int64_t replays = 0;
	};
}
