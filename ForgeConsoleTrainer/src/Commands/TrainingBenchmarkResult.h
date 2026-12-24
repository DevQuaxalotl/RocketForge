#pragma once

#include <RocketForgeInference/Core/JsonArchive.h>

#include <cstdint>

namespace RocketForge::Cli {

	/** What training-benchmark --json writes. */
	struct TrainingBenchmarkResult {
		double overallSps = 0;
		double collectionSps = 0;
		double consumptionSps = 0;
		int measuredIterations = 0;

		/** Rows per pass after any memory fit; 0 when the update ran each batch whole on the CPU. */
		int64_t microBatchRows = 0;

		/** Steps each arena plays per iteration. */
		int64_t stepsPerArena = 0;

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.Field("overallSps", overallSps);
			ar.Field("collectionSps", collectionSps);
			ar.Field("consumptionSps", consumptionSps);
			ar.Field("measuredIterations", measuredIterations);
			ar.Field("microBatchRows", microBatchRows);
			ar.Field("stepsPerArena", stepsPerArena);
		}
	};

}
