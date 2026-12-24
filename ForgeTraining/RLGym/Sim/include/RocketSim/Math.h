#pragma once
#include "MathTypes.h"

namespace RocketSim {

struct LinearPieceCurve {
	std::map<float, float> valueMappings;

	float GetOutput(float input, float defaultOutput = 1) const;
};

namespace Math {
	btVector3 RoundVec(btVector3 vec, float precision);

	// NOTE: min is inclusive, max is exclusive
	// Seed will be used if not -1
	int RandInt(int min, int max, int seed = -1);

	float RandFloat(float min = 0, float max = 1);

	btVector3 RandVec(const btVector3& min, const btVector3& max);

	/** The engine RandInt, RandFloat and RandVec draw from on this thread: the innermost ScopedRandEngine's, else the thread's own clock-seeded one. */
	std::default_random_engine& GetRandEngine();

	/**
	 * Routes this thread's draws to engine while it lives, so work on one arena draws from that arena's seeded engine
	 * whichever thread runs it. Scopes nest; the innermost one wins.
	 */
	class ScopedRandEngine {
	public:
		explicit ScopedRandEngine(std::default_random_engine& engine);
		~ScopedRandEngine();

		ScopedRandEngine(const ScopedRandEngine&) = delete;
		ScopedRandEngine& operator=(const ScopedRandEngine&) = delete;

	private:
		std::default_random_engine* _previous;
	};

	/** A well-mixed seed for one of several independent streams drawn from one seed (SplitMix64). */
	uint64_t MixSeed(uint64_t seed, uint64_t stream);

	float WrapNormalizeFloat(float val, float minmax);

	// Simulates aggressive UE3 rotator rounding when converting from a UE3 rotator to vector
	Angle RoundAngleUE3(Angle ang);
}

}