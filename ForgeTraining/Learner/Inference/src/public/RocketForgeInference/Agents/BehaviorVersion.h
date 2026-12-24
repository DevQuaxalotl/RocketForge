#pragma once

#include <memory>
#include <utility>

namespace RocketForge {
	/**
	 * How the library's stock components behave for a bot.
	 * A segment records its version in its agent setup and passes it to every segment that continues or branches from it,
	 * so a bot keeps training and playing the way it started; only training from scratch starts at the latest version.
	 * A setup saved without a version is version 1.
	 *
	 * The stock classes and LearnerConfig's own values are always the latest version.
	 * An older version is kept beside them, in a class or function named for it that changes back only what differed.
	 *
	 * Version 1, the first public release:
	 * - AdvancedObsPaddedV1 keeps the cars' order, DefaultObsPaddedV1 shuffles them every step, and both show demolished cars;
	 * - DefaultActionV1 has the original action masks;
	 * - ApplyVersion1Defaults trains with plain Adam, clipped PPO, FP32, a gamma of 0.99, unmasked entropy,
	 *   rewards clipped at 10 and a minimum action probability of 0.0001,
	 *   without the Fisher penalty or a goal critic;
	 * - the base stage's episodes have no 120 s timeout.
	 *
	 * Documentation/Concepts/BehaviorVersions.md compares the versions and says how to add one.
	 */
	inline constexpr int FIRST_BEHAVIOR_VERSION = 1;
	inline constexpr int BEHAVIOR_VERSION_2 = 2;
	inline constexpr int LATEST_BEHAVIOR_VERSION = BEHAVIOR_VERSION_2;

	/** Builds a stock class, or for a bot at version 1 the V1 class that derives from it. */
	template <class Stock, class V1, class... Args>
	std::unique_ptr<Stock> MakeForBehaviorVersion(int behaviorVersion, Args&&... args) {
		if (behaviorVersion < BEHAVIOR_VERSION_2)
			return std::make_unique<V1>(std::forward<Args>(args)...);

		return std::make_unique<Stock>(std::forward<Args>(args)...);
	}
}
