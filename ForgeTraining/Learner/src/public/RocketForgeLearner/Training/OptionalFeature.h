#pragma once

#include <optional>
#include <type_traits>

namespace RocketForge {
	/** A feature switch that holds its configuration while enabled. */
	template <typename Config>
	struct OptionalFeature : std::optional<Config> {
		using std::optional<Config>::optional;
		using std::optional<Config>::operator=;

		/** Enabling keeps existing settings. Disabling clears them. */
		template <typename Bool, std::enable_if_t<std::is_same_v<Bool, bool>, int> = 0>
		OptionalFeature& operator=(Bool enabled) {
			if (!enabled)
				this->reset();
			else if (!this->has_value())
				this->emplace();

			return *this;
		}
	};
}
