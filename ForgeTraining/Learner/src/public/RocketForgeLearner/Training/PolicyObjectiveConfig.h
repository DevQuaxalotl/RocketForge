#pragma once

#include <RocketForgeInference/Core/JsonArchive.h>
#include <cmath>

namespace RocketForge {
	inline constexpr float DEFAULT_PPO_CLIP_RANGE = 0.2f;

	enum class PolicyObjective { ClippedPPO, CispoPositive, AlgorithmDefault };

	inline const EnumNames<PolicyObjective> POLICY_OBJECTIVE_NAMES = {{
		{PolicyObjective::AlgorithmDefault, "algorithm-default"},
		{PolicyObjective::ClippedPPO, "clipped-ppo"},
		{PolicyObjective::CispoPositive, "cispo-positive"},
	}};

	struct PolicyObjectiveConfig {
		/** AlgorithmDefault follows ppoDefault for PPO. PPG uses its clipped policy phase. */
		PolicyObjective mode = PolicyObjective::AlgorithmDefault;

		/** What AlgorithmDefault means for PPO. */
		PolicyObjective ppoDefault = PolicyObjective::CispoPositive;

		/** Offsets from a probability ratio of one for the positive-advantage importance weight. */
		float lowerClip = 0.20f;
		float upperClip = 0.28f;

		/** The objective PPO trains with: AlgorithmDefault resolves to ppoDefault. */
		PolicyObjective EffectivePPOMode() const { return mode == PolicyObjective::AlgorithmDefault ? ppoDefault : mode; }

		/**
		 * Returns nullptr when the clips are valid, otherwise why they aren't.
		 * The CISPO clips are checked only when the effective PPO mode is CISPO-positive,
		 * so a PPG caller forces clipped PPO first, as AlgorithmValidationError does.
		 */
		const char* ClipValidationError(float ppoClipRange) const {
			if (!std::isfinite(ppoClipRange) || ppoClipRange < 0)
				return "Clip Range must be finite and nonnegative";
			if (EffectivePPOMode() == PolicyObjective::ClippedPPO)
				return nullptr;
			if (!(lowerClip >= 0 && lowerClip <= 1))
				return "CISPO Lower Clip must be between 0 and 1";
			if (!std::isfinite(upperClip) || upperClip < 0)
				return "CISPO Upper Clip must be finite and nonnegative";

			return nullptr;
		}

		void Serialize(JsonArchive& ar) {
			ar.EnumField("mode", mode, POLICY_OBJECTIVE_NAMES);
			ar.Field("lower_clip", lowerClip);
			ar.Field("upper_clip", upperClip);
		}
	};
}
