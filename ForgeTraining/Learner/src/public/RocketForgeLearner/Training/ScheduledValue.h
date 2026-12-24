#pragma once

#include <RocketForgeInference/Core/JsonArchive.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace RocketForge {

	enum class ScheduleShape {
		/** Oscillates around target by amplitude, repeating every period. */
		SINE,

		/** Ramps straight from start to end. */
		LINEAR,

		/** Ramps along a half cosine: slow at both ends, fastest in the middle. */
		COSINE,

		/** Ramps by a constant ratio per timestep, which suits values like learning rates that span orders of magnitude. */
		EXPONENTIAL
	};

	inline const EnumNames<ScheduleShape> SCHEDULE_SHAPE_NAMES = { {
		{ ScheduleShape::SINE, "sine" },
		{ ScheduleShape::LINEAR, "linear" },
		{ ScheduleShape::COSINE, "cosine" },
		{ ScheduleShape::EXPONENTIAL, "exponential" },
	} };

	/**
	 * Float value that can stay constant, follow a sine wave, or ramp one way between two values (see ScheduleShape).
	 * A ramp stores its start value in target, end - start in amplitude, and its duration in period.
	 * Update() caches the active value so training code can read it cheaply.
	 */
	struct ScheduledFloat {
		float target = 0.f;
		float amplitude = 0.f;
		uint64_t period = 0;
		uint64_t startTimestep = 0;

		/** Used by SINE only. */
		float phaseOffsetRadians = 0.f;

		ScheduleShape shape = ScheduleShape::SINE;
		bool hasLastTimestep = false;
		float currentValue = 0.f;

		ScheduledFloat() = default;

		ScheduledFloat(float value)
			: target(value), currentValue(value) {}

		ScheduledFloat(float target, float amplitude, uint64_t period)
			: target(target), amplitude(amplitude), period(period), currentValue(target) {}

		/** One-way move from startValue to endValue between the two timesteps; holds each end outside them. */
		static ScheduledFloat Ramp(ScheduleShape shape, float startValue, float endValue, uint64_t startTimestep, uint64_t endTimestep) {
			// An end before the start leaves period 0, which ValidationError rejects, instead of letting the subtraction wrap.
			const uint64_t duration = endTimestep > startTimestep ? endTimestep - startTimestep : 0;

			ScheduledFloat ramp(startValue, endValue - startValue, duration);
			ramp.shape = shape;
			ramp.startTimestep = startTimestep;
			return ramp;
		}

		ScheduledFloat& operator=(float value) {
			target = value;
			amplitude = 0.f;
			period = 0;
			startTimestep = 0;
			phaseOffsetRadians = 0.f;
			shape = ScheduleShape::SINE;
			hasLastTimestep = false;
			currentValue = value;
			return *this;
		}

		operator float() const {
			return Get();
		}

		float Get() const {
			return hasLastTimestep ? currentValue : target;
		}

		float MinValue() const {
			if (shape == ScheduleShape::SINE)
				return target - std::abs(amplitude);

			return std::min(target, target + amplitude);
		}

		float MaxValue() const {
			if (shape == ScheduleShape::SINE)
				return target + std::abs(amplitude);

			return std::max(target, target + amplitude);
		}

		bool IsScheduled() const {
			return amplitude != 0.f && period > 0;
		}

		bool HasFiniteInputs() const {
			return std::isfinite(target) && std::isfinite(amplitude) && std::isfinite(phaseOffsetRadians);
		}

		/** False for an exponential ramp whose endpoints are zero or differ in sign. */
		bool HasValidShapeInputs() const {
			if (shape != ScheduleShape::EXPONENTIAL)
				return true;

			const float endValue = target + amplitude;
			return target != 0.f && endValue != 0.f && (target > 0.f) == (endValue > 0.f);
		}

		/** Returns nullptr when the schedule can run, otherwise why it can't. */
		const char* ValidationError() const {
			if (!HasFiniteInputs())
				return "A schedule's target, amplitude and phase must be finite";
			if (amplitude != 0.f && period == 0)
				return "A schedule with a non-zero amplitude needs a positive period, so a ramp must end after it starts";
			if (!HasValidShapeInputs())
				return "An exponential ramp's endpoints must be non-zero and share a sign";

			return nullptr;
		}

		float ValueAt(uint64_t totalTimesteps) const {
			if (!IsScheduled())
				return target;

			const uint64_t elapsed = totalTimesteps > startTimestep
				? totalTimesteps - startTimestep
				: 0;

			const double progress = std::min(static_cast<double>(elapsed) / static_cast<double>(period), 1.0);

			switch (shape) {
			case ScheduleShape::SINE:
				{
					const double phase = std::fmod(static_cast<double>(elapsed), static_cast<double>(period)) / static_cast<double>(period);
					constexpr double TWO_PI = 6.283185307179586476925286766559;
					return target + amplitude * static_cast<float>(std::sin(phase * TWO_PI + phaseOffsetRadians));
				}

			case ScheduleShape::LINEAR:
				return static_cast<float>(target + amplitude * progress);

			case ScheduleShape::COSINE: {
				constexpr double PI = 3.14159265358979323846264338327950;
				return static_cast<float>(target + amplitude * 0.5 * (1.0 - std::cos(PI * progress)));
			}

			case ScheduleShape::EXPONENTIAL: {
				const double endValue = static_cast<double>(target) + amplitude;
				return static_cast<float>(target * std::pow(endValue / target, progress));
			}
			}

			return target;
		}

		float Update(uint64_t totalTimesteps) {
			hasLastTimestep = true;
			currentValue = ValueAt(totalTimesteps);
			return currentValue;
		}
	};
}
