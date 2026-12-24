#pragma once
#include "StateSetter.h"

namespace RLGC {
	class RandomState : public StateSetter {
	public:
		bool
			randBallSpeed, randCarSpeed, carsOnGround;

		RandomState(bool randBallSpeed, bool randCarSpeed, bool carsOnGround) :
			randBallSpeed(randBallSpeed), randCarSpeed(randCarSpeed), carsOnGround(carsOnGround) {
			setterType = StateSetterType::Random;
		}

		virtual void ResetArena(Arena* arena);

		std::string DescribeSettings() const override {
			return SettingsText({
				{"random ball speed", randBallSpeed ? 1.f : 0.f},
				{"random car speed", randCarSpeed ? 1.f : 0.f},
				{"cars on ground", carsOnGround ? 1.f : 0.f},
			});
		}
	};
}