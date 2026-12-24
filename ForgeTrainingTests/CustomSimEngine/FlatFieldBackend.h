#pragma once

#include <RocketSim/EngineRegistry.h>

#include <vector>

namespace ForgeTests {
	/**
	 * A working simulation engine, written as someone adding their own simulator would write it.
	 * The field is a plain box with two goal mouths: the ball bounces off the floor, walls and ceiling,
	 * cars drive on the floor and push the ball, and the standard soccar boost pads, kickoffs and goals work.
	 * Its physics are far simpler than Rocket League's; it shows what RocketForge asks of an engine, not how to simulate the game.
	 * Cars never jump and are never demolished, so it trains but doesn't pass the engine tests that need those (SimConformance).
	 */
	class FlatFieldBackend : public RocketSim::EngineBackend::ArenaBackend {
	public:
		/**
		 * The id it registers under, which an agent sets as its trainingEngineVersion to train on it.
		 * It is in the range kept for RocketForge, so it can't collide with a user's own engine.
		 */
		static constexpr int ENGINE_ID = 901;

		static constexpr const char* DISPLAY_NAME = "Flat field (test engine)";

		/** Throws std::invalid_argument for a mode other than soccar, or for custom boost pads. */
		FlatFieldBackend(RocketSim::GameMode mode, const RocketSim::ArenaConfig& config, float tickRate);

		uint32_t AddCar(RocketSim::Team team, const RocketSim::CarConfig& config) override;
		void Step(int ticks, uint64_t startTick, const RocketSim::CarControls* controls, RocketSim::EngineBackend::StepResult& out)
			override;

		RocketSim::CarState GetCarState(uint32_t idx) override;
		void SetCarState(uint32_t idx, const RocketSim::CarState& state) override;
		void ResetCarStepContact(uint32_t idx) override;

		RocketSim::BallState GetBallState() override;
		void SetBallState(const RocketSim::BallState& state) override;

		uint32_t NumPads() override;
		RocketSim::BoostPadConfig GetPadConfig(uint32_t idx) override;
		BoostPadStateRaw GetPadState(uint32_t idx) override;
		void GetPadTimers(RocketSim::BoostPadTimers* out) override;
		void SetPadState(uint32_t idx, const BoostPadStateRaw& state) override;

		void ResetToRandomKickoff(int seed) override;
		bool IsBallScored() override;
		int PredictBall(const RocketSim::BallState& start, int numTicks, RocketSim::BallState* out) override;

	private:
		struct CarBody {
			RocketSim::Team team;
			RocketSim::CarState state;
		};

		struct Pad {
			RocketSim::BoostPadConfig config;
			BoostPadStateRaw state;
		};

		void StepCar(CarBody& car, const RocketSim::CarControls& controls) const;
		void StepBall();
		void TouchBall(CarBody& car, uint64_t tick, const RocketSim::Vec& ballAtTickStart);
		void StepPads();
		void FindBumps(RocketSim::EngineBackend::StepResult& out);

		float _tickTime;
		std::vector<CarBody> _cars;
		RocketSim::BallState _ball;
		std::vector<Pad> _pads;
	};
}
