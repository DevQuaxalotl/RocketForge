#pragma once

#include <RocketSim/ArenaBackend.h>

#include <catsim_ffi.h>

#include <memory>
#include <vector>

namespace SimAdapters {
	/**
	 * Runs catSim (https://github.com/adventure-gpt/catsim-public) as a RocketForge engine.
	 * catSim is written in Rust and has no C++ API, so each arena is one catSim arena reached through the C interface in bindings/.
	 * It needs its own game data, which its dumper writes from the user's copy of the game.
	 */
	class CatSimBackend : public RocketSim::EngineBackend::ArenaBackend {
	public:
		using StepResult = RocketSim::EngineBackend::StepResult;

		/** The id it registers under, which an agent sets as its trainingEngineVersion to train on it. */
		static constexpr int ENGINE_ID = 101;

		static constexpr const char* DISPLAY_NAME = "catSim";

		/**
		 * Throws std::invalid_argument for a mode other than soccar, a tick rate other than 120, custom boost pads,
		 * or broadphase settings, which belong to RocketSim v2.
		 */
		CatSimBackend(RocketSim::GameMode mode, const RocketSim::ArenaConfig& config, float tickRate);

		/**
		 * catSim builds its world once its cars are known, so adding a car rebuilds the arena at a kickoff:
		 * add every car before setting a state.
		 * Throws std::invalid_argument for a car that isn't one of the stock presets, or a sixth car on a team.
		 */
		uint32_t AddCar(RocketSim::Team team, const RocketSim::CarConfig& config) override;
		void Step(int ticks, uint64_t startTick, const RocketSim::CarControls* controls, StepResult& out) override;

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
		/** What RocketForge's CarState holds that a catSim car doesn't, kept per car between steps and setters. */
		struct CarExtras {
			RocketSim::BallHitInfo ballHitInfo;
			bool isOnGround = true;
			bool wasOnGroundDuringStep = true;
			bool groundContactGraceUsed = false;
			int jumpResetBlockTicks = 0;
			uint64_t ticksSinceSet = 0;
			uint64_t ticksInAir = 0;
		};

		/** Makes the catSim arena again with the cars added so far. */
		void Rebuild();

		/** Records what the tick just stepped did: touches, bumps, ground contact and a goal. */
		void RecordTick(uint64_t tick, const CatSimTick& engineTick, StepResult& out);

		const std::vector<CatSimPadState>& PadStates();

		std::unique_ptr<CatSimArena, decltype(&catsim_arena_free)> _arena{nullptr, catsim_arena_free};
		std::vector<CatSimCarSpec> _carSpecs;
		std::vector<CarExtras> _carExtras;
		uint64_t _ballTicksSinceSet = 0;

		/** A goal takes catSim's ball away; this is where it was, one tick on, until the ball is set again. */
		RocketSim::BallState _ballAfterGoal;
		bool _goalScored = false;

		std::vector<CatSimPadState> _padStates;
		bool _padStatesStale = true;

		/** Reused by every step and prediction. */
		std::vector<CatSimControls> _engineControls;
		std::vector<CatSimCarTick> _carTicks;
		std::vector<CatSimBallState> _predicted;
	};
}
