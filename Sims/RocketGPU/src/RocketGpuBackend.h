#pragma once

#include <RocketSim/ArenaBackend.h>

#include <rocketgpu/rocketsim_compat.h>

#include <memory>
#include <optional>
#include <vector>

namespace SimAdapters {
	/**
	 * Runs RocketGPU's CPU simulator (https://github.com/thecosmicskye/RocketGPU) as a RocketForge engine.
	 * Each arena is one RocketGPU arena, driven through RocketGPU's RocketSim-style API in rocketgpu/rocketsim_compat.h.
	 * Car states cross in RocketSim v3's conventions, so a state reads and sets as it does on RocketForge's own v3 engine.
	 */
	class RocketGpuBackend : public RocketSim::EngineBackend::ArenaBackend {
	public:
		using StepResult = RocketSim::EngineBackend::StepResult;

		/** The id it registers under, which an agent sets as its trainingEngineVersion to train on it. */
		static constexpr int ENGINE_ID = 100;

		static constexpr const char* DISPLAY_NAME = "RocketGPU (CPU)";

		/**
		 * Throws std::invalid_argument for a mode other than soccar, a tick rate other than 120,
		 * or broadphase settings, which belong to RocketSim v2.
		 */
		RocketGpuBackend(RocketSim::GameMode mode, const RocketSim::ArenaConfig& config, float tickRate);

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
		/** What RocketForge's CarState holds that a RocketGPU car doesn't, kept per car between steps and setters. */
		struct CarExtras {
			RocketSim::BallHitInfo ballHitInfo;

			/**
			 * The engine's tick of the touch it last reported, which tells a new touch from one already seen.
			 * Empty while the engine has reported none, since its first tick is numbered 0.
			 */
			std::optional<uint64_t> engineHitTick;

			bool wasOnGroundDuringStep = true;
			bool groundContactGraceUsed = false;
			int jumpResetBlockTicks = 0;
			uint64_t ticksSinceSet = 0;
		};

		/** Records the touch each car made during the tick just stepped, and whether it stood on the ground. */
		void RecordTick(uint64_t tick, const RocketSim::Vec& ballPosBeforeTick);

		/** Makes the car's next touch the first one RecordTick reports. */
		void ForgetEngineTouch(uint32_t idx);

		const std::vector<rocketgpu::BoostPadState>& PadStates();

		rocketgpu::compat::ArenaConfig _engineConfig;
		std::unique_ptr<rocketgpu::compat::Arena> _arena;

		/** Ball-only; made on the first prediction. */
		std::unique_ptr<rocketgpu::compat::Arena> _predictArena;

		/** Owned by _arena, in add order. */
		std::vector<rocketgpu::compat::Car*> _cars;
		std::vector<CarExtras> _carExtras;
		uint64_t _ballTicksSinceSet = 0;

		/** Filled by the engine's bump callback while a tick runs. */
		std::vector<StepResult::Bump> _tickBumps;

		/** In the engine's own pad order, which each pad's GetPadStateIndex() indexes. */
		std::vector<rocketgpu::BoostPadState> _padStates;
		bool _padStatesStale = true;
	};
}
