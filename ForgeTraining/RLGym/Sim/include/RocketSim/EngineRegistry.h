#pragma once

#include <RocketSim/ArenaBackend.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>

namespace RocketSim {

	/**
	 * A physics engine as RocketForge uses one: an identity, and how to make an arena on it.
	 * Register one with RegisterEngine or REGISTER_SIM_ENGINE and every tool can train, benchmark and play on it,
	 * chosen by Agent::trainingEngineVersion as RocketSim v2 and v3 are.
	 */
	struct EngineDefinition {
		/**
		 * Persisted: saved setups, benchmark results and start libraries name the engine by this number, and it feeds the setup hash.
		 * FIRST_CUSTOM_ENGINE_ID or more.
		 */
		int id = 0;

		/** What tools and messages call the engine. */
		std::string displayName;

		/** The engine's own version, recorded with benchmark results. */
		std::string revision;

		/** Leave empty for an engine that can run; otherwise the user-facing reason it can't, which names the fix. */
		std::string unavailableReason;

		/** See EngineInfo::restoresCarStateExactly. */
		bool restoresCarStateExactly = false;

		/** See EngineInfo::supportsExactSnapshot. */
		bool supportsExactSnapshot = false;

		using MakeArena = std::unique_ptr<EngineBackend::ArenaBackend>(
			GameMode mode,
			const ArenaConfig& config,
			float tickRate,
			const uint64_t& arenaTickCount
		);

		/**
		 * Makes one arena, never null. `arenaTickCount` is the owning Arena's tick count, which outlives the backend,
		 * for an engine that keeps a clock of its own.
		 * Worker threads call it at the same time, one call per arena.
		 * Throw std::invalid_argument for a mode, tick rate or ArenaConfig setting the engine can't run, saying which.
		 */
		std::function<MakeArena> createArena;

		/**
		 * Optional. Loads what the engine needs before its first arena; RocketSim::Init calls it, more than once in some programs,
		 * though never from two threads at once.
		 * The folder is RocketForge's collision meshes, for an engine that reads them.
		 * If it throws, the engine becomes unavailable with the exception's message as the reason, and the other engines still load.
		 */
		std::function<void(const std::filesystem::path& collisionMeshesFolder, bool silent)> init;

		/** Optional. Whether init has loaded the engine; unset means it has once init has returned. */
		std::function<bool()> isInitialized;

		/** Optional. Whether the engine has what it needs to run this mode; unset means every mode. */
		std::function<bool(GameMode mode)> canRun;
	};

	/**
	 * Adds an engine to this program.
	 * Call it while the program starts, as REGISTER_SIM_ENGINE does: it isn't safe beside other threads,
	 * and a reference GetEngineInfo or Engines returned earlier is no longer valid after it.
	 * Logs and throws std::runtime_error for an id below FIRST_CUSTOM_ENGINE_ID or one another engine has,
	 * an empty display name, or a definition that can run but has no createArena.
	 */
	void RegisterEngine(EngineDefinition definition);

	namespace EngineBackend {
		/**
		 * Makes `engine`'s arena, as Arena::Create does.
		 * Throws EngineUnavailableError when this build can't run the engine.
		 */
		std::unique_ptr<ArenaBackend> CreateBackend(
			EngineId engine,
			GameMode mode,
			const ArenaConfig& config,
			float tickRate,
			const uint64_t& arenaTickCount
		);

		/** Registers an engine whose arenas are Backend(GameMode, const ArenaConfig&, float tickRate). */
		template <typename Backend>
		bool RegisterBackend(int id, std::string displayName, std::string revision = "") {
			EngineDefinition definition;
			definition.id = id;
			definition.displayName = std::move(displayName);
			definition.revision = std::move(revision);
			definition.createArena = [](GameMode mode, const ArenaConfig& config, float tickRate, const uint64_t&) {
				return std::unique_ptr<ArenaBackend>(std::make_unique<Backend>(mode, config, tickRate));
			};
			RegisterEngine(std::move(definition));

			return true;
		}
	}

}

#define ROCKETSIM_ENGINE_CONCAT_INNER(A, B) A##B
#define ROCKETSIM_ENGINE_CONCAT(A, B) ROCKETSIM_ENGINE_CONCAT_INNER(A, B)

/**
 * Registers the ArenaBackend subclass BACKEND as engine ID, shown as DISPLAY_NAME, when the program starts.
 * BACKEND is constructed as BACKEND(GameMode, const ArenaConfig&, float tickRate).
 * An engine that loads data first, supports only some modes, or reports a revision calls RocketSim::RegisterEngine instead.
 * The registering file must be linked into the executable, which rocketforge_add_sim_engine arranges.
 */
#define REGISTER_SIM_ENGINE(ID, DISPLAY_NAME, BACKEND)                                                                                     \
	namespace {                                                                                                                            \
		[[maybe_unused]] const bool ROCKETSIM_ENGINE_CONCAT(g_rocketSimEngineRegistered_, __LINE__) =                                      \
			::RocketSim::EngineBackend::RegisterBackend<BACKEND>(ID, DISPLAY_NAME);                                                        \
	}
