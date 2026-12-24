#include <RocketSim/EngineRegistry.h>

#include "Backend/V2Backend.h"

#include <EngineConfig.h>

#if RF_ENGINE_V3_AVAILABLE
#include "Backend/V3Backend.h"
#endif

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <utility>

namespace RocketSim {

namespace {
	EngineDefinition V2Definition() {
		EngineDefinition v2;
		v2.id = static_cast<int>(EngineId::V2);
		v2.displayName = "RocketSim v2";
		v2.revision = "vendored";
		v2.restoresCarStateExactly = true;
		v2.createArena = [](GameMode mode, const ArenaConfig& config, float tickRate, const uint64_t&) {
			return std::unique_ptr<EngineBackend::ArenaBackend>(std::make_unique<EngineBackend::V2Backend>(mode, config, tickRate));
		};
		v2.init = EngineBackend::InitV2;
		v2.isInitialized = [] { return EngineBackend::GetV2Stage() == RocketSimStage::INITIALIZED; };
		v2.canRun = EngineBackend::V2HasCollisionMeshes;

		return v2;
	}

	EngineDefinition V3Definition() {
		EngineDefinition v3;
		v3.id = static_cast<int>(EngineId::V3);
		v3.displayName = "RocketSim v3";
		v3.revision = RF_ENGINE_V3_REVISION;
		v3.supportsExactSnapshot = true;

#if RF_ENGINE_V3_AVAILABLE
		v3.createArena = [](GameMode mode, const ArenaConfig& config, float tickRate, const uint64_t& arenaTickCount) {
			return std::unique_ptr<EngineBackend::ArenaBackend>(
				std::make_unique<EngineBackend::V3Backend>(mode, config, tickRate, arenaTickCount)
			);
		};
		v3.init = EngineBackend::InitV3;
		v3.isInitialized = EngineBackend::V3IsInitialized;
		v3.canRun = EngineBackend::V3HasCollisionMeshes;
#else
		// A build without v3 always says why; the fallback keeps an engine with no createArena from being listed as able to run.
		const std::string reason = RF_ENGINE_V3_REASON;
		v3.unavailableReason = reason.empty() ? "RocketSim v3 isn't in this build" : reason;
#endif

		return v3;
	}

	EngineInfo InfoOf(const EngineDefinition& definition) {
		return {
			.id = static_cast<EngineId>(definition.id),
			.displayName = definition.displayName,
			.available = definition.unavailableReason.empty(),
			.revision = definition.revision,
			.unavailableReason = definition.unavailableReason,
			.restoresCarStateExactly = definition.restoresCarStateExactly,
			.supportsExactSnapshot = definition.supportsExactSnapshot || definition.restoresCarStateExactly,
		};
	}

	struct Registered {
		EngineDefinition definition;

		// Set once init has returned, for an engine that doesn't report its own state.
		bool initRan = false;
	};

	struct Registry {
		// infos[i] describes engines[i]; Engines() hands out the infos, and tests switch their availability.
		std::vector<EngineInfo> infos;
		std::vector<Registered> engines;

		// Keeps the engines in id order, so a list of them reads the same however the program was linked.
		void Add(EngineDefinition definition) {
			const auto isAfter = [&](const EngineInfo& info) { return static_cast<int>(info.id) > definition.id; };
			const std::ptrdiff_t index = std::find_if(infos.begin(), infos.end(), isAfter) - infos.begin();

			infos.insert(infos.begin() + index, InfoOf(definition));
			engines.insert(engines.begin() + index, Registered{std::move(definition)});
		}
	};

	// RocketForge's own engines come first.
	// They sit in a static library, where a registration nothing refers to would be dropped by the linker, so they are added here.
	Registry& GetRegistry() {
		static Registry registry = [] {
			Registry stock;
			stock.Add(V2Definition());
			stock.Add(V3Definition());

			return stock;
		}();

		return registry;
	}

	std::string KnownEngines() {
		std::string known;

		for (const EngineInfo& info : GetRegistry().infos)
			known += (known.empty() ? "" : ", ") + std::to_string(static_cast<int>(info.id)) + " (" + info.displayName + ")";

		return known;
	}

	// Callers on different threads can enter Init at once, and an added engine's init isn't asked to guard itself.
	std::mutex g_initMutex;

	// GetStage reads what Init records about each engine while another thread may be inside Init.
	std::mutex g_loadStateMutex;

	size_t IndexOf(EngineId id) {
		const std::vector<EngineInfo>& infos = GetRegistry().infos;
		const auto found = std::find_if(infos.begin(), infos.end(), [id](const EngineInfo& info) { return info.id == id; });

		if (found != infos.end())
			return static_cast<size_t>(found - infos.begin());

		const std::string number = std::to_string(static_cast<int>(id));

		// A number in the range for added engines names a real engine that this program wasn't built with.
		if (IsEngineVersion(static_cast<int>(id)))
			throw EngineUnavailableError(
				id,
				"Simulation engine " + number + " isn't in this program. It is an engine someone added: " +
					"build its folder (under Sims/, or in the bot's folder) into this checkout, then run again. This program holds " +
					KnownEngines() + "."
			);

		throw std::invalid_argument("No simulation engine has id " + number + "; this program holds " + KnownEngines());
	}
}

EngineUnavailableError::EngineUnavailableError(EngineId engine, const std::string& reason)
	: std::runtime_error(reason), engine(engine) {}

const std::vector<EngineInfo>& Engines() {
	return GetRegistry().infos;
}

const EngineInfo& GetEngineInfo(EngineId id) {
	return GetRegistry().infos[IndexOf(id)];
}

EngineId EngineFromVersion(int version) {
	return GetRegistry().infos[IndexOf(static_cast<EngineId>(version))].id;
}

void RequireEngine(EngineId id) {
	const EngineInfo& info = GetEngineInfo(id);
	if (!info.available)
		throw EngineUnavailableError(id, info.unavailableReason);
}

std::string EngineDisplayName(int version) {
	for (const EngineInfo& info : GetRegistry().infos) {
		if (static_cast<int>(info.id) == version)
			return info.displayName;
	}

	return "simulation engine " + std::to_string(version);
}

void RegisterEngine(EngineDefinition definition) {
	const std::string& name = definition.displayName;

	if (name.empty())
		RS_ERR_CLOSE("Simulation engine " << definition.id << " needs a display name");

	if (definition.id < FIRST_CUSTOM_ENGINE_ID)
		RS_ERR_CLOSE(
			"Simulation engine \"" << name << "\" needs an id of " << FIRST_CUSTOM_ENGINE_ID
								   << " or more; lower ids are kept for the engines RocketForge ships"
		);

	if (definition.unavailableReason.empty() && !definition.createArena)
		RS_ERR_CLOSE("Simulation engine \"" << name << "\" needs a createArena function");

	for (const EngineInfo& info : GetRegistry().infos) {
		if (static_cast<int>(info.id) == definition.id)
			RS_ERR_CLOSE(
				"Simulation engines \"" << info.displayName << "\" and \"" << name << "\" both use id " << definition.id
										<< "; ids must be unique"
			);
	}

	GetRegistry().Add(std::move(definition));
}

void Init(std::filesystem::path collisionMeshesFolder, bool silent) {
	const std::lock_guard<std::mutex> initLock(g_initMutex);
	Registry& registry = GetRegistry();

	for (size_t i = 0; i < registry.engines.size(); i++) {
		Registered& engine = registry.engines[i];
		const bool isAdded = engine.definition.id >= FIRST_CUSTOM_ENGINE_ID;

		if (engine.definition.init && engine.definition.unavailableReason.empty()) {
			try {
				engine.definition.init(collisionMeshesFolder, silent);
			} catch (const std::exception& error) {
				// RocketForge's own engines fail the run, as they always have.
				// An added engine that can't load only becomes unable to run, so work on the other engines goes on.
				if (!isAdded)
					throw;

				if (!silent)
					RS_WARN("Simulation engine \"" << engine.definition.displayName << "\" couldn't load: " << error.what());

				const std::lock_guard<std::mutex> stateLock(g_loadStateMutex);
				engine.definition.unavailableReason = error.what();
				registry.infos[i].available = false;
				registry.infos[i].unavailableReason = error.what();
			}
		}

		const std::lock_guard<std::mutex> stateLock(g_loadStateMutex);
		engine.initRan = true;
	}
}

RocketSimStage GetStage() {
	// v2 is the engine every build has, and the only one that reports INITIALIZING while it loads.
	const RocketSimStage v2Stage = EngineBackend::GetV2Stage();
	if (v2Stage != RocketSimStage::INITIALIZED)
		return v2Stage;

	const auto loaded = [](const Registered& engine) {
		{
			const std::lock_guard<std::mutex> stateLock(g_loadStateMutex);

			if (!engine.definition.unavailableReason.empty())
				return true;

			if (!engine.definition.isInitialized)
				return engine.initRan;
		}

		return engine.definition.isInitialized();
	};
	const std::vector<Registered>& engines = GetRegistry().engines;

	return std::all_of(engines.begin(), engines.end(), loaded) ? RocketSimStage::INITIALIZED : RocketSimStage::UNINITIALIZED;
}

bool HasCollisionMeshes(EngineId engine, GameMode gameMode) {
	const size_t index = IndexOf(engine);
	const EngineDefinition& definition = GetRegistry().engines[index].definition;

	if (!GetRegistry().infos[index].available)
		return false;

	return definition.canRun ? definition.canRun(gameMode) : true;
}

std::unique_ptr<EngineBackend::ArenaBackend> EngineBackend::CreateBackend(
	EngineId engine,
	GameMode mode,
	const ArenaConfig& config,
	float tickRate,
	const uint64_t& arenaTickCount
) {
	RequireEngine(engine);

	std::unique_ptr<ArenaBackend> backend =
		GetRegistry().engines[IndexOf(engine)].definition.createArena(mode, config, tickRate, arenaTickCount);
	if (!backend)
		throw std::runtime_error(GetEngineInfo(engine).displayName + " returned no arena; its createArena must return one or throw");

	return backend;
}

Testing::ScopedEngineUnavailable::ScopedEngineUnavailable(EngineId id, std::string reason) : _id(id) {
	EngineInfo& info = GetRegistry().infos[IndexOf(id)];
	_previousAvailable = info.available;
	_previousReason = std::move(info.unavailableReason);

	info.available = false;
	info.unavailableReason = std::move(reason);
}

Testing::ScopedEngineUnavailable::~ScopedEngineUnavailable() {
	EngineInfo& info = GetRegistry().infos[IndexOf(_id)];
	info.available = _previousAvailable;
	info.unavailableReason = std::move(_previousReason);
}

}
