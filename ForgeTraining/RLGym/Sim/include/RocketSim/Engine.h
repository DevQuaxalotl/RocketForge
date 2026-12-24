#pragma once

#include <stdexcept>
#include <string>
#include <vector>

namespace RocketSim {

/**
 * Physics engine behind an arena. The values are the integers saved as engine versions.
 * The named values are the engines RocketForge ships.
 * An engine someone adds (RocketSim/EngineRegistry.h) has an id of FIRST_CUSTOM_ENGINE_ID or more, which has no name here.
 */
enum class EngineId : int {
	V2 = 2,
	V3 = 3
};

/** Ids below this are kept for the engines RocketForge ships. */
inline constexpr int FIRST_CUSTOM_ENGINE_ID = 100;

struct EngineInfo {
	EngineId id;

	/** Such as "RocketSim v2"; what tools and messages call the engine. */
	std::string displayName;

	bool available;

	/** "vendored" for v2; the submodule commit or crate version for v3; whatever an added engine reports. */
	std::string revision;

	/** Empty when available; otherwise a user-facing message that names the fix. */
	std::string unavailableReason;

	/**
	 * Whether setting the state of a car, the ball, a pad or the tiles leaves nothing of what it overwrote, so a saved play resumes exactly.
	 * Arena::CloneInto uses it to set a copy's state again instead of building a new copy.
	 */
	bool restoresCarStateExactly = false;

	/**
	 * Whether an ArenaSnapshot captures and restores this engine's full state without drift,
	 * either through the state setters or through ArenaBackend::Clone.
	 * Goal replay requires this; engines that declare restoresCarStateExactly get it automatically.
	 */
	bool supportsExactSnapshot = false;
};

/** Thrown when work needs an engine this program can't run or doesn't hold. what() says why and names the fix. */
class EngineUnavailableError : public std::runtime_error {
public:
	EngineUnavailableError(EngineId engine, const std::string& reason);

	EngineId engine;
};

/** Every engine this program knows, whether or not this build can run it, in id order. */
const std::vector<EngineInfo>& Engines();

/**
 * Throws for an id no engine in this program has:
 * EngineUnavailableError when the id is in the range for added engines, so it names an engine this program wasn't built with,
 * and std::invalid_argument otherwise.
 */
const EngineInfo& GetEngineInfo(EngineId id);

/** Maps a saved engine version to its id; throws as GetEngineInfo does for a version this program doesn't hold. */
EngineId EngineFromVersion(int version);

/** Throws EngineUnavailableError when `id` isn't available in this build, or as GetEngineInfo does when no engine has it. */
void RequireEngine(EngineId id);

/** Whether `version` could name an engine: one RocketForge ships, or an added engine's id. The engine needn't be in this program. */
constexpr bool IsEngineVersion(int version) {
	return version == static_cast<int>(EngineId::V2) || version == static_cast<int>(EngineId::V3) || version >= FIRST_CUSTOM_ENGINE_ID;
}

/** The display name of the engine saved as `version`, or "simulation engine <version>" for one this program doesn't hold. */
std::string EngineDisplayName(int version);

namespace Testing {
	/** Test-only: makes `id` report unavailable with `reason` for the guard's lifetime. Lets error paths run on a box that has every engine. */
	class ScopedEngineUnavailable {
	public:
		ScopedEngineUnavailable(EngineId id, std::string reason);
		~ScopedEngineUnavailable();

		ScopedEngineUnavailable(const ScopedEngineUnavailable&) = delete;
		ScopedEngineUnavailable& operator=(const ScopedEngineUnavailable&) = delete;

	private:
		EngineId _id;
		bool _previousAvailable;
		std::string _previousReason;
	};
}

}
