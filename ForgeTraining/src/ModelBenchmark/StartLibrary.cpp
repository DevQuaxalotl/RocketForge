#include "StartLibrary.h"
#include "BenchmarkStartingStates.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <fstream>
#include <stdexcept>

using namespace RocketForgeTraining;
using Json = nlohmann::json;

namespace {
	constexpr int START_LIBRARY_SCHEMA = 1;
	constexpr const char* START_LIBRARY_KIND = "forge-start-library";

	constexpr int JSON_INDENT_WIDTH = 1;
	constexpr char JSON_INDENT_CHAR = '\t';

	Json EncodeStates(const StartLibrary& library) {
		Json states = Json::array();
		for (const RocketForge::PolicyMatchSnapshot& state : library.states)
			states.push_back(ModelBenchmarkInternal::EncodeStartState(state));

		return states;
	}

	// SplitMix64 finalizer, so neighbouring seeds pick unrelated offsets.
	uint64_t MixSeed(uint64_t value) {
		value += 0x9e3779b97f4a7c15ULL;
		value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
		value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
		return value ^ (value >> 31);
	}
}

void RocketForgeTraining::WriteStartLibrary(const std::filesystem::path& path, const StartLibrary& library) {
	const Json json = {
		{"schema", START_LIBRARY_SCHEMA},
		{"kind", START_LIBRARY_KIND},
		{"teamSize", library.teamSize},
		{"engineVersion", library.engineVersion},
		{"minCaptureSeconds", library.minCaptureSeconds},
		{"maxCaptureSeconds", library.maxCaptureSeconds},
		{"seed", library.seed},
		{"sourceModels", library.sourceModels},
		{"states", EncodeStates(library)}
	};

	if (path.has_parent_path())
		std::filesystem::create_directories(path.parent_path());

	std::ofstream out(path);
	out << json.dump(JSON_INDENT_WIDTH, JSON_INDENT_CHAR);
	out.close();
	if (!out)
		throw std::runtime_error("Cannot write start library " + path.string());
}

StartLibrary RocketForgeTraining::ReadStartLibrary(const std::filesystem::path& path) {
	std::ifstream input(path);
	if (!input)
		throw std::runtime_error("Start library not found: " + path.string());

	StartLibrary library;

	try {
		const Json json = Json::parse(input);
		if (json.at("kind") != START_LIBRARY_KIND || json.at("schema") != START_LIBRARY_SCHEMA)
			throw std::runtime_error("not a schema " + std::to_string(START_LIBRARY_SCHEMA) + " start library");

		json.at("teamSize").get_to(library.teamSize);
		json.at("engineVersion").get_to(library.engineVersion);
		json.at("minCaptureSeconds").get_to(library.minCaptureSeconds);
		json.at("maxCaptureSeconds").get_to(library.maxCaptureSeconds);
		json.at("seed").get_to(library.seed);
		json.at("sourceModels").get_to(library.sourceModels);
		for (const Json& state : json.at("states"))
			library.states.push_back(ModelBenchmarkInternal::DecodeStartState(state));
	} catch (const std::exception& error) {
		throw std::runtime_error("Start library " + path.string() + " can't be read: " + error.what());
	}

	if (library.teamSize < 1 || library.teamSize > 3)
		throw std::runtime_error("Start library " + path.string() + " has an unsupported team size " + std::to_string(library.teamSize));

	try {
		RocketSim::EngineFromVersion(library.engineVersion);
	} catch (const std::exception& error) {
		throw std::runtime_error("Start library " + path.string() + " names an unknown engine: " + error.what());
	}

	if (library.states.empty())
		throw std::runtime_error("Start library " + path.string() + " holds no states");

	for (const RocketForge::PolicyMatchSnapshot& state : library.states) {
		if (state.cars.size() != (size_t)library.teamSize * 2)
			throw std::runtime_error("Start library " + path.string() + " has a state whose car count doesn't match its team size");
	}

	return library;
}

void RocketForgeTraining::RequireStartLibraryFits(const StartLibrary& library, RocketSim::EngineId engine, int teamSize) {
	if (library.engineVersion != (int)engine) {
		throw std::runtime_error(
			"The start library was captured in " + RocketSim::EngineDisplayName(library.engineVersion) + ", so it can't start games in " +
			RocketSim::GetEngineInfo(engine).displayName + "."
		);
	}

	if (library.teamSize != teamSize) {
		throw std::runtime_error(
			"The start library holds " + std::to_string(library.teamSize) + "v" + std::to_string(library.teamSize) +
			" states, so it can't start " + std::to_string(teamSize) + "v" + std::to_string(teamSize) + " games."
		);
	}
}

std::vector<RocketForge::PolicyMatchSnapshot> RocketForgeTraining::TakeCapturedStates(
	const std::map<uint64_t, RocketForge::PolicyMatchSnapshot>& capturedByGame,
	int stateCount,
	int gamesPlayed
) {
	if ((int)capturedByGame.size() < stateCount) {
		throw std::runtime_error(
			"only " + std::to_string(capturedByGame.size()) + " of " + std::to_string(gamesPlayed) +
			" games reached their capture time; ask for fewer states or an earlier capture window"
		);
	}

	std::vector<RocketForge::PolicyMatchSnapshot> states;

	for (const auto& [gameId, state] : capturedByGame) {
		if ((int)states.size() == stateCount)
			break;

		states.push_back(state);
	}

	return states;
}

std::string RocketForgeTraining::StartLibraryHash(const StartLibrary& library) {
	// FNV-1a over the encoded text, because std::hash may differ between standard libraries.
	constexpr uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
	constexpr uint64_t FNV_PRIME = 0x100000001b3ULL;

	uint64_t hash = FNV_OFFSET;

	for (const unsigned char byte : EncodeStates(library).dump()) {
		hash ^= byte;
		hash *= FNV_PRIME;
	}

	char text[17] = {};
	std::snprintf(text, sizeof(text), "%016llx", (unsigned long long)hash);
	return text;
}

const RocketForge::PolicyMatchSnapshot& RocketForgeTraining::SelectLibraryStart(
	const StartLibrary& library,
	uint64_t runSeed,
	uint64_t pairIndex
) {
	if (library.states.empty())
		throw std::runtime_error("SelectLibraryStart: the start library holds no states");

	const uint64_t stateCount = library.states.size();
	const uint64_t offset = MixSeed(runSeed) % stateCount;
	return library.states[(offset + pairIndex) % stateCount];
}
