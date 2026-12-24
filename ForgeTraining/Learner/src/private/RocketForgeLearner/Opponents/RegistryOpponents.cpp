#include <RocketForgeLearner/Versions/PolicyVersionManager.h>

#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeLearner/Opponents/StaticSelectionKey.h>
#include <RocketForgeLearner/Ratings/SkillReferenceRatings.h>

#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Core/JsonArchive.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>

using namespace nlohmann;
using namespace RocketForge;

namespace {
	using AgentFactory = std::function<std::unique_ptr<Agent>(const std::string&)>;

	// Throws nlohmann::json::type_error when a source field isn't a string.
	std::string MakeEntrySelectionKey(const json& entry) {
		return MakeStaticSelectionKey(
			entry.value("source_agent", std::string()),
			entry.value("source_build", std::string()),
			entry.value("source_stage", std::string()),
			entry.value("source_version_id", std::string())
		);
	}

	// A hand-edited entry whose source fields are not strings has no key, rather than throwing.
	std::optional<std::string> TryMakeEntrySelectionKey(const json& entry) {
		try {
			return MakeEntrySelectionKey(entry);
		} catch (const json::exception&) {
			return std::nullopt;
		}
	}

	std::filesystem::path ResolveRegistryPath(const std::filesystem::path& registryPath, const std::string& storedPath) {
		if (storedPath.empty())
			return {};

		std::filesystem::path path(storedPath);
		if (path.is_relative())
			path = registryPath.parent_path() / path;
		path.make_preferred();
		return path;
	}

	// Builds a version from its source agent and checkpoint; throws std::runtime_error when they don't fit the learner.
	PolicyVersion MakeRegistryVersion(
		const PolicyVersionManager& manager,
		const AgentFactory& agentFactory,
		const NetworkSet& modelsTemplate,
		const std::string& entryNoun,
		const std::string& agentName,
		const std::filesystem::path& modelFolder,
		const json& entry
	) {
		const RLGC::EnvSetConfig& baseEnvSetConfig = manager.baseEnvSetConfig;

		// An entry without a saved setup, such as a hand-written one, plays with its source agent's current setup.
		std::unique_ptr<Agent> sourceAgent;

		try {
			if (agentFactory)
				sourceAgent = agentFactory(agentName);
		} catch (const std::exception& error) {
			throw std::runtime_error(entryNoun + " source agent is not registered: " + agentName + " (" + error.what() + ")");
		}

		if (!sourceAgent)
			throw std::runtime_error(entryNoun + " source agent is not registered: " + agentName);

		if (entry.contains("agent_setup") && !entry["agent_setup"].is_null()) {
			std::optional<AgentSetupSnapshot> savedSetup = AgentSetupSnapshotFromJson(entry["agent_setup"]);
			if (!savedSetup.has_value())
				throw std::runtime_error(entryNoun + " has invalid saved agent_setup metadata");

			if (!savedSetup->agentName.empty() && savedSetup->agentName != agentName) {
				throw std::runtime_error(entryNoun + " agent_setup belongs to " + savedSetup->agentName + ", not " + agentName);
			}

			ApplyAgentSetupSnapshot(*sourceAgent, savedSetup.value());
		}

		if (manager.staticOpponentBallPredictionEngine.has_value())
			sourceAgent->ballPredictionEngineVersion = static_cast<int>(manager.staticOpponentBallPredictionEngine.value());

		const bool usesLearnerCadence = sourceAgent->tickSkip == baseEnvSetConfig.tickSkip;
		const bool usesSlowerWholeMultiple = baseEnvSetConfig.tickSkip > 0 && sourceAgent->tickSkip > baseEnvSetConfig.tickSkip &&
			sourceAgent->tickSkip % baseEnvSetConfig.tickSkip == 0;
		if ((!usesLearnerCadence && !usesSlowerWholeMultiple) || sourceAgent->actionDelay < 0 ||
			sourceAgent->actionDelay >= sourceAgent->tickSkip) {
			throw std::runtime_error(
				entryNoun + " " + agentName + " uses unsupported tickSkip/actionDelay " + std::to_string(sourceAgent->tickSkip) + "/" +
				std::to_string(sourceAgent->actionDelay) + "; the learner uses " + std::to_string(baseEnvSetConfig.tickSkip) + "/" +
				std::to_string(baseEnvSetConfig.actionDelay) + " and supports the learner tick skip or a slower whole multiple"
			);
		}

		const int cadenceRatio = std::max(1, sourceAgent->tickSkip / baseEnvSetConfig.tickSkip);
		const int actionApplyStep = sourceAgent->actionDelay / baseEnvSetConfig.tickSkip;
		const int actionApplyTick = sourceAgent->actionDelay % baseEnvSetConfig.tickSkip;

		if (sourceAgent->gameMode != baseEnvSetConfig.envCreateCfg.mode) {
			throw std::runtime_error(entryNoun + " " + agentName + " uses a different game mode from the learner environment");
		}

		const int learnerMaxTeamSize = std::max(1, baseEnvSetConfig.envCreateCfg.maxTeamSize);

		if (learnerMaxTeamSize > sourceAgent->maxTeamSize) {
			RG_LOG(
				" > " << entryNoun << " " << agentName << " supports team sizes up to " << sourceAgent->maxTeamSize
					  << "; it will only be sampled in compatible arenas (learner maximum: " << learnerMaxTeamSize << ")"
			);
		}

		std::unique_ptr<RLGC::ActionParser> actionParser(sourceAgent->MakeActionParser());
		const int obsSize = sourceAgent->GetObsSize();
		const int numActions = actionParser->GetActionAmount();
		auto loadedModels = sourceAgent->MakeInferenceNetworks(obsSize, numActions, modelsTemplate.Policy().device);
		loadedModels->Load(modelFolder);

		PolicyVersion version = {};
		version.models = std::move(*loadedModels);
		version.inferenceObsSize = obsSize;
		version.inferenceNumActions = numActions;
		version.inferenceDeterministic = sourceAgent->inferenceDeterministic;
		version.inferenceCadenceRatio = cadenceRatio;
		version.inferenceActionApplyStep = actionApplyStep;
		version.inferenceActionApplyTick = actionApplyTick;
		version.inferenceRequiresEarlyAction = actionApplyTick < baseEnvSetConfig.actionDelay;
		version.inferenceAppliesLate = actionApplyTick > baseEnvSetConfig.actionDelay;
		version.inferenceAgent = std::move(sourceAgent);

		return version;
	}
}

void RocketForge::PolicyVersionManager::LoadStaticOpponents(const NetworkSet& modelsTemplate, const AgentFactory& agentFactory) {
	RG_NO_GRAD;

	RG_LOG("PolicyVersionManager::LoadStaticOpponents():");

	const bool loadingSkillReferences = registryListKey == SKILL_REFERENCES_LIST_KEY;
	const std::string entryNoun = loadingSkillReferences ? "Skill reference" : "Static opponent";
	const std::string entryNounLower = loadingSkillReferences ? "skill reference" : "static opponent";

	ClearVersions();

	if (registryPath.empty())
		throw std::runtime_error(entryNoun + " registry path is not set");
	if (!std::filesystem::exists(registryPath))
		throw std::runtime_error(entryNoun + " registry not found: " + registryPath.string());

	std::ifstream fIn(registryPath);
	if (!fIn.good())
		throw std::runtime_error("Failed to open " + entryNounLower + " registry: " + registryPath.string());

	json j = json::parse(fIn, nullptr, false);
	if (j.is_discarded() || !j.is_object())
		throw std::runtime_error("Failed to parse " + entryNounLower + " registry: " + registryPath.string());

	const json entries = j.value(registryListKey, json::array());
	if (!entries.is_array() || entries.empty())
		throw std::runtime_error(entryNoun + " registry contains no entries: " + registryPath.string());

	std::vector<std::string> loadFailures;
	size_t unresolvedCount = 0;

	for (size_t entryIdx = 0; entryIdx < entries.size(); entryIdx++) {
		const json& entry = entries[entryIdx];

		// Names the entry in a failure; its checkpoint path once that has been read.
		std::string entryName = "entry " + std::to_string(entryIdx + 1);
		std::optional<std::string> loadError;

		// A hand-edited entry with a field of the wrong type fails here as well, naming the entry.
		try {
			const std::string checkpointPath = entry.value("checkpoint_path", std::string());
			const std::string sourceAgentName = entry.value("source_agent", std::string());

			// The registry keeps hand-written entries its sync could not resolve on this machine, unfilled and without a checkpoint.
			if (checkpointPath.empty()) {
				RG_LOG(
					" > Skipping unresolved " << entryNounLower << " " << sourceAgentName << " / "
											  << entry.value("source_version_id", std::string()) << ": it has no checkpoint on this machine"
				);
				unresolvedCount++;
				continue;
			}

			const std::filesystem::path configuredPath = ResolveRegistryPath(registryPath, checkpointPath);
			entryName = configuredPath.string();

			const std::filesystem::path modelFolder = CheckpointFolders::ResolveModelFolder(configuredPath);

			if (modelFolder.empty()) {
				loadFailures.push_back(entryName + " - no loadable checkpoint");
				continue;
			}

			PolicyVersion version =
				MakeRegistryVersion(*this, agentFactory, modelsTemplate, entryNoun, sourceAgentName, modelFolder, entry);
			version.label = entry.value("display_name", modelFolder.filename().string());
			version.sourceAgentName = sourceAgentName;
			version.sourceStageName = entry.value("source_stage", std::string());
			version.sourceVersionId = entry.value("source_version_id", std::string());
			version.staticSelectionKey = MakeEntrySelectionKey(entry);
			version.rootFolder = configuredPath;
			version.timesteps = CheckpointFolders::TryParseFolderNumber(modelFolder.filename().string()).value_or(0);

			// A stored reference rating is exact by definition, so it carries no uncertainty.
			// Ratings on an unknown scale stay pending calibration, which never writes back over them.
			std::map<std::string, float> storedRatings = {};
			const std::string ratingSource = registryPath.string() + " (" + version.label + ")";
			if (ReadsStoredMmrScale(entry, ratingSource))
				storedRatings = ReadSkillReferenceRatings(entry.value(SKILL_REFERENCE_RATINGS_KEY, json()), version.label);

			for (const auto& [mode, rating] : storedRatings)
				version.ratings.data[mode] = SkillEstimate{rating, 0.0f};

			if (loadingSkillReferences) {
				for (const std::string& mode : SkillRating::ModeNames()) {
					if (!storedRatings.contains(mode))
						RG_LOG(" > Skill reference " << version.label << " has no " << mode << " rating; it is pending calibration");
				}
			}

			versions.push_back(std::move(version));
		} catch (const std::exception& e) {
			loadError = e.what();
		} catch (...) {
			loadError = "unknown load error";
		}

		if (loadError.has_value())
			loadFailures.push_back(entryName + " - " + loadError.value());
	}

	if (!loadFailures.empty()) {
		std::string message = "Failed to load selected " + entryNounLower + "(s):";
		for (const std::string& failure : loadFailures)
			message += "\n - " + failure;

		ClearVersions();
		throw std::runtime_error(message);
	}

	if (unresolvedCount == entries.size())
		throw std::runtime_error(entryNoun + " registry has no entry that resolves on this machine: " + registryPath.string());

	SortVersions();
	RG_LOG(" > Loaded " << versions.size() << " " << entryNounLower << "(s)");
}

void RocketForge::PolicyVersionManager::WriteSkillReferenceRating(
	const std::filesystem::path& registryPath,
	const std::string& selectionKey,
	const std::string& mode,
	float rating
) {
	json registry;
	{
		std::ifstream fIn(registryPath);
		registry = fIn.good() ? json::parse(fIn, nullptr, false) : json();
	}

	if (!registry.is_object() || !registry.contains(SKILL_REFERENCES_LIST_KEY) || !registry[SKILL_REFERENCES_LIST_KEY].is_array()) {
		RG_LOG("PolicyVersionManager::WriteSkillReferenceRating(): cannot read skill reference registry " << registryPath);
		return;
	}

	for (json& entry : registry[SKILL_REFERENCES_LIST_KEY]) {
		if (!entry.is_object() || TryMakeEntrySelectionKey(entry) != selectionKey)
			continue;

		if (!ReadsStoredMmrScale(entry, registryPath.string()))
			return;

		json& ratings = entry[SKILL_REFERENCE_RATINGS_KEY];
		if (!ratings.is_object())
			ratings = json::object();

		ratings[mode] = rating;

		std::string error;
		if (!WriteFileAtomically(registryPath, registry.dump(DetectJsonIndent(registryPath)), &error))
			RG_LOG("PolicyVersionManager::WriteSkillReferenceRating(): " << error);
		return;
	}

	std::string readableKey = selectionKey;
	std::replace(readableKey.begin(), readableKey.end(), '\n', '/');
	RG_LOG(
		"PolicyVersionManager::WriteSkillReferenceRating(): no skill reference " << readableKey << " in " << registryPath << "; its "
																				 << mode << " rating was not saved"
	);
}
