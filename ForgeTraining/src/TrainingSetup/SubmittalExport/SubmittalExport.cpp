#include "SubmittalExport.h"
#include "SubmittalExportInternal.h"

#include "AgentModelPaths.h"
#include "Storage/BuildStorage.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeInference/Agents/AgentModelConfig.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <RocketForgeInference/Core/SaveFormat.h>
#include <RocketForgeInference/Networks/ModelNames.h>
#include <RocketSim/Arena.h>

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <system_error>

namespace fs = std::filesystem;

namespace RocketForgeTraining
{
	using namespace SubmittalExportInternal;

	namespace
	{
		constexpr const char* BOB_DOCKERFILE_RELATIVE_PATH = "ForgeTraining/templates/submittal/cpp.Dockerfile";
		constexpr const char* AGENT_SETUP_FILE_NAME = "agent_setup.json";

		// Applies the segment's saved setup to `agent`;
		// segments saved without one keep the agent's network but play on their recorded engine, at the timing they trained at.
		void ApplySegmentAgentSetup(Agent& agent, const BuildStorage& storage, const TrainingSegmentMetadata& segment)
		{
			const fs::path setupPath = storage.SegmentRoot(segment.folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME;
			const std::optional<RocketForge::TrainingSetupSnapshot> saved = RocketForge::LoadExistingTrainingSetupSnapshot(setupPath);
			RocketForge::ApplyAgentSetupSnapshot(
				agent,
				RocketForge::ResolvePlayingAgentSetup(saved, RocketForge::CaptureAgentSetupSnapshot(agent))
			);
		}

		fs::path FindCheckpointModel(const fs::path& checkpointRoot, const std::string& fileName)
		{
			const std::string expected = ToLower(fileName);

			for (const fs::directory_entry& entry : fs::directory_iterator(checkpointRoot)) {
				if (entry.is_regular_file() && ToLower(entry.path().filename().string()) == expected)
					return entry.path();
			}

			return {};
		}
	}

	std::string MakeSubmittalExportFolderName(const std::string& botName)
	{
		return BuildStorage::SanitizeFolderPart(botName) + "_Submittal";
	}

	std::string MakeSubmittalExportFolderName(const std::string& agentName, const std::string& buildName, const std::string& versionId)
	{
		std::string name = agentName;
		if (!buildName.empty())
			name += "_" + buildName;
		if (!versionId.empty())
			name += "_" + versionId;

		return BuildStorage::SanitizeFolderPart(name) + "_Submittal";
	}

	std::string MakeSubmittalAgentId(const std::string& botName)
	{
		return MakeGeneratedAgentId(botName);
	}

	SubmittalBotMetadata GetDefaultSubmittalBotMetadata(
		const std::string& agentName,
		const std::string& buildName,
		const std::string& versionId)
	{
		if (agentName.empty() || buildName.empty() || versionId.empty())
			throw std::runtime_error("Agent, build, and segment are required for submittal export.");

		std::unique_ptr<Agent> agent = AgentRegistry::Create(agentName);
		if (!agent)
			throw std::runtime_error("Unable to create agent '" + agentName + "'.");

		const fs::path modelsRoot = ResolveAgentModelsFolder(agent.get());
		BuildStorage storage(modelsRoot, buildName);
		const std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(versionId);
		if (!segment.has_value())
			throw std::runtime_error("Unable to find segment '" + versionId + "' in build '" + buildName + "'.");

		const std::set<int64_t> checkpoints =
			RocketForge::CheckpointFolders::FindCheckpointDirs(storage.SegmentCheckpointsRoot(segment->folderName));
		if (checkpoints.empty())
			throw std::runtime_error("The selected segment has no full checkpoints to export.");

		const uint64_t latestTimesteps = static_cast<uint64_t>(*checkpoints.rbegin());

		ApplySegmentAgentSetup(*agent, storage, segment.value());

		const std::string defaultProjectName = MakeProjectName(
			agent->agentName.empty() ? agentName : agent->agentName,
			buildName,
			versionId,
			latestTimesteps);

		return ReadSubmittalBotMetadata(modelsRoot.parent_path() / "rlbot" / "bot.toml", defaultProjectName);
	}

	static SubmittalExportResult ExportVersionForSubmittalImpl(
		const std::string& agentName,
		const std::string& buildName,
		const std::string& versionId,
		const fs::path& outputParent,
		const SubmittalBotMetadata* requestedMetadata,
		bool useGPU,
		bool overwrite)
	{
		if (agentName.empty() || buildName.empty() || versionId.empty())
			throw std::runtime_error("Agent, build, and segment are required for submittal export.");
		if (outputParent.empty())
			throw std::runtime_error("Choose an output folder for the submittal export.");

		const fs::path absoluteOutputParent = fs::absolute(outputParent).lexically_normal();

		std::unique_ptr<Agent> agent = AgentRegistry::Create(agentName);
		if (!agent)
			throw std::runtime_error("Unable to create agent '" + agentName + "'.");

		const fs::path modelsRoot = ResolveAgentModelsFolder(agent.get());
		BuildStorage storage(modelsRoot, buildName);
		const std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(versionId);
		if (!segment.has_value())
			throw std::runtime_error("Unable to find segment '" + versionId + "' in build '" + buildName + "'.");

		const fs::path checkpointsRoot = storage.SegmentCheckpointsRoot(segment->folderName);
		const std::set<int64_t> checkpoints = RocketForge::CheckpointFolders::FindCheckpointDirs(checkpointsRoot);
		if (checkpoints.empty())
			throw std::runtime_error("The selected segment has no full checkpoints to export.");

		const uint64_t latestTimesteps = static_cast<uint64_t>(*checkpoints.rbegin());
		const fs::path checkpointRoot = checkpointsRoot / std::to_string(latestTimesteps);

		ApplySegmentAgentSetup(*agent, storage, segment.value());

		RequirePackagedEngines(*agent);

		const bool packageNeedsV3 = PackageNeedsV3(*agent);
		if (packageNeedsV3)
			RequireV3PackageTools();

		fs::create_directories(absoluteOutputParent);
		if (!fs::is_directory(absoluteOutputParent))
			throw std::runtime_error("Submittal output is not a directory: " + absoluteOutputParent.string());

		const fs::path policyPath = FindCheckpointModel(checkpointRoot, RocketForge::POLICY_FILE_NAME);
		const fs::path sharedHeadPath = FindCheckpointModel(checkpointRoot, "SHARED_HEAD.lt");
		if (policyPath.empty())
			throw std::runtime_error("The latest checkpoint must contain POLICY.lt for Bob export: " + checkpointRoot.string());
		if (!agent->sharedHead.IsValid() && !sharedHeadPath.empty())
			throw std::runtime_error("Checkpoint architecture mismatch: unexpected SHARED_HEAD.lt in " + checkpointRoot.string());
		if (agent->sharedHead.IsValid() && sharedHeadPath.empty())
			throw std::runtime_error(
				"The saved agent setup uses a shared head, but the latest checkpoint does not contain "
				"SHARED_HEAD.lt for Bob export: " + checkpointRoot.string());

		const std::string defaultProjectName = MakeProjectName(
			agent->agentName.empty() ? agentName : agent->agentName,
			buildName,
			versionId,
			latestTimesteps);

		const fs::path sourceRLBotRoot = modelsRoot.parent_path() / "rlbot";
		SubmittalBotMetadata metadata = requestedMetadata
			? *requestedMetadata
			: ReadSubmittalBotMetadata(sourceRLBotRoot / "bot.toml", defaultProjectName);
		metadata.useGPU = useGPU;
		metadata.useShadowArena = agent->useShadowArena;

		metadata.name = Trim(metadata.name);
		metadata.agentId = Trim(metadata.agentId);
		if (metadata.name.empty())
			throw std::runtime_error("Bot name is required for submittal export.");
		if (metadata.agentId.empty())
			metadata.agentId = MakeGeneratedAgentId(metadata.name);

		const std::string projectName = metadata.name;
		const std::string folderName = requestedMetadata
			? MakeSubmittalExportFolderName(projectName)
			: MakeSubmittalExportFolderName(agentName, buildName, versionId);
		const fs::path packageRoot = absoluteOutputParent / folderName;
		if (fs::exists(packageRoot) && !overwrite)
			throw std::runtime_error("Submittal export already exists: " + packageRoot.string());

		const fs::path temporaryRoot = MakeScratchRoot(absoluteOutputParent, ".rfe-");

		try {
			fs::create_directories(temporaryRoot);

			const fs::path projectRoot = fs::path(PROJECT_ROOT);
			const fs::path botSourceRoot = ResolveBotSourceRoot(agentName, modelsRoot);
			const fs::path copiedBotRoot = temporaryRoot / "Bots" / botSourceRoot.filename();

			// The packaged setup names the critic's encoder too, so the package holds it even though it ships no critic weights.
			std::set<std::string> encoderNames;

			for (const RocketForge::PartialModelConfig* network : {&agent->sharedHead, &agent->policy, &agent->critic})
				if (network->customEncoder)
					encoderNames.insert(network->customEncoder->name);

			const BotSourceExport botSourceExport =
				ResolveBotSourceExport(botSourceRoot, agentName, agent->ObsBuilderName(), agent->actionParserName, encoderNames);

			CopyExplicitFiles(botSourceRoot, copiedBotRoot, botSourceExport.botFiles);
			WriteTextFile(temporaryRoot / "Bots" / "ExportedRuntimeRegistration.cpp", botSourceExport.registrationSource);
			WriteTextFile(temporaryRoot / "Bots" / "CMakeLists.txt", MakeBotsCMake(botSourceRoot.filename(), botSourceExport.botFiles));

			CopyMinimalRLGym(projectRoot, temporaryRoot / "ForgeTraining" / "RLGym", botSourceExport.rlgymFiles);
			if (packageNeedsV3)
				CopyRocketSimV3(projectRoot, temporaryRoot);
			CopyMinimalInference(projectRoot, temporaryRoot / "ForgeTraining");
			CopyMinimalRLBot(projectRoot, temporaryRoot / "RocketForgeRLBot");
			const fs::path collisionMeshes = RocketSim::CollisionMeshesRelativePath();
			CopyRuntimeAssetTree(projectRoot / collisionMeshes, temporaryRoot / collisionMeshes);
			WriteTextFile(
				temporaryRoot / "cpp.Dockerfile",
				NormalizeLineEndingsToLf(ReadTextFile(projectRoot / BOB_DOCKERFILE_RELATIVE_PATH)));

			const fs::path templates = projectRoot / "ForgeTraining/templates/submittal";

			for (const fs::path& relative : {
				fs::path("scripts/build_bob.py"), fs::path("cmake/ReadDevice.cmake"),
				fs::path("cmake/PortableTorch.cmake"), fs::path("README.md"),
				fs::path("build-support/libtorch/README.md"), fs::path(".gitignore") }) {
				WriteTextFile(temporaryRoot / relative, NormalizeLineEndingsToLf(ReadTextFile(templates / relative)));
			}

			const fs::path rlbotRoot = temporaryRoot / "rlbot";
			WriteTextFile(rlbotRoot / "device.txt", metadata.useGPU ? "gpu\n" : "cpu\n");
			const bool hasLoadout = CopySelectedRLBotMetadata(sourceRLBotRoot, rlbotRoot);
			CopyFile(policyPath, rlbotRoot / RocketForge::POLICY_FILE_NAME);
			if (agent->sharedHead.IsValid())
				CopyFile(sharedHeadPath, rlbotRoot / "SHARED_HEAD.lt");

			// Resolve the shared head and policy configs here, because the package omits the critic,
			// whose config can change how their defaults resolve.
			agent->sharedHead = RocketForge::ResolveModelConfig(*agent, agent->sharedHead);
			agent->policy = RocketForge::ResolveModelConfig(*agent, agent->policy);

			RocketForge::AgentSetupSnapshot runtimeSetup = RocketForge::CaptureAgentSetupSnapshot(*agent);
			if (runtimeSetup.agentName.empty())
				runtimeSetup.agentName = agentName;

			WriteTextFile(rlbotRoot / AGENT_SETUP_FILE_NAME, MakeRuntimeAgentSetupJson(runtimeSetup).dump(4));
			RocketForge::WriteSaveFormatMarker(rlbotRoot);
			WriteTextFile(rlbotRoot / "bot.toml", MakePortableBotToml(sourceRLBotRoot / "bot.toml", metadata, hasLoadout));

			WriteTextFile(temporaryRoot / "CMakeLists.txt", MakeRootCMake(agentName, projectName, packageNeedsV3));
			WriteTextFile(temporaryRoot / "bob.toml", MakeBobToml(projectName));
			WriteTextFile(
				temporaryRoot / ".dockerignore",
				".git\n.vs\nbob_build\nbuild-*\n!build-support/\n!build-support/**\nout\n**/Models\n**/*.exe\n**/*.dll\n");

			CommitPackage(temporaryRoot, packageRoot, overwrite);
		} catch (...) {
			std::error_code cleanupError;
			fs::remove_all(temporaryRoot, cleanupError);
			throw;
		}

		return SubmittalExportResult{ packageRoot, projectName, latestTimesteps };
	}

	SubmittalExportResult ExportVersionForSubmittal(
		const std::string& agentName,
		const std::string& buildName,
		const std::string& versionId,
		const fs::path& outputParent,
		bool useGPU,
		bool overwrite)
	{
		return ExportVersionForSubmittalImpl(agentName, buildName, versionId, outputParent, nullptr, useGPU, overwrite);
	}

	SubmittalExportResult ExportVersionForSubmittal(
		const std::string& agentName,
		const std::string& buildName,
		const std::string& versionId,
		const fs::path& outputParent,
		const SubmittalBotMetadata& metadata,
		bool overwrite)
	{
		return ExportVersionForSubmittalImpl(agentName, buildName, versionId, outputParent, &metadata, metadata.useGPU, overwrite);
	}

	namespace {
		struct ResolvedMultiModeSegment {
			std::string modelId;
			ExportSegmentRef ref;
			TrainingSegmentMetadata metadata;
			uint64_t latestTimesteps = 0;
			fs::path policyPath;
			fs::path sharedHeadPath;
			std::unique_ptr<Agent> agent;
		};

		std::string MakeUniqueModelId(const ExportSegmentRef& ref, std::set<std::string>& usedIds) {
			const std::string base = BuildStorage::SanitizeFolderPart(ref.buildName + "_" + ref.versionId);
			std::string candidate = base;
			int suffix = 2;

			while (!usedIds.insert(candidate).second)
				candidate = base + "_" + std::to_string(suffix++);

			return candidate;
		}

		void ValidateRouteAgainstAgent(const MultiModeExportRoute& route, const Agent& agent) {
			if (route.ownTeamSize < 0 || route.otherTeamSize < 0)
				throw std::runtime_error("Multi-mode route team sizes must be non-negative.");

			const int requiredMax = std::max(route.ownTeamSize, route.otherTeamSize);

			if (requiredMax > 0 && requiredMax > agent.maxTeamSize) {
				const RocketForge::RLBotTeamSizePattern pattern{route.ownTeamSize, route.otherTeamSize};
				throw std::runtime_error(
					"Route " + pattern.Format() + " targets " + route.segment.buildName + "/" + route.segment.versionId +
					", whose saved max_team_size is " + std::to_string(agent.maxTeamSize) + "."
				);
			}
		}

		std::vector<ResolvedMultiModeSegment> ResolveMultiModeSubmittalSegments(
			const std::string& agentName,
			const fs::path& modelsRoot,
			const MultiModeExportSpec& spec,
			std::map<std::pair<std::string, std::string>, std::string>& segmentToModelId
		) {
			if (spec.defaultSegment.IsEmpty())
				throw std::runtime_error("Choose a default segment for multi-mode submittal export.");

			std::vector<ExportSegmentRef> orderedRefs;
			auto addRef = [&](const ExportSegmentRef& ref) {
				if (ref.IsEmpty())
					throw std::runtime_error("Every multi-mode route must select a build and segment.");

				const std::pair<std::string, std::string> key{ref.buildName, ref.versionId};
				if (segmentToModelId.find(key) != segmentToModelId.end())
					return;

				orderedRefs.push_back(ref);
				segmentToModelId[key] = {};
			};

			addRef(spec.defaultSegment);
			for (const MultiModeExportRoute& route : spec.routes)
				addRef(route.segment);

			std::set<std::string> usedIds;
			std::vector<ResolvedMultiModeSegment> resolved;
			resolved.reserve(orderedRefs.size());

			for (const ExportSegmentRef& ref : orderedRefs) {
				std::unique_ptr<Agent> agent = AgentRegistry::Create(agentName);
				if (!agent)
					throw std::runtime_error("Unable to create agent '" + agentName + "'.");

				BuildStorage storage(modelsRoot, ref.buildName);
				const std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(ref.versionId);
				if (!segment.has_value())
					throw std::runtime_error("Unable to find segment '" + ref.versionId + "' in build '" + ref.buildName + "'.");

				const fs::path checkpointsRoot = storage.SegmentCheckpointsRoot(segment->folderName);
				const std::set<int64_t> checkpoints = RocketForge::CheckpointFolders::FindCheckpointDirs(checkpointsRoot);

				if (checkpoints.empty()) {
					throw std::runtime_error("Segment '" + ref.buildName + "/" + ref.versionId + "' has no full checkpoints to export.");
				}

				const uint64_t latestTimesteps = static_cast<uint64_t>(*checkpoints.rbegin());
				const fs::path checkpointRoot = checkpointsRoot / std::to_string(latestTimesteps);

				ApplySegmentAgentSetup(*agent, storage, segment.value());
				RequirePackagedEngines(*agent);

				const fs::path policyPath = FindCheckpointModel(checkpointRoot, RocketForge::POLICY_FILE_NAME);
				const fs::path sharedHeadPath = FindCheckpointModel(checkpointRoot, "SHARED_HEAD.lt");
				if (policyPath.empty())
					throw std::runtime_error("The latest checkpoint must contain POLICY.lt for Bob export: " + checkpointRoot.string());
				if (!agent->sharedHead.IsValid() && !sharedHeadPath.empty())
					throw std::runtime_error("Checkpoint architecture mismatch: unexpected SHARED_HEAD.lt in " + checkpointRoot.string());

				if (agent->sharedHead.IsValid() && sharedHeadPath.empty()) {
					throw std::runtime_error(
						"The saved agent setup uses a shared head, but the latest checkpoint does not contain "
						"SHARED_HEAD.lt for Bob export: " +
						checkpointRoot.string()
					);
				}

				const std::string modelId = MakeUniqueModelId(ref, usedIds);
				segmentToModelId[{ref.buildName, ref.versionId}] = modelId;

				ResolvedMultiModeSegment item = {};
				item.modelId = modelId;
				item.ref = ref;
				item.metadata = segment.value();
				item.latestTimesteps = latestTimesteps;
				item.policyPath = policyPath;
				item.sharedHeadPath = sharedHeadPath;
				item.agent = std::move(agent);
				resolved.push_back(std::move(item));
			}

			for (const MultiModeExportRoute& route : spec.routes) {
				const std::string& modelId = segmentToModelId.at({route.segment.buildName, route.segment.versionId});

				for (const ResolvedMultiModeSegment& item : resolved) {
					if (item.modelId == modelId) {
						ValidateRouteAgainstAgent(route, *item.agent);
						break;
					}
				}
			}

			return resolved;
		}
	}

	SubmittalBotMetadata GetDefaultMultiModeSubmittalBotMetadata(const std::string& agentName, const MultiModeExportSpec& /*spec*/) {
		if (agentName.empty())
			throw std::runtime_error("Agent is required for multi-mode submittal export.");

		std::unique_ptr<Agent> agent = AgentRegistry::Create(agentName);
		if (!agent)
			throw std::runtime_error("Unable to create agent '" + agentName + "'.");

		const fs::path modelsRoot = ResolveAgentModelsFolder(agent.get());
		const std::string displayAgent = agent->agentName.empty() ? agentName : agent->agentName;
		const std::string defaultProjectName = displayAgent + " Multi-Mode";

		return ReadSubmittalBotMetadata(modelsRoot.parent_path() / "rlbot" / "bot.toml", defaultProjectName);
	}

	static SubmittalExportResult ExportMultiModeForSubmittalImpl(
		const std::string& agentName,
		const MultiModeExportSpec& spec,
		const fs::path& outputParent,
		const SubmittalBotMetadata* requestedMetadata,
		bool useGPU,
		bool overwrite
	) {
		if (agentName.empty())
			throw std::runtime_error("Agent is required for multi-mode submittal export.");
		if (outputParent.empty())
			throw std::runtime_error("Choose an output folder for the submittal export.");

		const fs::path absoluteOutputParent = fs::absolute(outputParent).lexically_normal();

		std::unique_ptr<Agent> baseAgent = AgentRegistry::Create(agentName);
		if (!baseAgent)
			throw std::runtime_error("Unable to create agent '" + agentName + "'.");

		const fs::path modelsRoot = ResolveAgentModelsFolder(baseAgent.get());
		std::map<std::pair<std::string, std::string>, std::string> segmentToModelId;
		std::vector<ResolvedMultiModeSegment> resolvedSegments =
			ResolveMultiModeSubmittalSegments(agentName, modelsRoot, spec, segmentToModelId);

		bool packageNeedsV3 = false;
		std::set<std::string> obsBuilderNames;
		std::set<std::string> actionParserNames;
		std::set<std::string> encoderNames;
		uint64_t maxTimesteps = 0;

		for (const ResolvedMultiModeSegment& item : resolvedSegments) {
			packageNeedsV3 = packageNeedsV3 || PackageNeedsV3(*item.agent);
			obsBuilderNames.insert(item.agent->ObsBuilderName());
			actionParserNames.insert(item.agent->actionParserName);

			for (const RocketForge::PartialModelConfig* network : {&item.agent->sharedHead, &item.agent->policy, &item.agent->critic}) {
				if (network->customEncoder)
					encoderNames.insert(network->customEncoder->name);
			}

			maxTimesteps = std::max(maxTimesteps, item.latestTimesteps);
		}

		if (packageNeedsV3)
			RequireV3PackageTools();

		fs::create_directories(absoluteOutputParent);
		if (!fs::is_directory(absoluteOutputParent))
			throw std::runtime_error("Submittal output is not a directory: " + absoluteOutputParent.string());

		const std::string displayAgent = baseAgent->agentName.empty() ? agentName : baseAgent->agentName;
		const std::string defaultProjectName = displayAgent + " Multi-Mode";

		const fs::path sourceRLBotRoot = modelsRoot.parent_path() / "rlbot";
		SubmittalBotMetadata metadata =
			requestedMetadata ? *requestedMetadata : ReadSubmittalBotMetadata(sourceRLBotRoot / "bot.toml", defaultProjectName);
		metadata.useGPU = useGPU;
		metadata.useShadowArena = std::any_of(resolvedSegments.begin(), resolvedSegments.end(), [](const ResolvedMultiModeSegment& item) {
			return item.agent->useShadowArena;
		});

		metadata.name = Trim(metadata.name);
		metadata.agentId = Trim(metadata.agentId);
		if (metadata.name.empty())
			throw std::runtime_error("Bot name is required for submittal export.");
		if (metadata.agentId.empty())
			metadata.agentId = MakeGeneratedAgentId(metadata.name);

		const std::string projectName = metadata.name;
		const std::string folderName = MakeSubmittalExportFolderName(projectName);
		const fs::path packageRoot = absoluteOutputParent / folderName;
		if (fs::exists(packageRoot) && !overwrite)
			throw std::runtime_error("Submittal export already exists: " + packageRoot.string());

		const fs::path temporaryRoot = MakeScratchRoot(absoluteOutputParent, ".rfe-");

		try {
			fs::create_directories(temporaryRoot);

			const fs::path projectRoot = fs::path(PROJECT_ROOT);
			const fs::path botSourceRoot = ResolveBotSourceRoot(agentName, modelsRoot);
			const fs::path copiedBotRoot = temporaryRoot / "Bots" / botSourceRoot.filename();

			const BotSourceExport botSourceExport =
				ResolveBotSourceExport(botSourceRoot, agentName, obsBuilderNames, actionParserNames, encoderNames);

			CopyExplicitFiles(botSourceRoot, copiedBotRoot, botSourceExport.botFiles);
			WriteTextFile(temporaryRoot / "Bots" / "ExportedRuntimeRegistration.cpp", botSourceExport.registrationSource);
			WriteTextFile(temporaryRoot / "Bots" / "CMakeLists.txt", MakeBotsCMake(botSourceRoot.filename(), botSourceExport.botFiles));

			CopyMinimalRLGym(projectRoot, temporaryRoot / "ForgeTraining" / "RLGym", botSourceExport.rlgymFiles);
			if (packageNeedsV3)
				CopyRocketSimV3(projectRoot, temporaryRoot);
			CopyMinimalInference(projectRoot, temporaryRoot / "ForgeTraining");
			CopyMinimalRLBot(projectRoot, temporaryRoot / "RocketForgeRLBot");
			const fs::path collisionMeshes = RocketSim::CollisionMeshesRelativePath();
			CopyRuntimeAssetTree(projectRoot / collisionMeshes, temporaryRoot / collisionMeshes);
			WriteTextFile(
				temporaryRoot / "cpp.Dockerfile",
				NormalizeLineEndingsToLf(ReadTextFile(projectRoot / BOB_DOCKERFILE_RELATIVE_PATH))
			);

			const fs::path templates = projectRoot / "ForgeTraining/templates/submittal";
			for (const fs::path& relative :
				 {fs::path("scripts/build_bob.py"),
				  fs::path("cmake/ReadDevice.cmake"),
				  fs::path("cmake/PortableTorch.cmake"),
				  fs::path("README.md"),
				  fs::path("build-support/libtorch/README.md"),
				  fs::path(".gitignore")}) {
				WriteTextFile(temporaryRoot / relative, NormalizeLineEndingsToLf(ReadTextFile(templates / relative)));
			}

			const fs::path rlbotRoot = temporaryRoot / "rlbot";
			WriteTextFile(rlbotRoot / "device.txt", metadata.useGPU ? "gpu\n" : "cpu\n");
			const bool hasLoadout = CopySelectedRLBotMetadata(sourceRLBotRoot, rlbotRoot);

			RocketForge::RLBotModelRoutingConfig routing = {};
			routing.defaultModelId = segmentToModelId.at({spec.defaultSegment.buildName, spec.defaultSegment.versionId});

			for (ResolvedMultiModeSegment& item : resolvedSegments) {
				const fs::path modelSubdir = rlbotRoot / "models" / item.modelId;
				fs::create_directories(modelSubdir);
				CopyFile(item.policyPath, modelSubdir / RocketForge::POLICY_FILE_NAME);
				if (item.agent->sharedHead.IsValid())
					CopyFile(item.sharedHeadPath, modelSubdir / "SHARED_HEAD.lt");

				item.agent->sharedHead = RocketForge::ResolveModelConfig(*item.agent, item.agent->sharedHead);
				item.agent->policy = RocketForge::ResolveModelConfig(*item.agent, item.agent->policy);

				RocketForge::AgentSetupSnapshot runtimeSetup = RocketForge::CaptureAgentSetupSnapshot(*item.agent);
				if (runtimeSetup.agentName.empty())
					runtimeSetup.agentName = agentName;

				WriteTextFile(modelSubdir / AGENT_SETUP_FILE_NAME, MakeRuntimeAgentSetupJson(runtimeSetup).dump(4));
				RocketForge::WriteSaveFormatMarker(modelSubdir);

				RocketForge::RLBotModelEntry entry = {};
				entry.id = item.modelId;
				entry.label = item.ref.buildName + " / " + item.ref.versionId +
					(item.metadata.stageName.empty() ? "" : " (" + item.metadata.stageName + ")");
				entry.agentName = agentName;
				entry.modelDir = "models/" + item.modelId;
				entry.agentSetupPath = "models/" + item.modelId + "/" + AGENT_SETUP_FILE_NAME;
				routing.models.push_back(std::move(entry));
			}

			for (const MultiModeExportRoute& route : spec.routes) {
				RocketForge::RLBotModelRoute wire = {};
				wire.gameMode = route.gameMode;
				wire.ownTeamSize = route.ownTeamSize;
				wire.otherTeamSize = route.otherTeamSize;
				wire.modelId = segmentToModelId.at({route.segment.buildName, route.segment.versionId});
				routing.routes.push_back(std::move(wire));
			}

			RocketForge::SaveRLBotModelRouting(routing, rlbotRoot / RocketForge::RLBOT_MODEL_ROUTING_FILE_NAME);
			RocketForge::WriteSaveFormatMarker(rlbotRoot);
			WriteTextFile(rlbotRoot / "bot.toml", MakePortableBotToml(sourceRLBotRoot / "bot.toml", metadata, hasLoadout));

			WriteTextFile(temporaryRoot / "CMakeLists.txt", MakeRootCMake(agentName, projectName, packageNeedsV3));
			WriteTextFile(temporaryRoot / "bob.toml", MakeBobToml(projectName));
			WriteTextFile(
				temporaryRoot / ".dockerignore",
				".git\n.vs\nbob_build\nbuild-*\n!build-support/\n!build-support/**\nout\n**/Models\n"
				"!rlbot/models\n!rlbot/models/**\n**/*.exe\n**/*.dll\n"
			);

			CommitPackage(temporaryRoot, packageRoot, overwrite);
		} catch (...) {
			std::error_code cleanupError;
			fs::remove_all(temporaryRoot, cleanupError);
			throw;
		}

		return SubmittalExportResult{packageRoot, projectName, maxTimesteps};
	}

	SubmittalExportResult ExportMultiModeForSubmittal(
		const std::string& agentName,
		const MultiModeExportSpec& spec,
		const fs::path& outputParent,
		bool useGPU,
		bool overwrite
	) {
		return ExportMultiModeForSubmittalImpl(agentName, spec, outputParent, nullptr, useGPU, overwrite);
	}

	SubmittalExportResult ExportMultiModeForSubmittal(
		const std::string& agentName,
		const MultiModeExportSpec& spec,
		const fs::path& outputParent,
		const SubmittalBotMetadata& metadata,
		bool overwrite
	) {
		return ExportMultiModeForSubmittalImpl(agentName, spec, outputParent, &metadata, metadata.useGPU, overwrite);
	}
}
