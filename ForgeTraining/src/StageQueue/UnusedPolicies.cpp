#include "UnusedPolicies.h"

#include "ForgeTraining.h"
#include "Settings/ForgePresets.h"
#include "StageQueueRunner.h"
#include "Storage/BuildStorage.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"
#include "TrainingStage.h"

#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketForgeLearner/Ratings/SkillBenchmarkRegistry.h>
#include <RocketForgeLearner/Versions/PolicyCompatibility.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>

namespace fs = std::filesystem;
using nlohmann::json;

namespace RocketForgeTraining {
	namespace {
		struct SavedPolicy {
			fs::path path;
			bool isBenchmark = false;
			std::string sourceSegmentId;
			uint64_t timesteps = 0;
			json compatibility;
			json unusedBy;
		};

		/** The parts of an entry's setup that decide whether a saved opponent of its lineage still fits. */
		struct PolicyEnvironment {
			int tickSkip = 0;
			int actionDelay = 0;
			int gameMode = 0;
			std::string parserKey;
			RocketForge::AgentSetupSnapshot agentSetup;
		};

		/** Training that still loads saved policies: those of its lineage, up to its own checkpoint. */
		struct PolicyUser {
			std::set<std::string> lineage;
			uint64_t timesteps = 0;

			/** Empty when unknown, which counts every policy as one it can play. */
			std::optional<PolicyEnvironment> environment;
		};

		void ReadSavedPolicies(const fs::path& root, bool isBenchmark, std::vector<SavedPolicy>& policies) {
			std::error_code error;

			for (const fs::directory_entry& entry : fs::directory_iterator(root, error)) {
				std::ifstream file(entry.path() / RocketForge::SAVED_POLICY_STATS_FILE_NAME);
				if (!file.good())
					continue;

				const bool allowExceptions = false;
				const json stats = json::parse(file, nullptr, allowExceptions);
				if (!stats.is_object())
					continue;

				const auto source = stats.find("source_version_id");
				const auto timesteps = stats.find("timesteps");
				if (source == stats.end() || !source->is_string() || timesteps == stats.end() || !timesteps->is_number_unsigned())
					continue;

				SavedPolicy policy;
				policy.path = entry.path();
				policy.isBenchmark = isBenchmark;
				policy.sourceSegmentId = source->get<std::string>();
				policy.timesteps = timesteps->get<uint64_t>();
				policy.compatibility = stats.value(RocketForge::POLICY_COMPATIBILITY_JSON_KEY, json::object());
				policy.unusedBy = stats.value(RocketForge::UNUSED_BY_JSON_KEY, json::array());
				policies.push_back(std::move(policy));
			}
		}

		/**
		 * Every segment that the agent's other presets for this build have trained, start from or would continue.
		 * Empty when a preset can't be read.
		 */
		std::optional<std::set<std::string>> SegmentsOfOtherPresets(
			const ForgeSettings& settings,
			const BuildStorage& storage,
			const fs::path& settingsPath
		) {
			std::set<std::string> ids;
			const SegmentInspector inspect = [](const std::string& agentName, const std::string& buildName, const std::string& id) {
				return InspectSegmentFromDisk(agentName, buildName, id);
			};

			for (const std::string& name : ListPresetNames(settings.agentName)) {
				const fs::path path = GetPresetSettingsPath(settings.agentName, name);
				std::error_code error;
				if (!fs::exists(path, error) || (!settingsPath.empty() && fs::equivalent(path, settingsPath, error)))
					continue;

				const ForgeSettingsLoadResult preset = LoadForgeSettings(path);

				if (!preset.ok) {
					RG_LOG("Files that later training left aren't looked for, because preset " << path << " can't be read");
					return std::nullopt;
				}

				if (BuildNameOrDefault(preset.value) != BuildNameOrDefault(settings))
					continue;

				for (const std::string& id : ResolveQueueSegmentIds(preset.value, storage, inspect))
					ids.insert(id);

				if (preset.value.paramTest)
					ids.insert(preset.value.paramTest->start.sourceSegmentId);
			}

			return ids;
		}

		bool DescendsFrom(
			const std::map<std::string, TrainingSegmentMetadata>& segments,
			const std::string& segmentId,
			const std::string& ancestorId
		) {
			std::set<std::string> seen;
			for (auto segment = segments.find(segmentId); segment != segments.end() && seen.insert(segment->first).second;
				 segment = segments.find(segment->second.parentSegmentId)) {
				if (segment->second.parentSegmentId == ancestorId)
					return true;
			}

			return false;
		}

		/** Empty when the entry's stage can't be created. */
		std::optional<PolicyEnvironment> EnvironmentOf(const ForgeSettings& settings, const StageSettings& entry) {
			const std::unique_ptr<RocketForge::TrainingStage> stage =
				CreateTrainingStage(settings.agentName, entry.stageName, settings.globals, entry);
			if (!stage || !stage->agent)
				return std::nullopt;

			stage->ApplyParameterOverrides();

			PolicyEnvironment environment;
			environment.tickSkip = stage->learnerConfig.tickSkip;
			environment.actionDelay = stage->learnerConfig.actionDelay;
			environment.gameMode = stage->learnerConfig.gameMode;
			environment.agentSetup = RocketForge::CaptureAgentSetupSnapshot(*stage->agent);

			const std::unique_ptr<RLGC::ActionParser> parser(stage->agent->MakeActionParser());
			if (parser)
				environment.parserKey = parser->GetPolicyCompatibilityKey();

			return environment;
		}

		/** The entry's environment when it differs from the one start was trained in; empty when it's the same or can't be compared. */
		std::optional<PolicyEnvironment> ChangedEnvironment(
			const ForgeSettings& settings,
			const StageSettings& entry,
			const BuildStorage& storage,
			const TrainingSegmentMetadata& start
		) {
			const auto saved = RocketForge::LoadTrainingSetupSnapshot(
				storage.SegmentRoot(start.folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME
			);
			if (!saved)
				return std::nullopt;

			std::optional<PolicyEnvironment> environment = EnvironmentOf(settings, entry);
			if (!environment)
				return std::nullopt;

			const RocketForge::AgentSetupSnapshot& current = environment->agentSetup;
			const RocketForge::AgentSetupSnapshot trained = RocketForge::ResolvePlayingAgentSetup(saved, current);
			const bool same = trained.tickSkip == environment->tickSkip && trained.actionDelay == environment->actionDelay &&
				static_cast<int>(trained.gameMode) == environment->gameMode && trained.actionParserName == current.actionParserName;

			return same ? std::nullopt : environment;
		}

		/** True when the opponent's record names a value that the environment has changed. */
		bool Contradicts(const json& compatibility, const PolicyEnvironment& environment) {
			const auto differs = [&compatibility](const char* key, const json& current) {
				const auto recorded = compatibility.find(key);
				return recorded != compatibility.end() && *recorded != current;
			};

			return differs("tick_skip", environment.tickSkip) || differs("action_delay", environment.actionDelay) ||
				differs("game_mode", environment.gameMode) ||
				(!environment.parserKey.empty() && differs("action_parser_policy_key", environment.parserKey));
		}

		bool Uses(const PolicyUser& user, const SavedPolicy& policy) {
			return policy.timesteps <= user.timesteps && user.lineage.contains(policy.sourceSegmentId) &&
				(!user.environment || !Contradicts(policy.compatibility, *user.environment));
		}

		uint64_t FolderBytes(const fs::path& folder) {
			uint64_t bytes = 0;
			std::error_code error;

			for (const fs::directory_entry& entry : fs::recursive_directory_iterator(folder, error)) {
				const uintmax_t size = entry.is_regular_file(error) ? entry.file_size(error) : 0;
				if (!error)
					bytes += size;
			}

			return bytes;
		}

		std::string CountOf(size_t count, const std::string& noun) {
			return std::to_string(count) + " " + noun + (count == 1 ? "" : "s");
		}
	}
}

std::vector<RocketForgeTraining::UnusedPolicies> RocketForgeTraining::FindUnusedPolicies(
	const ForgeSettings& settings,
	const BuildStorage& storage,
	const fs::path& settingsPath
) {
	std::vector<UnusedPolicies> result;
	if (settings.agentName.empty() || settings.paramTest.has_value())
		return result;

	std::vector<SavedPolicy> policies;
	const bool isBenchmark = true;
	ReadSavedPolicies(storage.SkillBenchmarksRoot(), isBenchmark, policies);
	ReadSavedPolicies(storage.RecentPolicyVersionsRoot(), !isBenchmark, policies);
	if (policies.empty())
		return result;

	const std::optional<std::set<std::string>> presetSegments = SegmentsOfOtherPresets(settings, storage, settingsPath);
	if (!presetSegments)
		return result;

	const std::vector<QueueCheckpoint> checkpoints = ResolveQueueCheckpoints(settings, storage);
	std::set<std::string> inUse = *presetSegments;
	for (const QueueCheckpoint& checkpoint : checkpoints)
		inUse.insert(checkpoint.segmentId);

	std::map<std::string, TrainingSegmentMetadata> segments;
	for (TrainingSegmentMetadata& segment : storage.ListSegments())
		segments.emplace(segment.segmentId, std::move(segment));

	std::vector<PolicyUser> users;

	const auto addUser = [&](const std::string& segmentId, std::optional<PolicyEnvironment> environment) {
		const auto segment = segments.find(segmentId);
		if (segment == segments.end())
			return;

		// Checkpoints that are only on another machine could be from any step.
		const std::optional<ResolvedCheckpoint> latest = storage.LatestSegmentCheckpoint(segment->second.folderName);
		const std::vector<std::string> lineage = storage.RecentPolicyVersionSourceIds(segment->second);
		users.push_back(
			{{lineage.begin(), lineage.end()}, latest ? latest->timesteps : std::numeric_limits<uint64_t>::max(), std::move(environment)}
		);
	};

	for (const std::string& segmentId : *presetSegments)
		addUser(segmentId, std::nullopt);

	std::string chainSegmentId;

	for (size_t i = 0; i < checkpoints.size(); ++i) {
		// An entry after one that starts a new segment has no checkpoint yet, but that segment's lineage is its own too.
		if (!checkpoints[i].segmentId.empty() || IsChainStart(settings, i))
			chainSegmentId = checkpoints[i].segmentId;
		if (checkpoints[i].kind != ActionKind::Skip && !chainSegmentId.empty())
			addUser(chainSegmentId, EnvironmentOf(settings, settings.stages[i]));
	}

	std::set<fs::path> listed;

	for (size_t i = 0; i < checkpoints.size(); ++i) {
		const auto start = segments.find(checkpoints[i].segmentId);
		if (checkpoints[i].kind == ActionKind::Skip || start == segments.end())
			continue;

		const TrainingSegmentMetadata& startSegment = start->second;
		const std::optional<ResolvedCheckpoint> loaded = storage.LatestSegmentCheckpoint(startSegment.folderName);
		if (!loaded)
			continue;

		std::set<std::string> laterSegments = {startSegment.segmentId};

		for (const auto& [id, segment] : segments) {
			// Continuing a segment past its descendants once was the choice to leave their files, so it isn't asked again.
			const bool trainedLater = checkpoints[i].kind == ActionKind::StartNew || segment.lastTrainedAt > startSegment.lastTrainedAt;

			if (trainedLater && !inUse.contains(id) && DescendsFrom(segments, id, startSegment.segmentId))
				laterSegments.insert(id);
		}

		const std::vector<std::string> lineage = storage.RecentPolicyVersionSourceIds(startSegment);
		const std::optional<PolicyEnvironment> changed = ChangedEnvironment(settings, settings.stages[i], storage, startSegment);

		UnusedPolicies unused;
		unused.stageIndex = i;
		unused.startSegmentId = startSegment.segmentId;

		for (const SavedPolicy& policy : policies) {
			const bool keptBefore =
				std::find(policy.unusedBy.begin(), policy.unusedBy.end(), startSegment.segmentId) != policy.unusedBy.end();
			const bool newer = policy.timesteps > loaded->timesteps && laterSegments.contains(policy.sourceSegmentId) && !keptBefore;
			const bool inLineage = std::find(lineage.begin(), lineage.end(), policy.sourceSegmentId) != lineage.end();
			const bool unfit = !policy.isBenchmark && changed && inLineage && Contradicts(policy.compatibility, *changed);
			const bool stillUsed = std::ranges::any_of(users, [&policy](const PolicyUser& user) { return Uses(user, policy); });

			if ((newer || unfit) && !stillUsed && listed.insert(policy.path).second)
				unused.folders.push_back({policy.path, policy.isBenchmark, newer, FolderBytes(policy.path)});
		}

		if (!unused.folders.empty())
			result.push_back(std::move(unused));
	}

	return result;
}

std::string RocketForgeTraining::DescribeUnusedPolicies(const std::vector<UnusedPolicies>& unused) {
	size_t benchmarks = 0;
	size_t opponents = 0;
	uint64_t bytes = 0;

	for (const UnusedPolicies& entry : unused) {
		for (const SavedPolicyFolder& folder : entry.folders) {
			++(folder.isBenchmark ? benchmarks : opponents);
			bytes += folder.bytes;
		}
	}

	const double megabytes = static_cast<double>(bytes) / (1024.0 * 1024.0);
	const double gigabyte = 1024.0;
	std::ostringstream text;

	if (benchmarks > 0)
		text << CountOf(benchmarks, "skill benchmark");
	if (benchmarks > 0 && opponents > 0)
		text << " and ";
	if (opponents > 0)
		text << CountOf(opponents, "saved opponent");

	text.setf(std::ios::fixed);

	if (megabytes >= gigabyte) {
		text.precision(1);
		text << " (" << megabytes / gigabyte << " GB)";
	} else {
		text << " (" << static_cast<uint64_t>(std::ceil(megabytes)) << " MB)";
	}

	return text.str();
}

void RocketForgeTraining::DeletePoliciesOfDeletedSegment(const BuildStorage& storage, const std::vector<std::string>& lineage) {
	std::set<std::string> deletedIds(lineage.begin(), lineage.end());
	const std::vector<TrainingSegmentMetadata> segments = storage.ListSegments();

	if (storage.UsedSegmentIds().size() > segments.size()) {
		RG_LOG("Keeping the deleted segment's saved opponents and skill benchmarks, because a damaged segment might still need them");
		return;
	}

	for (const TrainingSegmentMetadata& remaining : segments) {
		deletedIds.erase(remaining.segmentId);
		deletedIds.erase(remaining.parentSegmentId);
	}

	std::vector<SavedPolicy> policies;
	const bool areBenchmarks = true;
	ReadSavedPolicies(storage.RecentPolicyVersionsRoot(), !areBenchmarks, policies);
	ReadSavedPolicies(storage.SkillBenchmarksRoot(), areBenchmarks, policies);

	UnusedPolicies orphaned;

	for (const SavedPolicy& policy : policies) {
		if (deletedIds.contains(policy.sourceSegmentId))
			orphaned.folders.push_back({.path = policy.path, .isBenchmark = policy.isBenchmark});
	}

	DeleteUnusedPolicies(storage, orphaned);
}

void RocketForgeTraining::DeleteUnusedPolicies(const BuildStorage& storage, const UnusedPolicies& unused) {
	// The learner records benchmark paths relative to the folder that holds the benchmark root.
	RocketForge::SkillBenchmarkRegistry benchmarks(storage.SkillBenchmarksRegistryPath(), storage.SkillBenchmarksRoot().parent_path());

	for (const SavedPolicyFolder& folder : unused.folders) {
		std::error_code error;
		fs::remove_all(folder.path, error);

		if (error) {
			RG_LOG("Warning: could not delete " << folder.path << ": " << error.message());
			continue;
		}

		if (folder.isBenchmark)
			benchmarks.RemoveByPath(folder.path);
	}
}

void RocketForgeTraining::KeepUnusedPolicies(const UnusedPolicies& unused, const std::string& segmentId) {
	for (const SavedPolicyFolder& folder : unused.folders) {
		if (!folder.newer)
			continue;

		const fs::path statsPath = folder.path / RocketForge::SAVED_POLICY_STATS_FILE_NAME;
		std::ifstream file(statsPath);
		const bool allowExceptions = false;
		json stats = json::parse(file, nullptr, allowExceptions);
		file.close();
		if (!stats.is_object() || stats.value("source_version_id", std::string()) != unused.startSegmentId)
			continue;

		json& unusedBy = stats[RocketForge::UNUSED_BY_JSON_KEY];
		if (!unusedBy.is_array())
			unusedBy = json::array();
		if (std::find(unusedBy.begin(), unusedBy.end(), segmentId) != unusedBy.end())
			continue;

		unusedBy.push_back(segmentId);
		std::string error;
		if (!RocketForge::WriteFileAtomically(statsPath, stats.dump(RocketForge::DetectJsonIndent(statsPath)), &error))
			RG_LOG("Warning: could not mark " << folder.path << " as unused by " << segmentId << ": " << error);
	}
}
