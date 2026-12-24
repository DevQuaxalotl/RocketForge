#include "SkillBenchmarks.h"

#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeLearner/Ratings/SkillEstimation.h>
#include <RocketForgeLearner/Versions/PolicyCompatibility.h>
#include <RocketForgeLearner/Versions/SavedPolicyFolders.h>

#include <cctype>
#include <cfloat>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

using namespace nlohmann;
using namespace RocketForge;

namespace {
	std::string SanitizeFolderPart(const std::string& text) {
		std::string result = {};
		bool lastWasSeparator = false;

		for (unsigned char c : text) {
			if (std::isalnum(c)) {
				result.push_back((char)c);
				lastWasSeparator = false;
			} else if (c == '.' && !result.empty() && !lastWasSeparator) {
				result.push_back('.');
				lastWasSeparator = false;
			} else if (!lastWasSeparator) {
				result.push_back('_');
				lastWasSeparator = true;
			}
		}

		while (!result.empty() && (result.front() == '_' || result.front() == '.'))
			result.erase(result.begin());
		while (!result.empty() && (result.back() == '_' || result.back() == '.'))
			result.pop_back();

		return result.empty() ? "unknown" : result;
	}

	bool IsSkillBenchmarkSourceEligible(const std::string& sourceVersionId, const std::set<std::string>& lineageSourceIds) {
		if (lineageSourceIds.empty())
			return true;

		return !sourceVersionId.empty() && lineageSourceIds.contains(sourceVersionId);
	}

	// The save folder's parent names the stage when the manager isn't given one.
	std::string GuessStageName(const std::filesystem::path& saveFolder) {
		std::filesystem::path stageRoot = saveFolder.parent_path();
		if (!stageRoot.empty() && !stageRoot.filename().empty())
			return stageRoot.filename().string();

		return "unknown-stage";
	}

	std::string GetSourceStageName(const json& benchmarkJson, const std::string& fallbackStageName) {
		std::string stageName = benchmarkJson.value("source_stage_name", std::string());
		if (!stageName.empty())
			return stageName;

		return fallbackStageName;
	}

	float GetOneSidedExpectedWinProbability(float currentWinProbability) {
		return RS_MAX(currentWinProbability, 1.0f - currentWinProbability);
	}

	std::string MakeTimestamp() {
		std::time_t now = std::time(nullptr);
		std::tm tm = {};
#ifdef _WIN32
		localtime_s(&tm, &now);
#else
		localtime_r(&now, &tm);
#endif

		std::stringstream stream;
		stream << std::put_time(&tm, "%Y%m%d-%H%M%S");
		return stream.str();
	}

	/** Index of the newest benchmark by creation time, then timesteps; -1 when there are none. */
	int FindNewestBenchmarkIdx(const std::vector<SkillBenchmark>& benchmarks) {
		int newestIdx = -1;

		for (int i = 0; i < (int)benchmarks.size(); i++) {
			if (newestIdx < 0) {
				newestIdx = i;
				continue;
			}

			const SkillBenchmark& candidate = benchmarks[i];
			const SkillBenchmark& newest = benchmarks[newestIdx];
			const bool newerCreatedAt = candidate.createdAt > newest.createdAt;
			const bool sameCreatedAtMoreTimesteps = candidate.createdAt == newest.createdAt && candidate.timesteps > newest.timesteps;
			if (newerCreatedAt || sameCreatedAtMoreTimesteps)
				newestIdx = i;
		}

		return newestIdx;
	}
}

RocketForge::BenchmarkStorageLocation RocketForge::MakeBenchmarkStorageLocation(
	const std::filesystem::path& benchmarkRoot,
	const std::string& stageName,
	uint64_t timesteps,
	const std::string& versionId
) {
	const std::string benchmarkVersionId = versionId.empty() ? "unversioned" : versionId;
	const std::string safeStageName = SanitizeFolderPart(stageName.empty() ? "unknown-stage" : stageName);

	BenchmarkStorageLocation result = {};
	result.id = benchmarkVersionId + "_" + std::to_string(timesteps) + "_" + safeStageName;
	result.folderName = result.id;
	result.folder = CheckpointFolders::MakePreferredCopy(benchmarkRoot / result.folderName);

	int collisionIndex = 1;

	while (std::filesystem::exists(result.folder)) {
		result.id = benchmarkVersionId + "_" + std::to_string(timesteps) + "_" + safeStageName + "_" + std::to_string(collisionIndex);
		result.folderName = result.id;
		result.folder = CheckpointFolders::MakePreferredCopy(benchmarkRoot / result.folderName);
		collisionIndex++;
	}

	return result;
}

std::filesystem::path RocketForge::ResolveBenchmarkFolder(
	const std::filesystem::path& saveFolder,
	const std::filesystem::path& skillBenchmarkFolder
) {
	if (!skillBenchmarkFolder.empty())
		return CheckpointFolders::MakePreferredCopy(skillBenchmarkFolder);

	std::filesystem::path versionRoot = saveFolder.parent_path();
	std::filesystem::path stageRoot = versionRoot.parent_path();
	std::filesystem::path agentRoot = stageRoot.parent_path();
	if (!agentRoot.empty())
		return CheckpointFolders::MakePreferredCopy(agentRoot / DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME);
	if (!stageRoot.empty())
		return CheckpointFolders::MakePreferredCopy(stageRoot / DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME);
	return CheckpointFolders::MakePreferredCopy(versionRoot / DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME);
}

SkillBenchmarkRegistry RocketForge::OpenBenchmarkRegistry(const std::filesystem::path& benchmarkRoot) {
	return SkillBenchmarkRegistry(SkillBenchmarkRegistry::RegistryPathIn(benchmarkRoot), benchmarkRoot.parent_path());
}

void RocketForge::RemoveSkillBenchmark(std::vector<SkillBenchmark>& benchmarks, int benchmarkIdx, SkillBenchmarkRegistry& registry) {
	const std::filesystem::path removePath = benchmarks[benchmarkIdx].folder;

	benchmarks.erase(benchmarks.begin() + benchmarkIdx);
	registry.RemoveByPath(removePath);
	std::filesystem::remove_all(removePath);
}

float RocketForge::GetBenchmarkSkillPoint(const SkillBenchmark& benchmark, const SkillTrackerConfig& config) {
	float total = 0;
	int count = 0;

	for (const std::string& mode : SkillRating::ModeNames()) {
		auto itr = benchmark.ratings.data.find(mode);
		if (itr == benchmark.ratings.data.end())
			continue;

		total += itr->second.mu;
		count++;
	}

	return count > 0 ? total / count : config.initialMu;
}

bool RocketForge::IsBenchmarkOutsideExpectedWinWindow(float currentWinProbability, const SkillTrackerConfig& config) {
	return IsWinProbabilityLopsided(currentWinProbability, config.benchmarkPruneMaxExpectedWinProb);
}

std::string RocketForge::FormatBenchmarkExpectedWinWindowThreshold(const SkillTrackerConfig& config) {
	std::stringstream stream;
	stream << std::fixed << std::setprecision(1) << (ClampLopsidedThreshold(config.benchmarkPruneMaxExpectedWinProb) * 100.0f);
	return stream.str();
}

float RocketForge::GetMostOneSidedCurrentWinProbabilityAgainstBenchmark(
	const SkillRating& currentRatings,
	const SkillBenchmark& benchmark,
	const SkillTrackerConfig& config
) {
	float mostOneSidedWinProbability = 0.5f;

	for (const std::string& mode : SkillRating::ModeNames()) {
		SkillEstimate current = GetEstimateOrDefault(currentRatings, mode, config);
		SkillEstimate opponent = GetEstimateOrDefault(benchmark.ratings, mode, config);
		const float currentWinProbability = GetExpectedWinProbability(current, opponent, config);

		if (GetOneSidedExpectedWinProbability(currentWinProbability) > GetOneSidedExpectedWinProbability(mostOneSidedWinProbability)) {
			mostOneSidedWinProbability = currentWinProbability;
		}
	}

	return mostOneSidedWinProbability;
}

bool RocketForge::UsesAutoSkillAnchor(const PolicyVersionManager& manager) {
	const bool hasUserReferences = manager.skillReferences && !manager.skillReferences->empty();
	return manager.skill.config.referenceGamesPerOpponent > 0 && !hasUserReferences;
}

std::string RocketForge::GetProtectedSkillAnchorId(const PolicyVersionManager& manager) {
	return UsesAutoSkillAnchor(manager) ? manager.skill.anchorBenchmarkId : std::string();
}

bool RocketForge::IsProtectedSkillAnchor(
	const SkillBenchmark& benchmark,
	const std::string& anchorBenchmarkId,
	const SkillRating& currentRatings,
	const SkillTrackerConfig& config
) {
	if (anchorBenchmarkId.empty() || benchmark.id != anchorBenchmarkId)
		return false;

	const float currentWinProbability = GetMostOneSidedCurrentWinProbabilityAgainstBenchmark(currentRatings, benchmark, config);
	return !IsWinProbabilityLopsided(currentWinProbability, config.anchorRetireExpectedWinProb);
}

RocketForge::SkillBenchmark& RocketForge::PolicyVersionManager::AddBenchmark(const NetworkSet& modelsToClone, uint64_t timesteps) {
	RG_NO_GRAD;

	std::string timestamp = MakeTimestamp();
	std::filesystem::path benchmarkRoot = ResolveBenchmarkFolder(saveFolder, skillBenchmarkFolder);
	const std::string stageName = sourceStageName.empty() ? GuessStageName(saveFolder) : sourceStageName;
	BenchmarkStorageLocation location = MakeBenchmarkStorageLocation(benchmarkRoot, stageName, timesteps, versionId);

	SkillBenchmark benchmark = {};
	benchmark.id = location.id;
	benchmark.folderName = location.folderName;
	benchmark.createdAt = timestamp;
	benchmark.sourceStageName = stageName;
	benchmark.sourceVersionId = versionId.empty() ? "unversioned" : versionId;
	benchmark.timesteps = timesteps;
	benchmark.folder = location.folder;
	benchmark.models = modelsToClone.ClonePolicy();
	benchmark.ratings = skill.curRatings;
	benchmark.ratings.EnsureDefaultModes(skill.config);
	benchmark.modelsSaved = false;

	skill.benchmarks.push_back(std::move(benchmark));
	return skill.benchmarks.back();
}

void RocketForge::PolicyVersionManager::SaveBenchmarks() {
	if (!skill.config.enabled)
		return;

	RG_NO_GRAD;

	std::filesystem::path benchmarkRoot = ResolveBenchmarkFolder(saveFolder, skillBenchmarkFolder);
	if (!std::filesystem::exists(benchmarkRoot))
		std::filesystem::create_directories(benchmarkRoot);
	SkillBenchmarkRegistry benchmarkRegistry = OpenBenchmarkRegistry(benchmarkRoot);

	json policyCompatibility = {};
	bool hasPolicyCompatibility = false;

	for (auto& benchmark : skill.benchmarks) {
		benchmark.folder = benchmarkRoot / benchmark.folderName;

		if (!benchmark.modelsSaved || !std::filesystem::exists(benchmark.folder / SAVED_POLICY_STATS_FILE_NAME)) {
			json j = {};
			j["benchmark_id"] = benchmark.id;
			j["benchmark_folder_name"] = benchmark.folderName;
			j["created_at"] = benchmark.createdAt;
			j["source_stage_name"] = benchmark.sourceStageName;
			j["source_version_id"] = benchmark.sourceVersionId;
			j["timesteps"] = benchmark.timesteps;
			benchmark.ratings.WriteToJSON(j);

			if (!hasPolicyCompatibility) {
				policyCompatibility = BuildPolicyCompatibilityJSON(benchmark.models, baseEnvSetConfig);
				hasPolicyCompatibility = true;
			}

			j[POLICY_COMPATIBILITY_JSON_KEY] = policyCompatibility;

			if (benchmark.modelsSaved) {
				WriteSavedPolicyStats(benchmark.folder, j);
			} else {
				SavePolicyFolder(benchmark.folder, benchmark.models, j);
				benchmark.modelsSaved = true;
			}
		}

		benchmarkRegistry.UpsertBenchmark(
			{benchmark.id,
			 benchmark.sourceStageName,
			 benchmark.sourceVersionId,
			 benchmark.createdAt,
			 benchmark.folder.generic_string(),
			 benchmark.timesteps}
		);
	}
}

void RocketForge::PolicyVersionManager::LoadBenchmarks(const RocketForge::NetworkSet& modelsTemplate, uint64_t curTimesteps) {
	if (!skill.config.enabled)
		return;

	RG_NO_GRAD;

	RG_LOG("PolicyVersionManager::LoadBenchmarks():");

	skill.benchmarks.clear();

	std::filesystem::path benchmarkRoot = ResolveBenchmarkFolder(saveFolder, skillBenchmarkFolder);
	SkillBenchmarkRegistry benchmarkRegistry = OpenBenchmarkRegistry(benchmarkRoot);
	skill.anchorBenchmarkId = benchmarkRegistry.GetAnchorBenchmarkId();

	if (!std::filesystem::exists(benchmarkRoot)) {
		RG_LOG(" > Loaded 0 benchmark(s)");
		return;
	}

	CheckpointFolders::CleanUpInterruptedSaves(benchmarkRoot);

	std::set<std::string> loadedIds = {};
	const std::string fallbackStageName = sourceStageName.empty() ? GuessStageName(saveFolder) : sourceStageName;
	const std::string fallbackVersionId = versionId.empty() ? "unversioned" : versionId;
	const std::set<std::string> lineageSourceIds = GetLineageSourceIdSet(versionId, recentPolicyVersionSourceIds);
	json currentCompatibility = BuildPolicyCompatibilityJSON(modelsTemplate, baseEnvSetConfig);
	int skippedOutsideLineage = 0;
	int skippedIncompatible = 0;
	int skippedUnreadable = 0;
	int skippedFutureLineage = 0;

	std::vector<std::filesystem::path> benchmarkFolders;

	for (auto& entry : std::filesystem::directory_iterator(benchmarkRoot)) {
		if (entry.is_directory())
			benchmarkFolders.push_back(entry.path());
	}

	for (auto& path : benchmarkFolders) {
		auto jsonPath = path / SAVED_POLICY_STATS_FILE_NAME;
		if (!std::filesystem::exists(jsonPath))
			continue;

		// The folder is shared by every stage of the build, so one bad file is skipped rather than stopping each stage.
		json j;
		{
			std::ifstream fIn(jsonPath);
			j = fIn.good() ? json::parse(fIn, nullptr, false) : json(json::value_t::discarded);
		}

		const bool readable = !j.is_discarded() && j.is_object() && (!j.contains("timesteps") || j.at("timesteps").is_number_unsigned());

		if (!readable) {
			RG_LOG(" > Skipping benchmark " << path.filename() << ": its " << SAVED_POLICY_STATS_FILE_NAME << " can't be read");
			skippedUnreadable++;
			continue;
		}

		SkillBenchmark benchmark = {};

		try {
			benchmark.id = j.value("benchmark_id", path.filename().string());
			benchmark.folderName = j.value("benchmark_folder_name", path.filename().string());
			benchmark.sourceVersionId = j.value("source_version_id", std::string());
			benchmark.createdAt = j.value("created_at", std::string());
			benchmark.sourceStageName = GetSourceStageName(j, fallbackStageName);
		} catch (const json::exception& e) {
			RG_LOG(" > Skipping benchmark " << path.filename() << ": " << e.what());
			skippedUnreadable++;
			continue;
		}

		if (loadedIds.contains(benchmark.id))
			continue;

		if (!IsSkillBenchmarkSourceEligible(benchmark.sourceVersionId, lineageSourceIds)) {
			skippedOutsideLineage++;
			continue;
		}

		benchmark.timesteps = j.value("timesteps", (uint64_t)0);

		if (benchmark.timesteps > curTimesteps || IsUnusedByLineage(j, lineageSourceIds)) {
			skippedFutureLineage++;
			continue;
		}

		const bool compatible = j.contains(POLICY_COMPATIBILITY_JSON_KEY) &&
			PolicyCompatibilityMatches(j.at(POLICY_COMPATIBILITY_JSON_KEY), currentCompatibility);

		if (!compatible) {
			skippedIncompatible++;
			continue;
		}

		if (benchmark.sourceVersionId.empty())
			benchmark.sourceVersionId = fallbackVersionId;
		benchmark.folder = path;
		benchmark.models = modelsTemplate.ClonePolicy();

		try {
			benchmark.models.Load(path);
		} catch (const std::exception& e) {
			RG_LOG("Warning: Skipping benchmark " << path.filename() << " — incompatible model architecture: " << e.what());

			continue;
		}

		// A benchmark whose ratings are on an unknown scale stays, unrated.
		if (j.contains("skill_ratings") && ReadsStoredMmrScale(j, jsonPath.string()))
			benchmark.ratings.ReadFromJSON(j, skill.config);

		benchmark.ratings.EnsureDefaultModes(skill.config);
		benchmark.modelsSaved = true;

		loadedIds.insert(benchmark.id);
		benchmarkRegistry.UpsertBenchmark(
			{benchmark.id,
			 benchmark.sourceStageName,
			 benchmark.sourceVersionId,
			 benchmark.createdAt,
			 benchmark.folder.generic_string(),
			 benchmark.timesteps}
		);
		skill.benchmarks.push_back(std::move(benchmark));
	}

	std::sort(skill.benchmarks.begin(), skill.benchmarks.end(), [](const SkillBenchmark& a, const SkillBenchmark& b) {
		if (a.createdAt != b.createdAt)
			return a.createdAt < b.createdAt;
		return a.timesteps < b.timesteps;
	});

	RG_LOG(" > Loaded " << skill.benchmarks.size() << " benchmark(s)");
	if (skippedOutsideLineage > 0)
		RG_LOG(" > Skipped " << skippedOutsideLineage << " benchmark(s) outside the current segment lineage");
	if (skippedIncompatible > 0)
		RG_LOG(" > Skipped " << skippedIncompatible << " benchmark(s) with incompatible policy metadata");
	if (skippedUnreadable > 0)
		RG_LOG(" > Skipped " << skippedUnreadable << " benchmark(s) with an unreadable " << SAVED_POLICY_STATS_FILE_NAME);
	if (skippedFutureLineage > 0)
		RG_LOG(" > Skipped " << skippedFutureLineage << " benchmark(s) from later training than the loaded checkpoint");
}

void RocketForge::PolicyVersionManager::PruneBenchmarks() {
	int maxBenchmarks = RS_MAX(1, skill.config.maxSkillBenchmarks);
	SkillBenchmarkRegistry benchmarkRegistry = OpenBenchmarkRegistry(ResolveBenchmarkFolder(saveFolder, skillBenchmarkFolder));

	const std::string protectedAnchorId = GetProtectedSkillAnchorId(*this);
	auto isAnchor = [&](int benchmarkIdx) {
		return IsProtectedSkillAnchor(skill.benchmarks[benchmarkIdx], protectedAnchorId, skill.curRatings, skill.config);
	};

	for (int i = 0; i < (int)skill.benchmarks.size();) {
		float currentWinProb = GetMostOneSidedCurrentWinProbabilityAgainstBenchmark(skill.curRatings, skill.benchmarks[i], skill.config);

		if (!isAnchor(i) && IsBenchmarkOutsideExpectedWinWindow(currentWinProb, skill.config)) {
			RG_LOG(
				"Pruning SkillTest benchmark " << skill.benchmarks[i].id << ": expected result is outside the "
											   << FormatBenchmarkExpectedWinWindowThreshold(skill.config) << "% expected win/loss window."
			);
			RemoveSkillBenchmark(skill.benchmarks, i, benchmarkRegistry);
			continue;
		}

		i++;
	}

	while ((int)skill.benchmarks.size() > maxBenchmarks) {
		const int newestIdx = FindNewestBenchmarkIdx(skill.benchmarks);
		int lowestIdx = 0;
		int highestIdx = 0;

		std::vector<float> skillPoints(skill.benchmarks.size());

		for (int i = 0; i < skill.benchmarks.size(); i++) {
			skillPoints[i] = GetBenchmarkSkillPoint(skill.benchmarks[i], skill.config);

			if (skillPoints[i] < skillPoints[lowestIdx])
				lowestIdx = i;
			if (skillPoints[i] > skillPoints[highestIdx])
				highestIdx = i;
		}

		int removeIdx = -1;
		float bestDistance = FLT_MAX;

		for (int i = 0; i < skill.benchmarks.size(); i++) {
			if (i == newestIdx || i == lowestIdx || i == highestIdx || isAnchor(i))
				continue;

			float nearestDistance = FLT_MAX;

			for (int j = 0; j < skill.benchmarks.size(); j++) {
				if (i == j)
					continue;

				nearestDistance = RS_MIN(nearestDistance, fabsf(skillPoints[i] - skillPoints[j]));
			}

			bool betterCandidate = nearestDistance < bestDistance;

			if (!betterCandidate && nearestDistance == bestDistance && removeIdx != -1) {
				const auto& cur = skill.benchmarks[i];
				const auto& best = skill.benchmarks[removeIdx];
				betterCandidate =
					cur.createdAt < best.createdAt || (cur.createdAt == best.createdAt && skillPoints[i] < skillPoints[removeIdx]);
			}

			if (betterCandidate) {
				bestDistance = nearestDistance;
				removeIdx = i;
			}
		}

		if (removeIdx == -1) {
			for (int i = 0; i < skill.benchmarks.size(); i++) {
				if (i != newestIdx && !isAnchor(i)) {
					removeIdx = i;
					break;
				}
			}
		}

		if (removeIdx == -1)
			return;

		RemoveSkillBenchmark(skill.benchmarks, removeIdx, benchmarkRegistry);
	}
}

int RocketForge::PolicyVersionManager::FindBenchmarkById(const std::vector<SkillBenchmark>& benchmarks, const std::string& id) {
	for (int i = 0; i < (int)benchmarks.size(); i++) {
		if (benchmarks[i].id == id)
			return i;
	}

	return -1;
}
