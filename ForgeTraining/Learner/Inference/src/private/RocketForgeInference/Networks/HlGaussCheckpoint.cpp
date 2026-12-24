#include <RocketForgeInference/Networks/HlGaussCheckpoint.h>
#include <RocketForgeInference/Networks/ModelNames.h>

#include <cmath>
#include <stdexcept>
#include <limits>

namespace fs = std::filesystem;
using namespace RocketForge;

void HlGaussCheckpoint::Serialize(JsonArchive& ar) {
	ar.Field("schema_version", schemaVersion);
	ar.Field("bins", bins);
	ar.Field("support", support);
	ar.Field("sigma_ratio", sigmaRatio);
	ar.Field("passes", passes);
	ar.Field("live", live);
}

bool HlGaussCheckpoint::IsValidHistogram(int64_t bins, float support, float sigmaRatio) {
	if (bins < 2 || bins > 4096 || !(support > 0) || !std::isfinite(2.f * support) || !(sigmaRatio > 0))
		return false;
	const double binWidth = 2.0 * support / bins;
	return std::isnormal(static_cast<float>(binWidth)) && std::isnormal(static_cast<float>(binWidth * sigmaRatio));
}

void HlGaussCheckpoint::CheckDeclaration(const fs::path& folder, bool enabled) {
	std::ifstream statsFile(folder / RUNNING_STATS_FILE_NAME);

	if (statsFile) {
		const auto stats = nlohmann::json::parse(statsFile, nullptr, false);
		if (enabled && !stats.is_object())
			throw std::runtime_error("Invalid RUNNING_STATS.json for HL-Gauss in " + folder.string());
		if (stats.contains("hl_gauss") && (!stats["hl_gauss"].is_boolean() || stats["hl_gauss"].get<bool>() != enabled))
			throw std::runtime_error("HL-Gauss layout disagrees with RUNNING_STATS.json in " + folder.string());
	}
}

std::optional<HlGaussCheckpoint> HlGaussCheckpoint::Read(const fs::path& folder) {
	auto fail = [&](const char* reason) { throw std::runtime_error("HL-Gauss checkpoint " + folder.string() + ": " + reason); };
	if (fs::exists(folder / "HLG_WRITING"))
		fail("interrupted save");
	const bool weights = fs::is_regular_file(folder / "HLG.lt");
	const bool state = fs::is_regular_file(folder / "HLG_STATE.json");
	if (weights != state || (!weights && fs::exists(folder / "HLG_OPTIM.lt")))
		fail("incomplete head/state pair");

	CheckDeclaration(folder, weights);
	if (!weights)
		return std::nullopt;

	if (fs::file_size(folder / "HLG.lt") == 0)
		fail("empty histogram weights");

	std::ifstream file(folder / "HLG_STATE.json");
	const auto json = nlohmann::json::parse(file, nullptr, false);
	const auto integerInRange = [&](const char* key, int64_t min, int64_t max) {
		const auto it = json.find(key);
		if (it == json.end() || !it->is_number_integer())
			return false;

		if (it->is_number_unsigned()) {
			const auto n = it->get<uint64_t>();
			return n >= static_cast<uint64_t>(min) && n <= static_cast<uint64_t>(max);
		}

		const auto n = it->get<int64_t>();
		return n >= min && n <= max;
	};
	if (!json.is_object() || !integerInRange("schema_version", 1, 1) || !integerInRange("bins", 2, 4096) ||
		!integerInRange("passes", 0, std::numeric_limits<int64_t>::max()) || !json.value("live", nlohmann::json()).is_boolean() ||
		!json.value("support", nlohmann::json()).is_number() || !json.value("sigma_ratio", nlohmann::json()).is_number())
		fail("malformed or unsupported histogram state");

	HlGaussCheckpoint saved;
	if (!JsonLoad(json, saved).empty() || !IsValidHistogram(saved.bins, saved.support, saved.sigmaRatio))
		fail("invalid histogram support or smoothing width");
	return saved;
}

bool HlGaussCheckpoint::BeginWrite(const fs::path& folder, bool enabled) {
	if (!enabled && !fs::exists(folder / "HLG.lt") && !fs::exists(folder / "HLG_STATE.json") && !fs::exists(folder / "HLG_OPTIM.lt") &&
		!fs::exists(folder / "HLG_WRITING"))
		return false;
	fs::create_directories(folder);
	std::ofstream marker(folder / "HLG_WRITING");
	if (!marker)
		throw std::runtime_error("Cannot mark HL-Gauss checkpoint save in " + folder.string());
	return true;
}

void HlGaussCheckpoint::FinishWrite(const fs::path& folder, bool enabled, bool optimizer) {
	if (!enabled) {
		fs::remove(folder / "HLG.lt");
		fs::remove(folder / "HLG_STATE.json");
	}

	if (!enabled || !optimizer)
		fs::remove(folder / "HLG_OPTIM.lt");
	fs::remove(folder / "HLG_WRITING");
}
