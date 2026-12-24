#include "SaveMigrationSteps.h"

#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <RocketForgeInference/Networks/ModelNames.h>
#include <RocketForgeLearner/Training/InputAffine.h>

#include <torch/script.h>

#include <algorithm>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {
	constexpr const char* STATS_FILE_NAME = "STATS.json";
	constexpr const char* SEGMENT_FILE_NAME = "segment.json";
	constexpr const char* SHARED_HEAD_FILE_NAME = "SHARED_HEAD.lt";
	constexpr const char* CRITIC_TRUNK_FILE_NAME = "CRITIC_TRUNK.lt";

	// Keys of a saved network, as Model.cpp writes them.
	constexpr const char* INPUT_AFFINE_KEY = "entity_input_affine";
	constexpr const char* ENCODER_KEYS[] = {"entity_encoder", "custom_encoder"};

	// A dense network's first layer, plain or gated.
	constexpr const char* FIRST_LAYER_KEYS[] = {"0", "swiglu_0"};

	/** A checkpoint whose training standardized observations, and the transform its networks trained behind. */
	struct ScaledCheckpoint {
		fs::path build;
		std::string segmentId;
		uint64_t timesteps = 0;
		torch::Tensor affine;
	};

	json ReadObject(const RocketForge::SaveConversion& conversion, const fs::path& path) {
		const std::optional<json> value = conversion.ReadJson(path);
		return value && value->is_object() ? *value : json::object();
	}

	/** The limits the run trained with, from the training setup beside an imported model or in a checkpoint's segment. */
	RocketForge::ObsStandardizerConfig SavedLimits(const RocketForge::SaveConversion& conversion, const fs::path& folder) {
		RocketForge::ObsStandardizerConfig limits;
		fs::path setupPath = folder / RocketForge::TrainingSetupSnapshot::FILE_NAME;
		if (!fs::exists(setupPath))
			setupPath = folder.parent_path().parent_path() / RocketForge::TrainingSetupSnapshot::FILE_NAME;

		const json setup = ReadObject(conversion, setupPath);
		if (!setup.contains("hyperparameters") || !setup.at("hyperparameters").is_array())
			return limits;

		for (const json& parameter : setup.at("hyperparameters")) {
			if (!parameter.is_object() || !parameter.contains("value") || !parameter.at("value").is_string())
				continue;

			const std::string name = parameter.value("name", std::string());
			const std::string value = parameter.at("value").get<std::string>();
			if (name == "Min Obs STD")
				RocketForge::TryParseOverrideFloat(value, limits.minStd);
			else if (name == "Max Obs Mean Range")
				RocketForge::TryParseOverrideFloat(value, limits.maxMeanRange);
		}

		return limits;
	}

	std::optional<ScaledCheckpoint> ReadScaledCheckpoint(const RocketForge::SaveConversion& conversion, const fs::path& folder) {
		const json stats = ReadObject(conversion, folder / RocketForge::RUNNING_STATS_FILE_NAME);
		if (!stats.contains("obs_stat") || !stats.at("obs_stat").is_object())
			return std::nullopt;

		ScaledCheckpoint checkpoint;
		checkpoint.affine = RocketForge::InputAffineFromSavedStats(stats.at("obs_stat"), SavedLimits(conversion, folder));
		if (!checkpoint.affine.defined())
			return std::nullopt;

		checkpoint.build = conversion.EnclosingBuild(folder);
		checkpoint.timesteps = stats.value("total_timesteps", uint64_t(0));
		const json segment = ReadObject(conversion, folder.parent_path().parent_path() / SEGMENT_FILE_NAME);
		checkpoint.segmentId = segment.value("segment_id", std::string());
		return checkpoint;
	}

	/**
	 * The transform for a recent version or benchmark, which saves no statistics of its own:
	 * that of the checkpoint nearest to it in time, in the segment it came from.
	 */
	torch::Tensor NearestAffine(
		const RocketForge::SaveConversion& conversion,
		const fs::path& folder,
		const std::vector<ScaledCheckpoint>& checkpoints
	) {
		const fs::path build = conversion.EnclosingBuild(folder);
		const json stats = ReadObject(conversion, folder / STATS_FILE_NAME);
		if (build.empty() || !stats.contains("timesteps") || !stats.at("timesteps").is_number_unsigned())
			return {};

		const uint64_t timesteps = stats.at("timesteps").get<uint64_t>();
		std::string segmentId = stats.value("source_version_id", std::string());

		// Older versions name their segment only in their folder, such as v1.00_8000, with the id it had when they were saved.
		if (segmentId.empty()) {
			const std::string folderName = folder.filename().string();
			segmentId = RocketForge::RenamedSegmentId(conversion, build, folderName.substr(0, folderName.find('_')));
		}

		torch::Tensor nearest;
		uint64_t nearestDistance = 0;

		for (const ScaledCheckpoint& checkpoint : checkpoints) {
			if (checkpoint.build != build || checkpoint.segmentId != segmentId)
				continue;

			const uint64_t distance =
				checkpoint.timesteps > timesteps ? checkpoint.timesteps - timesteps : timesteps - checkpoint.timesteps;

			if (!nearest.defined() || distance < nearestDistance) {
				nearest = checkpoint.affine;
				nearestDistance = distance;
			}
		}

		return nearest;
	}

	/** The networks in folder that read the observation itself rather than another network's features. */
	std::vector<fs::path> ObservationNetworks(const fs::path& folder) {
		if (fs::exists(folder / SHARED_HEAD_FILE_NAME))
			return {folder / SHARED_HEAD_FILE_NAME};

		std::vector<fs::path> networks = {folder / RocketForge::POLICY_FILE_NAME};

		if (fs::exists(folder / CRITIC_TRUNK_FILE_NAME)) {
			networks.push_back(folder / CRITIC_TRUNK_FILE_NAME);
			return networks;
		}

		for (int index = 1;; ++index) {
			const fs::path critic = folder / (index == 1 ? "CRITIC.lt" : "CRITIC" + std::to_string(index) + ".lt");
			if (!fs::exists(critic))
				return networks;
			networks.push_back(critic);
		}
	}

	struct SavedNetwork {
		fs::path path;
		torch::jit::Module module;

		bool HasEncoder() const {
			return std::any_of(std::begin(ENCODER_KEYS), std::end(ENCODER_KEYS), [&](const char* key) { return module.hasattr(key); });
		}

		/** How many values a dense network's first layer takes, or 0 when the file holds no such layer. */
		int64_t InputWidth() const {
			for (const char* key : FIRST_LAYER_KEYS) {
				if (!module.hasattr(key) || !module.attr(key).isModule())
					continue;

				const torch::jit::Module layer = module.attr(key).toModule();
				if (layer.hasattr("weight"))
					return layer.attr("weight").toTensor().size(1);
			}

			return 0;
		}
	};

	/** The networks in folder that read the observation, or none when one of them can't be loaded or converted. */
	std::vector<SavedNetwork> LoadDenseNetworks(const fs::path& folder) {
		std::vector<SavedNetwork> networks;

		for (const fs::path& path : ObservationNetworks(folder)) {
			SavedNetwork network = {.path = path};

			try {
				network.module = torch::jit::load(path.string(), torch::kCPU);
			} catch (const std::exception&) {
				// Nothing can play a network that doesn't load, so its error belongs to whoever tries to.
				return {};
			}

			// Beside an encoder, a dense network standardizes only part of the observation, and those builds saved that transform.
			if (network.HasEncoder())
				return {};
			networks.push_back(std::move(network));
		}

		return networks;
	}

	void AddAffine(RocketForge::SaveConversion& conversion, std::vector<SavedNetwork>& networks, const torch::Tensor& affine) {
		for (SavedNetwork& network : networks) {
			if (network.module.hasattr(INPUT_AFFINE_KEY) || network.InputWidth() != affine.size(1))
				continue;

			conversion.BackUp(network.path);
			network.module.register_buffer(INPUT_AFFINE_KEY, affine.clone());
			const fs::path temp = network.path.string() + ".converting";
			network.module.save(temp.string());
			RocketForge::RenameSave(temp, network.path);
			conversion.RecordChange(network.path);
		}
	}
}

void RocketForge::MigrateObservationScaling(SaveConversion& conversion) {
	std::vector<ScaledCheckpoint> checkpoints;
	const std::vector<fs::path> folders = conversion.FoldersHolding(POLICY_FILE_NAME);

	for (const fs::path& folder : folders) {
		const std::optional<ScaledCheckpoint> checkpoint = ReadScaledCheckpoint(conversion, folder);
		if (!checkpoint)
			continue;

		std::vector<SavedNetwork> networks = LoadDenseNetworks(folder);
		if (networks.empty())
			continue;

		AddAffine(conversion, networks, checkpoint->affine);
		checkpoints.push_back(*checkpoint);
	}

	if (checkpoints.empty())
		return;

	for (const fs::path& folder : folders) {
		if (fs::exists(folder / RUNNING_STATS_FILE_NAME))
			continue;

		const torch::Tensor affine = NearestAffine(conversion, folder, checkpoints);
		if (!affine.defined())
			continue;

		std::vector<SavedNetwork> networks = LoadDenseNetworks(folder);
		AddAffine(conversion, networks, affine);
	}
}
