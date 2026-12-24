#include "SaveMigrationSteps.h"

#include <torch/serialize/input-archive.h>
#include <torch/serialize/output-archive.h>

#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using torch::serialize::InputArchive;
using torch::serialize::OutputArchive;

namespace {
	constexpr const char* OPTIMIZER_FILE_SUFFIX = "_OPTIM.lt";
	constexpr const char* WIENER_VERSION_KEY = "wiener_version";
	constexpr const char* PENDING_COUNT_KEY = "pending_count_v1";

	// The keys of a WienerAdam archive, as WienerAdamCheckpoint.cpp writes them.
	constexpr const char* ARCHIVE_VALUE_KEYS[] = {WIENER_VERSION_KEY, "parameters", "measurements", "horizon", "lag"};
	constexpr const char* ENTRY_VALUE_KEYS[] = {"shape", "steps", "samples"};
	constexpr const char* ENTRY_TENSOR_KEYS[] = {"first", "second", "mean_a", "mean_b", "left_noise", "right_noise", "energy", "variance"};

	c10::IValue ReadValue(InputArchive& archive, const char* key) {
		c10::IValue value;
		archive.read(key, value);
		return value;
	}

	/** True for a WienerAdam archive saved before the lag queue was persisted, whose entries have no pending count. */
	bool LacksLagQueue(InputArchive& saved) {
		c10::IValue version;
		if (!saved.try_read(WIENER_VERSION_KEY, version))
			return false;

		InputArchive entry;
		c10::IValue pending;
		return saved.try_read("0", entry) && !entry.try_read(PENDING_COUNT_KEY, pending);
	}

	/** The queue of such an archive was empty on resume, so an explicit count of zero restores the same state. */
	void AddEmptyLagQueue(InputArchive& saved, const fs::path& path) {
		OutputArchive converted;
		for (const char* key : ARCHIVE_VALUE_KEYS)
			converted.write(key, ReadValue(saved, key));

		const int64_t parameters = ReadValue(saved, "parameters").toInt();

		for (int64_t i = 0; i < parameters; ++i) {
			InputArchive entry;
			saved.read(std::to_string(i), entry);

			OutputArchive convertedEntry;
			for (const char* key : ENTRY_VALUE_KEYS)
				convertedEntry.write(key, ReadValue(entry, key));

			convertedEntry.write(PENDING_COUNT_KEY, int64_t(0));

			for (const char* key : ENTRY_TENSOR_KEYS) {
				torch::Tensor tensor;
				if (entry.try_read(key, tensor))
					convertedEntry.write(key, tensor);
			}

			converted.write(std::to_string(i), convertedEntry);
		}

		const fs::path temp = path.string() + ".converting";
		converted.save_to(temp.string());
		RocketForge::RenameSave(temp, path);
	}
}

void RocketForge::MigrateOptimizerArchives(SaveConversion& conversion) {
	for (const fs::path& path : conversion.FilesWithExtension(".lt")) {
		if (!path.filename().string().ends_with(OPTIMIZER_FILE_SUFFIX))
			continue;

		// An archive that doesn't load is left alone: training resets that optimizer when it can't restore it, as it always has.
		InputArchive saved;

		try {
			saved.load_from(path.string(), torch::kCPU);
		} catch (const std::exception&) {
			continue;
		}

		try {
			if (!LacksLagQueue(saved))
				continue;

			conversion.BackUp(path);
			AddEmptyLagQueue(saved, path);
			conversion.RecordChange(path);
		} catch (const std::exception& error) {
			throw std::runtime_error(conversion.Relative(path) + ": " + error.what());
		}
	}
}
