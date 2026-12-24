#pragma once

#include <filesystem>
#include <string>

namespace RocketForgeTraining
{
	/**
	 * SHA-256 identity of a checkpoint's weight files (and setup); empty when unreadable.
	 * Byte-identical to the fingerprint the GUI library stores, so existing benchmark libraries and caches stay valid.
	 * Only background display should pass allowCached:
	 * the strict path rehashes and rejects a result when a writer changed the files mid-read.
	 */
	std::string FingerprintCheckpoint(
		const std::filesystem::path& checkpointPath, const std::filesystem::path& trainingSetupPath = {}, bool allowCached = false);

	/**
	 * The identity of a benchmark model that plays with playedSetupJson, a saved agent setup.
	 * It's checkpointFingerprint alone when that is the setup the model was trained with or the trained one is unknown,
	 * so games saved before setups were told apart count as the trained setup's.
	 * Any other setup that plays differently gives the model an identity of its own.
	 * Throws when a setup can't be read.
	 */
	std::string FingerprintModelSetup(
		const std::string& checkpointFingerprint,
		const std::filesystem::path& trainingSetupPath,
		const std::string& playedSetupJson
	);

	/** The checkpoint's part of an identity from FingerprintModelSetup. */
	std::string CheckpointOfModelFingerprint(const std::string& modelFingerprint);
}
