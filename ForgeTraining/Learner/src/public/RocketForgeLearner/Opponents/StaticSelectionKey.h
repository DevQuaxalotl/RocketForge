#pragma once

#include <string>

namespace RocketForge {

	/** Build used when settings or saved metadata name none. */
	inline constexpr const char* DEFAULT_BUILD_NAME = "V1";

	/**
	 * Key that names one static opponent or skill reference, shared by the selection files and the learner that loads them.
	 * An empty sourceBuild stands for DEFAULT_BUILD_NAME.
	 */
	std::string MakeStaticSelectionKey(
		const std::string& sourceAgent,
		const std::string& sourceBuild,
		const std::string& sourceStage,
		const std::string& sourceVersionId
	);
}
