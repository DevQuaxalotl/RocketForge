#include <RocketForgeLearner/Opponents/StaticSelectionKey.h>

std::string RocketForge::MakeStaticSelectionKey(
	const std::string& sourceAgent,
	const std::string& sourceBuild,
	const std::string& sourceStage,
	const std::string& sourceVersionId
) {
	const std::string buildName = sourceBuild.empty() ? DEFAULT_BUILD_NAME : sourceBuild;
	return sourceAgent + "\n" + buildName + "\n" + sourceStage + "\n" + sourceVersionId;
}
