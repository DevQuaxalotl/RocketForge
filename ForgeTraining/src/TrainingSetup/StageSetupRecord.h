#pragma once

#include <map>
#include <string>

namespace RocketForge {
	/**
	 * Text values by group and name; see TrainingStage::RecordSetup.
	 * A later version that adds a name to a group, or changes a value's wording, makes every recorded segment look changed.
	 * New settings therefore go in a group of their own, which isn't compared until both sides have it.
	 */
	using StageSetupRecord = std::map<std::string, std::map<std::string, std::string>>;
}
