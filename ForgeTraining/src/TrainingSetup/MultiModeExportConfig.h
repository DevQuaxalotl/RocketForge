#pragma once

#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketSim/GameMode.h>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace RocketForgeTraining {

	/** The folder in an agent's Models folder that holds its local multi-mode RLBot exports. */
	inline constexpr const char* RLBOT_MULTI_MODE_FOLDER_NAME = "rlbot_multi_mode";

	/** What a multi-mode export was made from: a MultiModeExportSpec and its names. */
	inline constexpr const char* RLBOT_MULTI_MODE_META_FILE_NAME = "export_meta.json";

	/** Identifies one saved training segment to include in a multi-mode RLBot export. */
	struct ExportSegmentRef {
		std::string buildName;
		std::string versionId;

		bool IsEmpty() const { return buildName.empty() || versionId.empty(); }

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.RequiredField("build", buildName);
			ar.RequiredField("segment", versionId);
		}

		bool operator==(const ExportSegmentRef&) const = default;
	};

	/** Maps a game mode and own-vs-opponent team-size pattern (0 = wildcard X) to a saved segment. */
	struct MultiModeExportRoute {
		/** Unset matches any game mode. */
		std::optional<RocketSim::GameMode> gameMode;

		/** 0 matches any own team size. */
		int ownTeamSize = 0;

		/** 0 matches any opponent team size. */
		int otherTeamSize = 0;

		ExportSegmentRef segment;

		void Serialize(RocketForge::JsonArchive& ar) {
			RocketForge::SerializeRLBotRouteMatcher(ar, gameMode, ownTeamSize, otherTeamSize);
			ar.Field("segment", segment);
		}

		bool operator==(const MultiModeExportRoute&) const = default;
	};

	/** Routing specification shared by local multi-mode RLBot exports and multi-mode submittal packages. */
	struct MultiModeExportSpec {
		/** Fallback segment used when no specific route matches a live match. */
		ExportSegmentRef defaultSegment;

		/** Mode and team-size routes evaluated by specificity before falling back to defaultSegment. */
		std::vector<MultiModeExportRoute> routes;

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.Field("default_segment", defaultSegment);
			ar.Field("routes", routes);
		}

		bool operator==(const MultiModeExportSpec&) const = default;
	};

	/** Summary of a local multi-mode RLBot export saved under an agent's Models/rlbot_multi_mode/ folder. */
	struct LocalMultiModeRLBotExportInfo {
		std::string exportName;
		std::string folderName;
		std::string botName;
		std::filesystem::path exportRoot;
		std::filesystem::path discoveryBotToml;
		MultiModeExportSpec spec;
	};

}
