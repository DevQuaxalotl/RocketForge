#pragma once

#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketSim/GameMode.h>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace RocketForge {

	/** File name for multi-mode RLBot model routing manifests. */
	inline constexpr const char* RLBOT_MODEL_ROUTING_FILE_NAME = "model_routing.json";

	/** Canonical display and config names for RocketSim game modes. */
	extern const EnumNames<RocketSim::GameMode> GAME_MODE_NAMES;

	/** Parses a game mode name case-insensitively (also accepts "void" and "the_void"). */
	bool TryParseGameMode(const std::string& text, RocketSim::GameMode& out);

	/** Returns the display name for a RocketSim game mode. */
	std::string FormatGameModeName(RocketSim::GameMode mode);

	/**
	 * Matches our team's size against the opposing team's size.
	 * A size of 0 acts as a wildcard ("X") matching any positive player count.
	 */
	struct RLBotTeamSizePattern {
		int ownTeamSize = 0;
		int otherTeamSize = 0;

		/** True when both team sizes are wildcards. */
		bool IsWildcard() const { return ownTeamSize == 0 && otherTeamSize == 0; }

		/** True when the pattern matches a live match with the given own and opponent counts. */
		bool Matches(int own, int other) const;

		/** Formats as "Any", "1v1", "1v3", "1vX", "Xv2", etc. */
		std::string Format() const;

		/** Parses strings such as "1v1", "1v3", "1vX", "Xv2", "*v*", or "Any". */
		static bool TryParse(const std::string& text, RLBotTeamSizePattern& out, std::string* error = nullptr);

		bool operator==(const RLBotTeamSizePattern&) const = default;
	};

	/** One model target referenced by one or more routing rules. */
	struct RLBotModelEntry {
		/** Unique key referenced by routes and defaultModelId. */
		std::string id;

		/** Human-readable description logged when this model is selected. */
		std::string label;

		/** Registered agent name for this model; empty uses the runner's selected agent. */
		std::string agentName;

		/** Path to the checkpoint folder (absolute, or relative to model_routing.json). */
		std::string modelDir;

		/** Optional path to agent_setup.json (absolute, or relative to model_routing.json). */
		std::string agentSetupPath;

		void Serialize(JsonArchive& ar);
	};

	/** Serializes the shared (game_mode, team_sizes) matcher fields for routing configs and export metadata. */
	void SerializeRLBotRouteMatcher(
		JsonArchive& ar,
		std::optional<RocketSim::GameMode>& gameMode,
		int& ownTeamSize,
		int& otherTeamSize
	);

	/** Maps a game mode and team-size pattern to one RLBotModelEntry. */
	struct RLBotModelRoute {
		/** Unset matches any game mode. */
		std::optional<RocketSim::GameMode> gameMode;

		/** 0 matches any own team size. */
		int ownTeamSize = 0;

		/** 0 matches any opponent team size. */
		int otherTeamSize = 0;

		/** References RLBotModelEntry::id. */
		std::string modelId;

		/** True when this route matches the given game mode and team sizes. */
		bool Matches(RocketSim::GameMode mode, int own, int other) const;

		/** Higher scores win when multiple routes match; exact mode > exact own > exact opponent. */
		int SpecificityScore() const;

		/** Human-readable summary such as "Soccar 1v1", "Soccar 1vX", or "Any". */
		std::string DescribeMatchup() const;

		void Serialize(JsonArchive& ar);
	};

	/**
	 * Multi-mode model routing manifest read by the RLBot runner.
	 * Maps (game mode, own team size, opponent team size) to a model entry with an explicit default fallback.
	 */
	struct RLBotModelRoutingConfig {
		int schemaVersion = 1;
		std::string defaultModelId;
		std::vector<RLBotModelEntry> models;
		std::vector<RLBotModelRoute> routes;

		void Serialize(JsonArchive& ar);

		/** Returns the model entry with the given id, or nullptr if absent. */
		const RLBotModelEntry* FindModel(const std::string& modelId) const;

		/**
		 * Selects the most specific matching route's model, falling back to defaultModelId.
		 * Ties in specificity go to the earlier route in routes.
		 */
		const RLBotModelEntry* Resolve(RocketSim::GameMode mode, int ownTeamSize, int otherTeamSize) const;

		/** Empty when valid; otherwise explains why the routing manifest cannot be used. */
		std::string Validate() const;
	};

	/** Reads and validates a model_routing.json file, throwing std::runtime_error on failure. */
	RLBotModelRoutingConfig LoadRLBotModelRouting(const std::filesystem::path& path);

	/** Validates and writes a model_routing.json file, throwing std::runtime_error on failure. */
	void SaveRLBotModelRouting(const RLBotModelRoutingConfig& config, const std::filesystem::path& path);

}
