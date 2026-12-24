#include <RocketForgeInference/Agents/RLBotModelRouting.h>

#include <cctype>
#include <charconv>
#include <set>
#include <stdexcept>

using namespace std;

namespace RocketForge {

	namespace {
		string Trim(const string& text) {
			const size_t first = text.find_first_not_of(" \t\r\n");
			if (first == string::npos)
				return {};

			const size_t last = text.find_last_not_of(" \t\r\n");
			return text.substr(first, last - first + 1);
		}

		string Lower(const string& text) {
			string out = Trim(text);
			for (char& ch : out)
				ch = static_cast<char>(tolower(static_cast<unsigned char>(ch)));

			return out;
		}

		bool ParseTeamSide(const string& raw, int& out) {
			const string token = Lower(raw);
			if (token == "x" || token == "*" || token == "any") {
				out = 0;
				return true;
			}

			int value = 0;
			const auto [ptr, ec] = from_chars(token.data(), token.data() + token.size(), value);
			if (ec != errc() || ptr != token.data() + token.size() || value <= 0)
				return false;

			out = value;
			return true;
		}
	}

	const EnumNames<RocketSim::GameMode> GAME_MODE_NAMES = {{
		{RocketSim::GameMode::SOCCAR, "Soccar"},
		{RocketSim::GameMode::HOOPS, "Hoops"},
		{RocketSim::GameMode::HEATSEEKER, "Heatseeker"},
		{RocketSim::GameMode::SNOWDAY, "Snowday"},
		{RocketSim::GameMode::DROPSHOT, "Dropshot"},
		{RocketSim::GameMode::THE_VOID, "The Void"},
	}};

	bool TryParseGameMode(const string& text, RocketSim::GameMode& out) {
		const string lowered = Lower(text);
		if (lowered.empty())
			return false;

		if (lowered == "void" || lowered == "the_void") {
			out = RocketSim::GameMode::THE_VOID;
			return true;
		}

		for (const auto& [mode, name] : GAME_MODE_NAMES.entries) {
			if (Lower(name) == lowered) {
				out = mode;
				return true;
			}
		}

		return false;
	}

	string FormatGameModeName(RocketSim::GameMode mode) {
		if (const char* name = GAME_MODE_NAMES.NameOf(mode))
			return name;

		return to_string(static_cast<int>(mode));
	}

	bool RLBotTeamSizePattern::Matches(int own, int other) const {
		if (own <= 0 || other <= 0)
			return false;

		if (ownTeamSize > 0 && own != ownTeamSize)
			return false;

		if (otherTeamSize > 0 && other != otherTeamSize)
			return false;

		return true;
	}

	string RLBotTeamSizePattern::Format() const {
		if (IsWildcard())
			return "Any";

		const string ownText = ownTeamSize > 0 ? to_string(ownTeamSize) : "X";
		const string otherText = otherTeamSize > 0 ? to_string(otherTeamSize) : "X";
		return ownText + "v" + otherText;
	}

	bool RLBotTeamSizePattern::TryParse(const string& text, RLBotTeamSizePattern& out, string* error) {
		const string lowered = Lower(text);

		if (lowered.empty()) {
			if (error)
				*error = "team size pattern cannot be empty (use e.g. 1v1, 2v2, 1v3, 1vX, or Any)";
			return false;
		}

		if (lowered == "any" || lowered == "*" || lowered == "x") {
			out = {0, 0};
			return true;
		}

		const size_t separator = lowered.find('v');

		if (separator == string::npos || lowered.find('v', separator + 1) != string::npos) {
			if (error)
				*error = "expected '<own>v<other>' (such as 1v1, 1v3, 1vX, Xv2) or 'Any', got '" + text + "'";
			return false;
		}

		RLBotTeamSizePattern parsed = {};

		if (!ParseTeamSide(lowered.substr(0, separator), parsed.ownTeamSize) ||
			!ParseTeamSide(lowered.substr(separator + 1), parsed.otherTeamSize)) {
			if (error)
				*error = "each side of '" + text + "' must be a positive integer or 'X'/'*'";
			return false;
		}

		out = parsed;
		return true;
	}

	void RLBotModelEntry::Serialize(JsonArchive& ar) {
		ar.RequiredField("id", id);
		ar.Field("label", label);
		ar.Field("agent_name", agentName);
		ar.RequiredField("model_dir", modelDir);
		ar.Field("agent_setup", agentSetupPath);
	}

	bool RLBotModelRoute::Matches(RocketSim::GameMode mode, int own, int other) const {
		if (gameMode.has_value() && *gameMode != mode)
			return false;

		const RLBotTeamSizePattern pattern{ownTeamSize, otherTeamSize};
		return pattern.Matches(own, other);
	}

	int RLBotModelRoute::SpecificityScore() const {
		int score = 0;
		if (gameMode.has_value())
			score += 8;
		if (ownTeamSize > 0)
			score += 4;
		if (otherTeamSize > 0)
			score += 2;

		return score;
	}

	string RLBotModelRoute::DescribeMatchup() const {
		const string modeText = gameMode.has_value() ? FormatGameModeName(*gameMode) : "Any";
		const RLBotTeamSizePattern pattern{ownTeamSize, otherTeamSize};
		if (!gameMode.has_value() && pattern.IsWildcard())
			return "Any";

		return modeText + " " + pattern.Format();
	}

	void SerializeRLBotRouteMatcher(
		JsonArchive& ar,
		optional<RocketSim::GameMode>& gameMode,
		int& ownTeamSize,
		int& otherTeamSize
	) {
		if (ar.IsSaving()) {
			string modeText = gameMode.has_value() ? FormatGameModeName(*gameMode) : "Any";
			ar.Field("game_mode", modeText);

			string patternText = RLBotTeamSizePattern{ownTeamSize, otherTeamSize}.Format();
			ar.Field("team_sizes", patternText);
			return;
		}

		if (ar.Contains("game_mode")) {
			const nlohmann::json& node = ar.RawLoad()->at("game_mode");

			if (node.is_null()) {
				gameMode.reset();
			} else if (node.is_string()) {
				const string text = Trim(node.get<string>());

				if (text.empty() || Lower(text) == "any" || text == "*") {
					gameMode.reset();
				} else {
					RocketSim::GameMode parsed = RocketSim::GameMode::SOCCAR;
					if (TryParseGameMode(text, parsed))
						gameMode = parsed;
					else
						ar.FieldError("game_mode", "unknown game mode '" + text + "'");
				}
			} else {
				ar.FieldError("game_mode", "expected a game mode name or 'Any'");
			}
		}

		if (ar.Contains("team_sizes")) {
			const nlohmann::json& node = ar.RawLoad()->at("team_sizes");

			if (!node.is_string()) {
				ar.FieldError("team_sizes", "expected a team size pattern string such as '1v1', '1vX', or 'Any'");
			} else {
				RLBotTeamSizePattern parsed = {};
				string parseError;

				if (RLBotTeamSizePattern::TryParse(node.get<string>(), parsed, &parseError)) {
					ownTeamSize = parsed.ownTeamSize;
					otherTeamSize = parsed.otherTeamSize;
				} else {
					ar.FieldError("team_sizes", parseError);
				}
			}
		} else {
			ar.Field("own_team_size", ownTeamSize, 0);
			ar.Field("other_team_size", otherTeamSize, 0);
		}
	}

	void RLBotModelRoute::Serialize(JsonArchive& ar) {
		SerializeRLBotRouteMatcher(ar, gameMode, ownTeamSize, otherTeamSize);
		ar.RequiredField("model_id", modelId);
	}

	void RLBotModelRoutingConfig::Serialize(JsonArchive& ar) {
		ar.Field("schema_version", schemaVersion, 1);
		ar.RequiredField("default_model", defaultModelId);
		ar.Field("models", models);
		ar.Field("routes", routes);
	}

	const RLBotModelEntry* RLBotModelRoutingConfig::FindModel(const string& modelId) const {
		for (const RLBotModelEntry& entry : models) {
			if (entry.id == modelId)
				return &entry;
		}

		return nullptr;
	}

	const RLBotModelEntry* RLBotModelRoutingConfig::Resolve(RocketSim::GameMode mode, int ownTeamSize, int otherTeamSize) const {
		const RLBotModelRoute* bestRoute = nullptr;
		int bestScore = -1;

		for (const RLBotModelRoute& route : routes) {
			if (!route.Matches(mode, ownTeamSize, otherTeamSize))
				continue;

			const int score = route.SpecificityScore();
			if (score > bestScore) {
				bestScore = score;
				bestRoute = &route;
			}
		}

		if (bestRoute) {
			if (const RLBotModelEntry* entry = FindModel(bestRoute->modelId))
				return entry;
		}

		return FindModel(defaultModelId);
	}

	string RLBotModelRoutingConfig::Validate() const {
		if (schemaVersion != 1)
			return "Unsupported model routing schema_version: " + to_string(schemaVersion);

		if (models.empty())
			return "Model routing manifest must define at least one model.";

		set<string> seenIds;

		for (const RLBotModelEntry& entry : models) {
			if (entry.id.empty())
				return "Every model entry in model_routing.json must have a non-empty id.";

			if (!seenIds.insert(entry.id).second)
				return "Duplicate model id in model_routing.json: '" + entry.id + "'";

			if (entry.modelDir.empty())
				return "Model entry '" + entry.id + "' must specify model_dir.";
		}

		if (defaultModelId.empty())
			return "Model routing manifest must specify default_model.";

		if (!FindModel(defaultModelId))
			return "default_model '" + defaultModelId + "' is not listed in models.";

		for (size_t i = 0; i < routes.size(); ++i) {
			const RLBotModelRoute& route = routes[i];
			if (route.ownTeamSize < 0 || route.otherTeamSize < 0)
				return "Route #" + to_string(i + 1) + " has a negative team size.";

			if (!FindModel(route.modelId))
				return "Route #" + to_string(i + 1) + " references unknown model_id '" + route.modelId + "'.";
		}

		return {};
	}

	RLBotModelRoutingConfig LoadRLBotModelRouting(const filesystem::path& path) {
		RLBotModelRoutingConfig config = {};
		vector<JsonError> errors;

		if (!JsonLoadFromFile(path, config, errors) || !errors.empty()) {
			string joined;
			for (const string& line : FormatJsonErrors(errors)) {
				if (!joined.empty())
					joined += "; ";
				joined += line;
			}
			throw runtime_error("Failed to load model routing config " + path.string() + ": " + joined);
		}

		const string validationError = config.Validate();
		if (!validationError.empty())
			throw runtime_error("Invalid model routing config " + path.string() + ": " + validationError);

		return config;
	}

	void SaveRLBotModelRouting(const RLBotModelRoutingConfig& config, const filesystem::path& path) {
		const string validationError = config.Validate();
		if (!validationError.empty())
			throw runtime_error("Invalid model routing config: " + validationError);

		string error;
		if (!JsonSaveToFile(config, path, &error))
			throw runtime_error("Failed to save model routing config " + path.string() + ": " + error);
	}

}
