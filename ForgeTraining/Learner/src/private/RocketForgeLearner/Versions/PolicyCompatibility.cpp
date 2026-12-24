#include <RocketForgeLearner/Versions/PolicyCompatibility.h>

#include <RocketForgeLearner/Ratings/SkillTestRuntime.h>

#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketForgeInference/Networks/NetworkSet.h>

#include <RLGymCPP/BallPrediction/ProfiledObsBuilder.h>
#include <RLGymCPP/EnvSet/EnvSet.h>
#include <RLGymCPP/TypeName.h>

#include <typeinfo>

using namespace nlohmann;
using namespace RocketForge;

namespace {
	constexpr const char* MAX_TEAM_SIZE_KEY = "max_team_size";
	constexpr const char* USES_ACTION_MASK_KEY = "uses_action_mask";
	constexpr const char* OBS_BUILDER_KEY = "obs_builder_type";

	json ModelCompatibilityJSON(const Model& model) {
		json j = {};
		j["name"] = model.modelName;
		j["num_inputs"] = model.config.numInputs;
		j["num_outputs"] = model.config.numOutputs;
		j["layer_sizes"] = model.config.layerSizes;
		if (!model.config.denseNormAffine)
			j["dense_norm_affine"] = false;
		if (model.config.encoder)
			JsonSave(*model.config.encoder, j["encoder"]);
		if (model.config.customEncoder)
			JsonSave(*model.config.customEncoder, j["custom_encoder"]);
		j["activation_type"] = (int)model.config.Activation();
		j["add_layer_norm"] = model.config.addLayerNorm;
		j["add_output_layer"] = model.config.addOutputLayer;
		return j;
	}
}

json RocketForge::BuildPolicyCompatibilityJSON(const NetworkSet& models, const RLGC::EnvSetConfig& envSetConfig) {
	json j = {};
	j["schema_version"] = POLICY_COMPATIBILITY_SCHEMA_VERSION;
	j["tick_skip"] = envSetConfig.tickSkip;
	j["action_delay"] = envSetConfig.actionDelay;
	j["game_mode"] = (int)envSetConfig.envCreateCfg.mode;
	j[MAX_TEAM_SIZE_KEY] = envSetConfig.envCreateCfg.maxTeamSize;

	j["models"] = json::array();

	// Saved versions list the policy before the optional shared head.
	if (auto* policy = models.Find(POLICY_MODEL_NAME))
		j["models"].push_back(ModelCompatibilityJSON(*policy));
	if (models.SharedHead())
		j["models"].push_back(ModelCompatibilityJSON(*models.SharedHead()));

	if (envSetConfig.envCreateFn) {
		const int teamSize =
			RS_CLAMP(envSetConfig.envCreateCfg.maxTeamSize > 0 ? envSetConfig.envCreateCfg.maxTeamSize : 1, 1, MAX_SKILL_TEAM_SIZE);
		SkillPolicyEnvironment created = CreateSkillPolicyEnvironment(envSetConfig, teamSize);

		// Every agent's builder comes wrapped in its predictor, which says nothing about what the policy sees.
		const RLGC::ObsBuilder* obsBuilder = created.obsBuilder.get();
		if (const auto* profiled = dynamic_cast<const RLGC::ProfiledObsBuilder*>(obsBuilder))
			obsBuilder = &profiled->Inner();

		j[OBS_BUILDER_KEY] = RLGC::StableTypeName(typeid(*obsBuilder));
		j["action_parser_policy_key"] = created.actionParser->GetPolicyCompatibilityKey();
		j["num_actions"] = created.actionParser->GetActionAmount();
	}

	return j;
}

bool RocketForge::PolicyCompatibilityMatches(const json& saved, const json& current) {
	if (!saved.is_object() || !current.is_object())
		return false;

	json comparedSaved = saved;
	json comparedCurrent = current;

	for (const char* ignoredKey : {MAX_TEAM_SIZE_KEY, USES_ACTION_MASK_KEY}) {
		comparedSaved.erase(ignoredKey);
		comparedCurrent.erase(ignoredKey);
	}

	// Which builder the wrapper held was never recorded, so no save conversion can fill it in.
	const auto savedBuilder = comparedSaved.find(OBS_BUILDER_KEY);

	if (savedBuilder != comparedSaved.end() && *savedBuilder == RLGC::StableTypeName(typeid(RLGC::ProfiledObsBuilder))) {
		comparedSaved.erase(savedBuilder);
		comparedCurrent.erase(OBS_BUILDER_KEY);
	}

	return comparedSaved == comparedCurrent;
}
