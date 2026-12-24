#pragma once

#include <string>

namespace RocketForge {
	/** These names are also the stems of saved model and optimizer files. */
	inline constexpr const char* POLICY_MODEL_NAME = "policy";
	inline constexpr const char* SHARED_HEAD_MODEL_NAME = "shared_head";
	inline constexpr const char* CRITIC_MODEL_NAME = "critic";
	inline constexpr const char* VALUE_TRUNK_MODEL_NAME = "critic_trunk";
	inline constexpr const char* GOAL_CRITIC_MODEL_NAME = "goal_critic";
	inline constexpr const char* AUX_CRITIC_MODEL_NAME = "aux_critic";
	inline constexpr const char* HISTOGRAM_MODEL_NAME = "hlg";
	inline constexpr const char* REACH_PHI_MODEL_NAME = "reach_phi";
	inline constexpr const char* REACH_PHI_POLICY_MODEL_NAME = "reach_phi_policy";
	inline constexpr const char* REACH_PHI_CRITIC_MODEL_NAME = "reach_phi_critic";
	inline constexpr const char* REACH_PSI_BALL_MODEL_NAME = "reach_psi_ball";
	inline constexpr const char* REACH_PSI_CAR_MODEL_NAME = "reach_psi_car";
	inline constexpr const char* REACH_PSI_CARSTATE_MODEL_NAME = "reach_psi_carstate";

	/** Saved files in a checkpoint folder that code outside their owner looks for by name. */
	inline constexpr const char* POLICY_FILE_NAME = "POLICY.lt";
	inline constexpr const char* RUNNING_STATS_FILE_NAME = "RUNNING_STATS.json";
	inline constexpr const char* TRANSFER_OPTIMIZER_FILE_NAME = "TRANSFER_ADAM.lt";
	inline constexpr const char* PPG_AUX_BUFFER_FILE_NAME = "PPG_AUX_BUFFER.lt";

	inline std::string CriticNetworkName(int index) {
		return index == 0 ? CRITIC_MODEL_NAME : CRITIC_MODEL_NAME + std::to_string(index + 1);
	}
}
