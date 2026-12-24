#include "DefaultAction.h"

#include <algorithm>

namespace {
	// A turtled car rests upside down near the floor.
	constexpr float TURTLE_MAX_HEIGHT = 60.f;
	constexpr float TURTLE_MAX_UP_Z = -0.9f;
}

RLGC::DefaultAction::DefaultAction() {
	constexpr float
		// Boolean input
		R_B[] = { 0, 1 },

		R_F[] = { -1, 0, 1 };

	// TODO: Use std permutations here or whatever			

	// Ground
	for (float throttle : R_F) {
		for (float steer : R_F) {
			for (float boost : R_B) {
				for (float handbrake : R_B) {
					// Prevent useless throttle when boosting
					if (boost == 1 && throttle != 1)
						continue;

					actions.push_back(
						{
							throttle, steer, 0, steer, 0, 0, boost, handbrake
						}
					);
				}
			}
		}
	}

	int numGroundActions = actions.size();

	// Aerial
	for (float pitch : R_F) {
		for (float yaw : R_F) {
			for (float roll : R_F) {
				for (float jump : R_B) {
					for (float boost : R_B) {
						// Only need roll for sideflip
						if (jump == 1 && yaw != 0)
							continue;

						// Duplicate with ground
						if (pitch == roll && roll == jump && jump == 0)
							continue;

						// Enable handbrake for potential wavedashes
						float handbrake = (jump == 1) && (pitch != 0 || yaw != 0 || roll != 0);

						actions.push_back(
							{
								boost, yaw, pitch, yaw, roll, jump, boost, handbrake
							}
						);
					}
				}
			}
		}
	}

	groundMask.resize(actions.size());
	jumpMask.resize(actions.size());
	boostMask.resize(actions.size());

	for (int i = 0; i < actions.size(); i++) {
		Action& action = actions[i];

		if (action.jump)
			jumpMask[i] = true;

		if (action.boost)
			boostMask[i] = true;

		if (i < numGroundActions)
			groundMask[i] = true;
	}

	BuildMasks();
}

std::vector<uint8_t> RLGC::DefaultAction::GetActionMask(const Player& player, const GameState& state) {
	std::vector<uint8_t> result;
	GetActionMaskInto(player, state, result);
	return result;
}

void RLGC::DefaultAction::GetActionMaskInto(const Player& player, const GameState& state, std::vector<uint8_t>& result) {
	int maskIdx = (player.isOnGround ? 1 : 0) | (player.boost != 0 ? 2 : 0) | ((player.HasFlipOrJump() || IsTurtled(player)) ? 4 : 0);
	const std::vector<uint8_t>& cached = cachedMasks[maskIdx];
	result.resize(cached.size());
	std::copy(cached.begin(), cached.end(), result.begin());
}

bool RLGC::DefaultAction::AirUsesGroundAction(const Action& action) const {
	return action.throttle == action.boost && (action.yaw == 0 || action.handbrake == 0);
}

bool RLGC::DefaultAction::IsTurtled(const Player& player) const {
	return !player.isOnGround && player.pos.z >= 0.f && player.pos.z <= TURTLE_MAX_HEIGHT && player.rotMat.up.z < TURTLE_MAX_UP_Z;
}

std::vector<uint8_t> RLGC::DefaultAction::CombineMasks(bool onGround, bool hasBoost, bool canJump) const {
	const std::vector<uint8_t>& movementMask = onGround ? groundMask : airMask;
	std::vector<uint8_t> result(actions.size(), false);

	for (int i = 0; i < actions.size(); i++) {
		const bool eligible = movementMask[i] || (canJump && jumpMask[i]);
		result[i] = eligible && (hasBoost || !boostMask[i]);
	}

	return result;
}

void RLGC::DefaultAction::BuildMasks() {
	// Air actions without a jump, plus the ground actions they skip as duplicates.
	airMask.resize(actions.size());
	for (int i = 0; i < actions.size(); i++)
		airMask[i] = groundMask[i] ? AirUsesGroundAction(actions[i]) : !actions[i].jump;

	for (int onGround = 0; onGround <= 1; onGround++) {
		for (int hasBoost = 0; hasBoost <= 1; hasBoost++) {
			for (int canJump = 0; canJump <= 1; canJump++) {
				int maskIdx = onGround | (hasBoost << 1) | (canJump << 2);
				cachedMasks[maskIdx] = CombineMasks(onGround != 0, hasBoost != 0, canJump != 0);
			}
		}
	}
}

RLGC::DefaultActionV1::DefaultActionV1() {
	BuildMasks();
}

std::string RLGC::DefaultActionV1::GetPolicyCompatibilityKey() {
	return StableTypeName(typeid(DefaultAction));
}

bool RLGC::DefaultActionV1::AirUsesGroundAction(const Action& action) const {
	return action.throttle == action.boost && (action.yaw != 0) == (action.handbrake != 0);
}

bool RLGC::DefaultActionV1::IsTurtled(const Player& player) const {
	return player.worldContact.hasContact && player.worldContact.contactNormal.z > 0.9f;
}

std::vector<uint8_t> RLGC::DefaultActionV1::CombineMasks(bool onGround, bool hasBoost, bool canJump) const {
	const std::vector<uint8_t>& movementMask = onGround ? groundMask : airMask;
	std::vector<uint8_t> result(actions.size(), false);

	for (int i = 0; i < actions.size(); i++) {
		bool allowed = movementMask[i];
		if (!hasBoost && boostMask[i])
			allowed = false;

		if (canJump && jumpMask[i])
			allowed = true;

		result[i] = allowed;
	}

	return result;
}
