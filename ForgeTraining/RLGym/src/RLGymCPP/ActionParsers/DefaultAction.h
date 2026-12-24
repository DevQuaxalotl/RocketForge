#pragma once
#include "ActionParser.h"

#include <array>

namespace RLGC {

	/** Actions match DiscreteAction in RLGymPPO_CPP and lookup_act.py in Python RLGym, but also has action masking. */
	class DefaultAction : public ActionParser {
	public:

		std::vector<Action> actions;
		std::vector<uint8_t> groundMask, airMask, jumpMask, boostMask;
		std::array<std::vector<uint8_t>, 8> cachedMasks;

		DefaultAction();

		virtual Action ParseAction(int index, const Player& player, const GameState& state) override {
			return actions[index];
		}

		virtual int GetActionAmount() override {
			return actions.size();
		}

		virtual bool UsesActionMask() override {
			return true;
		}

		virtual std::vector<uint8_t> GetActionMask(const Player& player, const GameState& state) override;
		virtual void GetActionMaskInto(const Player& player, const GameState& state, std::vector<uint8_t>& out) override;

	protected:
		/**
		 * Whether an airborne car may use a ground action, since the air actions skip the controls the ground actions already cover.
		 * It may yaw without handbrake, so it can land without powersliding,
		 * and hold neutral controls with either handbrake state, so it can still choose to slide on landing.
		 */
		virtual bool AirUsesGroundAction(const Action& action) const;

		/**
		 * Whether a car that can't jump may still jump to right itself: it rests upside down near the floor.
		 * Reads only the car's pose, because RLBot doesn't send world contact.
		 */
		virtual bool IsTurtled(const Player& player) const;

		/** One cached mask. An empty tank rules out every action that boosts, jump actions included. */
		virtual std::vector<uint8_t> CombineMasks(bool onGround, bool hasBoost, bool canJump) const;

		/**
		 * Builds airMask and cachedMasks from the rules above.
		 * A subclass that overrides one calls it from its own constructor, since a base constructor can't reach overrides.
		 */
		void BuildMasks();
	};

	/** DefaultAction with the first release's masks (see BehaviorVersion.h). */
	class DefaultActionV1 : public DefaultAction {
	public:
		/** Builds the first release's masks. */
		DefaultActionV1();

		/** DefaultAction's own: the action table is the same, so policies move between the two, as in transfer learning. */
		std::string GetPolicyCompatibilityKey() override;

	protected:
		/** Yaw only with handbrake held, and neutral controls only without it. */
		bool AirUsesGroundAction(const Action& action) const override;

		/** The car's roof touches the world, a contact RLBot doesn't send. */
		bool IsTurtled(const Player& player) const override;

		/** Jump actions that also boost stay allowed on an empty tank. */
		std::vector<uint8_t> CombineMasks(bool onGround, bool hasBoost, bool canJump) const override;
	};
}
