#pragma once

#include <TrainingStage.h>

#include <RLGymCPP/Rewards/ZeroSumReward.h>

/**
 * Base class for the example stages.
 * Declares every reward, state setter, and their settings used by any stage.
 * All weights default to 0, and each stage's constructor raises only the weights it trains with.
 * The parent TrainingStage filters out 0-weight rewards/setters, so a 0 weight means "unused".
 * See Documentation/Features/TrainingStages.md.
 */
class ExampleTrainingStage : public RocketForge::TrainingStage
{
public:
	ExampleTrainingStage(std::unique_ptr<Agent> agent);

	virtual std::vector<std::unique_ptr<RLGC::TerminalCondition>> GetTerminalConditions() const override;

protected:
	virtual std::vector<RocketForge::RewardSpec> GetRewardSpecs() const override;

	virtual std::vector<RocketForge::WeightedStateSetter> GetStateSetters() const override;

	/**************** Settings ****************/

	/** Seconds without any ball touch before an episode is truncated. */
	float noTouchTimeoutSeconds = 0.f;

	/** Seconds before an episode is truncated, however often the ball is touched. */
	float episodeTimeoutSeconds = 0.f;

	/** Settings of TouchBallReward. */
	RLGC::ZeroSumSettings touchBallZeroSum;

	/** TeamSpacingPenalty: a teammate closer than this, in uu, costs up to the full weight. */
	float teamSpacingDistance = 0.f;

	/**************** Reward Weights ****************/

	/**
	 * A RewardWeight can be set per team size as { 1v1, 2v2, 3v3 } instead of a single value.
	 * Any weight that needs it can use this type (see Documentation/Features/TrainingStages.md).
	 */
	RocketForge::RewardWeight rw_touchBall = 0.f;

	float rw_goal = 0.f;
	float rw_velocityToBall = 0.f;
	float rw_velocityBallToGoal = 0.f;

	float rw_air = 0.f;
	float rw_pickupBoost = 0.f;

	/** TeamSpacingPenalty and BumpedPenalty already emit negative values, so their weights stay positive. */
	float rw_teamSpacing = 0.f;
	float rw_bumped = 0.f;

	/**************** Adaptive Weights ****************/

	/**
	 * How the trainer tunes the rw_ weight of the same name from how often the bot earns that reward.
	 * Off until a stage sets one, which leaves the rw_ weight fixed (see Documentation/Features/AdaptiveRewardWeights.md).
	 */
	RocketForge::AdaptiveWeightConfig aw_air;
	RocketForge::AdaptiveWeightConfig aw_pickupBoost;
	RocketForge::AdaptiveWeightConfig aw_bumped;

	/**************** State Setter Weights ****************/
	float sw_fuzzedKickoff = 0.f;
	float sw_randomCarsInAir = 0.f;
};

/** Teaches scoring in 1v1, 2v2 and 3v3 from a new policy. */
class ExampleTrainingStage_BasicScore : public ExampleTrainingStage
{
public:
	ExampleTrainingStage_BasicScore(std::unique_ptr<Agent> agent);
};

/**
 * Shows the two ways to vary a reward's weight: by team size, and adaptively during training.
 * Its values are starting points to copy from, not a tuned setup; basic score is the stage to train with.
 */
class ExampleTrainingStage_WeightTuning : public ExampleTrainingStage_BasicScore {
public:
	ExampleTrainingStage_WeightTuning(std::unique_ptr<Agent> agent);
};
