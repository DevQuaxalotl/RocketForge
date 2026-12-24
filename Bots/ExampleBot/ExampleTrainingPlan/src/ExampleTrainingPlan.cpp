#include "ExampleTrainingPlan.h"

#include <StageRegistry.h>

// Rewards
#include <RLGymCPP/Rewards/CommonRewards.h>

// Setters
#include <RLGymCPP/StateSetters/FuzzedKickoffState.h>
#include <RLGymCPP/StateSetters/RandomState.h>

// Terminal Conditions
#include <RLGymCPP/TerminalConditions/GoalScoreCondition.h>
#include <RLGymCPP/TerminalConditions/NoTouchCondition.h>
#include <RLGymCPP/TerminalConditions/TimeoutCondition.h>

using namespace std;
using namespace RLGC;
using namespace RocketForge;

// Stages are hidden from agents whose maxTeamSize is below minAgentTeamSize.
// Keep it in step with weightedTeamSizes below and ExampleTrainingAgent::maxTeamSize.
static constexpr StageCompatInfo EXAMPLE_COMPAT_INFO{.minAgentTeamSize = 3};

ExampleTrainingStage::ExampleTrainingStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent))
{
	// 1v1, 2v2 and 3v3 in equal shares of the steps (see Documentation/Features/TrainingStages.md).
	weightedTeamSizes = {{1, 1.f}, {2, 1.f}, {3, 1.f}};
	learnerConfig.numGames = 500;

	/**************** Popular Features ****************/

	// A new bot already trains with CISPO-positive, the Fisher penalty, Wiener-filtered Adam and a goal critic.
	// The entropy controller, self-imitation, HL-Gauss, extra critic networks and the reachability heads are off.
	// To change one, set it here, for example learnerConfig.PPO().useSelfImitation = true
	// (see Documentation/Features/LearnerConfiguration.md).

	// Entropy coefficient per team size (its start, with the entropy controller on); under one value, team modes settle at higher entropy.
	// All team sizes train the same policy, so each one's bonus still affects how much the others explore.
	learnerConfig.policyUpdate.entropyScale1v1 = 0.02f;
	learnerConfig.policyUpdate.entropyScale2v2 = 0.016f;
	learnerConfig.policyUpdate.entropyScale3v3 = 0.008f;

	/**************** Settings ****************/

	noTouchTimeoutSeconds = 15.f;
	episodeTimeoutSeconds = 120.f;
}

vector<RewardSpec> ExampleTrainingStage::GetRewardSpecs() const
{
	return {
		{new GoalReward(), rw_goal},
		{new ZeroSumReward(new TouchBallReward(), touchBallZeroSum), rw_touchBall},
		{new VelocityPlayerToBallReward(), rw_velocityToBall},
		{new VelocityBallToGoalReward(), rw_velocityBallToGoal},
		{new TeamSpacingPenalty(teamSpacingDistance), rw_teamSpacing},
		{new AirReward(), rw_air, aw_air},
		{new PickupBoostReward(), rw_pickupBoost, aw_pickupBoost},
		{new BumpedPenalty(), rw_bumped, aw_bumped},
	};
}

vector<WeightedStateSetter> ExampleTrainingStage::GetStateSetters() const
{
	const bool randomBallSpeed = true;
	const bool randomCarSpeed = true;
	const bool carsOnGround = false;

	return {
		{new FuzzedKickoffState(), sw_fuzzedKickoff},
		{new RandomState(randomBallSpeed, randomCarSpeed, carsOnGround), sw_randomCarsInAir},
	};
}

vector<unique_ptr<TerminalCondition>> ExampleTrainingStage::GetTerminalConditions() const
{
	vector<unique_ptr<TerminalCondition>> conditions;
	conditions.push_back(make_unique<NoTouchCondition>(noTouchTimeoutSeconds));
	conditions.push_back(make_unique<GoalScoreCondition>());

	// A build from the first public release continues without a limit.
	if (agent->behaviorVersion >= BEHAVIOR_VERSION_2)
		conditions.push_back(make_unique<TimeoutCondition>(episodeTimeoutSeconds));

	return conditions;
}

/**************** Basic Score ****************/

static constexpr string_view NAME_BASIC_SCORE = "example-basic-score";
REGISTER_STAGE(NAME_BASIC_SCORE.data(), ExampleTrainingStage_BasicScore, EXAMPLE_COMPAT_INFO);

ExampleTrainingStage_BasicScore::ExampleTrainingStage_BasicScore(std::unique_ptr<Agent> agent) : ExampleTrainingStage(std::move(agent))
{
	stageName = NAME_BASIC_SCORE;

	// Updates in micro batches keep GPU memory down; the first update makes them smaller if the GPU still runs short.
	timestepsPerIteration = 100'000;
	learnerConfig.rollout.microBatchSize = 25'000;

	learningRate = 5e-4f;

	// A build from the first public release continues without a goal critic.
	if (auto& goalCritic = learnerConfig.PPO().useGoalCritic)
		goalCritic->learningRate = 1.5e-4f;

	learnerConfig.tsPerSave = 50'000'000;
	learnerConfig.tsPerVersion = 100'000'000;

	/**************** Settings ****************/

	// A touch is mostly shared with the team, and an opponent's touch costs as much as your own earns
	// (see Documentation/Features/Rewards.md). teamSpirit has no effect in 1v1, where the team is the player alone.
	touchBallZeroSum.teamSpirit = 0.8f;
	touchBallZeroSum.opponentScale = 1.f;

	teamSpacingDistance = 1000.f;

	/**************** Reward Weights ****************/
	rw_goal = 150.f;
	rw_touchBall = 0.5f;
	rw_velocityToBall = 0.1f;
	rw_velocityBallToGoal = 0.2f;
	rw_teamSpacing = 0.5f;

	/**************** State Setter Weights ****************/
	sw_fuzzedKickoff = 1.f;
	sw_randomCarsInAir = 0.5f;
}

/**************** Weight Tuning ****************/

static constexpr string_view NAME_WEIGHT_TUNING = "example-weight-tuning";
REGISTER_STAGE(NAME_WEIGHT_TUNING.data(), ExampleTrainingStage_WeightTuning, EXAMPLE_COMPAT_INFO);

// Everything this constructor doesn't set carries over from basic score.
ExampleTrainingStage_WeightTuning::ExampleTrainingStage_WeightTuning(std::unique_ptr<Agent> agent) :
		ExampleTrainingStage_BasicScore(std::move(agent)) {
	stageName = NAME_WEIGHT_TUNING;

	/**************** Per-Team-Size Weights ****************/

	// { 1v1, 2v2, 3v3 }: with teammates, a smaller touch reward leaves less reason for everyone to chase the ball.
	rw_touchBall = {0.5f, 0.4f, 0.3f};

	/**************** Adaptive Weights ****************/

	// Each target is a rate: how much of the reward the bot should earn in a given time.
	// The weight is at its maximum until the bot reaches the target, then settles at the rw_ value,
	// and drops to its minimum once the bot does twice as well as the target.

	// Air time: 3 seconds per 30 seconds of play, so the bot keeps jumping as it learns to drive.
	rw_air = 0.02f;
	aw_air = AdaptiveWeightSettings::TargetReward(AdaptiveTargetContinuous(3.f, 30.f), 0.005f, 0.05f);

	// Boost pickups: the worth of 6 refills from empty to full per 100 seconds.
	rw_pickupBoost = 5.f;
	aw_pickupBoost = AdaptiveWeightSettings::TargetReward(AdaptiveTargetEvent(6.f, 100.f, agentTickSkip), 1.f, 20.f);

	// A punishment's target is a ceiling: being bumped at most once per 60 seconds reaches it.
	rw_bumped = 1.f;
	aw_bumped = AdaptiveWeightSettings::TargetPunishment(AdaptiveTargetEvent(1.f, 60.f, agentTickSkip), 0.f, 3.f);
}
