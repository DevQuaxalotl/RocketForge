#include "RolloutTrajectory.h"

using namespace RLGC;

void RocketForge::RolloutTrajectory::Clear() {
	states.clear();
	nextStates.clear();
	rewards.clear();
	logProbs.clear();
	headRewards.clear();
	arenaIndices.clear();
	actionMasks.clear();
	terminals.clear();
	cuts.clear();
	playerCounts.clear();
	actions.clear();
	rowSteps.clear();
	rowPlayers.clear();
	goalRows.clear();
	segmentGoals.clear();
	closedSegments.clear();
	reachGoals.clear();
	reachMoved.clear();
	opponentRows.clear();
	touches.clear();
	positiveMarked.clear();
	valid.clear();
}

