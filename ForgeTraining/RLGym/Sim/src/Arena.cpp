#include <RocketSim/Arena.h>
#include <RocketSim/BallPredTracker.h>
#include <RocketSim/Math.h>

#include <RocketSim/EngineRegistry.h>

#include <EngineConfig.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <stdexcept>

namespace RocketSim {

using EngineBackend::ArenaBackend;

std::filesystem::path CollisionMeshesFolder() {
	return std::filesystem::path(RF_COLLISION_MESHES_DIR);
}

std::filesystem::path CollisionMeshesRelativePath() {
	return std::filesystem::path(RF_COLLISION_MESHES_RELATIVE_PATH);
}

/////////////// Car ///////////////

CarState Car::GetState() {
	CarState state = _arena->_backend->GetCarState(_idx);

	// Backends refer to other cars by index; ids belong to the arena and callers may reassign them.
	uint32_t& otherCarID = state.carContact.otherCarID;
	if (otherCarID != 0)
		otherCarID = otherCarID <= _arena->_cars.size() ? _arena->_cars[otherCarID - 1]->id : 0;

	return state;
}

void Car::SetState(const CarState& state) {
	CarState backendState = state;

	uint32_t& otherCarID = backendState.carContact.otherCarID;
	if (otherCarID != 0) {
		Car* otherCar = _arena->GetCar(otherCarID);
		otherCarID = otherCar ? otherCar->_idx + 1 : 0;
	}

	_arena->_backend->SetCarState(_idx, backendState);
}

CarContinuation Car::GetContinuation() const {
	return _arena->_backend->GetCarContinuation(_idx);
}

void Car::SetContinuation(const CarContinuation& continuation) {
	_arena->_backend->SetCarContinuation(_idx, continuation);
}

void Car::ResetStepContactState() {
	_arena->_backend->ResetCarStepContact(_idx);
}

Vec Car::GetForwardDir() const {
	return _arena->_backend->GetCarState(_idx).rotMat.forward;
}

Vec Car::GetRightDir() const {
	return _arena->_backend->GetCarState(_idx).rotMat.right;
}

Vec Car::GetUpDir() const {
	return _arena->_backend->GetCarState(_idx).rotMat.up;
}

/////////////// Ball ///////////////

BallState Ball::GetState() {
	return _arena->_backend->GetBallState();
}

void Ball::SetState(const BallState& state) {
	_arena->_backend->SetBallState(state);
	_arena->_lastScoredTick.reset();
}

BallContinuation Ball::GetContinuation() const {
	return _arena->_backend->GetBallContinuation();
}

void Ball::SetContinuation(const BallContinuation& continuation) {
	_arena->_backend->SetBallContinuation(continuation);
}

/////////////// BoostPad ///////////////

BoostPadState BoostPad::GetState() const {
	const ArenaBackend::BoostPadStateRaw raw = _arena->_backend->GetPadState(_idx);

	BoostPadState state;
	state.isActive = raw.isActive;
	state.cooldown = raw.cooldown;
	state.curLockedCar = raw.lockedCarIdx == UINT32_MAX ? nullptr : _arena->_cars[raw.lockedCarIdx];
	state.prevLockedCarID = raw.prevLockedCarIdx == UINT32_MAX ? 0 : _arena->_cars[raw.prevLockedCarIdx]->id;
	return state;
}

void BoostPad::SetState(const BoostPadState& state) {
	const Car* prevLockedCar = state.prevLockedCarID ? _arena->GetCar(state.prevLockedCarID) : nullptr;

	ArenaBackend::BoostPadStateRaw raw;
	raw.isActive = state.isActive;
	raw.cooldown = state.cooldown;
	raw.lockedCarIdx = state.curLockedCar ? state.curLockedCar->_idx : UINT32_MAX;
	raw.prevLockedCarIdx = prevLockedCar ? prevLockedCar->_idx : UINT32_MAX;
	_arena->_backend->SetPadState(_idx, raw);
}

/////////////// Arena ///////////////

Arena::Arena(GameMode gameMode, const ArenaConfig& config, float tickRate)
	: gameMode(gameMode), tickTime(1 / tickRate), _config(config), _mutatorConfig(gameMode),
	  _stepResult(std::make_unique<EngineBackend::StepResult>()) {}

Arena* Arena::Create(GameMode gameMode, const ArenaConfig& config, float tickRate) {
	std::unique_ptr<Arena> arena(new Arena(gameMode, config, tickRate));
	arena->_backend = EngineBackend::CreateBackend(config.engine, gameMode, config, tickRate, arena->tickCount);
	arena->AddHandles();

	return arena.release();
}

Arena* Arena::Clone() {
	std::unique_ptr<Arena> copy = CloneByEngine();

	if (!copy)
		copy = CloneByState();

	return copy.release();
}

void Arena::CloneInto(std::unique_ptr<Arena>& copy) {
	if (std::unique_ptr<Arena> engineCopy = CloneByEngine()) {
		copy = std::move(engineCopy);
		return;
	}

	if (!copy || !GetEngineInfo(_config.engine).restoresCarStateExactly) {
		copy = CloneByState();
		return;
	}

	copy->CopyHandlesFrom(*this);
	copy->CopyStateFrom(*this);
}

std::unique_ptr<EngineBackend::ArenaBackend> Arena::CloneBackend(const uint64_t& arenaTickCount) const {
	return _backend->Clone(arenaTickCount);
}

void Arena::RestoreBackend(std::unique_ptr<EngineBackend::ArenaBackend> backend, uint64_t tickShift) {
	if (!backend)
		throw std::invalid_argument("Arena::RestoreBackend(): backend must not be null");
	if (backend->NumPads() != _boostPads.size())
		throw std::invalid_argument("Arena::RestoreBackend(): backend pad count does not match this arena");

	_backend = std::move(backend);
	_backend->ShiftArenaTick(tickShift);
	_lastScoredTick.reset();

	delete _ballPredTracker;
	_ballPredTracker = nullptr;
}

std::unique_ptr<Arena> Arena::CloneByEngine() {
	std::unique_ptr<Arena> copy(new Arena(gameMode, _config, GetTickRate()));
	copy->_backend = _backend->Clone(copy->tickCount);

	if (!copy->_backend)
		return nullptr;

	copy->AddHandles();

	for (Car* car : _cars)
		copy->AddCarHandle(car->team, car->config, car->_idx);

	copy->CopyHandlesFrom(*this);
	return copy;
}

std::unique_ptr<Arena> Arena::CloneByState() {
	std::unique_ptr<Arena> copy(Create(gameMode, _config, GetTickRate()));

	for (Car* car : _cars)
		copy->AddCar(car->team, car->config);

	copy->CopyHandlesFrom(*this);
	copy->CopyStateFrom(*this);
	return copy;
}

void Arena::CopyHandlesFrom(const Arena& source) {
	tickCount = source.tickCount;
	_lastScoredTick = source._lastScoredTick;

	// Callers may have reassigned ids, so each car takes its original's id rather than the one it was added with.
	_carIDMap.clear();
	_lastCarID = source._lastCarID;

	for (size_t i = 0; i < _cars.size(); i++) {
		_cars[i]->controls = source._cars[i]->controls;
		_cars[i]->id = source._cars[i]->id;
		_carIDMap[_cars[i]->id] = _cars[i];
	}
}

void Arena::AddHandles() {
	ball = new Ball();
	ball->_arena = this;

	const uint32_t numPads = _backend->NumPads();
	_boostPads.reserve(numPads);
	for (uint32_t i = 0; i < numPads; i++) {
		BoostPad* pad = new BoostPad();
		pad->_arena = this;
		pad->_idx = i;
		pad->config = _backend->GetPadConfig(i);
		_boostPads.push_back(pad);
	}
}

void Arena::CopyStateFrom(Arena& source) {
	// Engine to engine, so car contacts and pad locks keep the engine's own car indices, which match in both arenas.
	for (uint32_t i = 0; i < (uint32_t)_cars.size(); i++) {
		_backend->SetCarState(i, source._backend->GetCarState(i));
		_backend->SetCarContinuation(i, source._backend->GetCarContinuation(i));
	}

	_backend->SetBallState(source._backend->GetBallState());
	_backend->SetBallContinuation(source._backend->GetBallContinuation());

	for (uint32_t i = 0; i < _backend->NumPads(); i++)
		_backend->SetPadState(i, source._backend->GetPadState(i));

	if (gameMode == GameMode::DROPSHOT)
		_backend->SetTiles(source._backend->GetTiles());
}

Arena::~Arena() {
	delete _ballPredTracker;

	for (Car* car : _cars)
		delete car;
	for (BoostPad* pad : _boostPads)
		delete pad;
	delete ball;
}

Car* Arena::AddCar(Team team, const CarConfig& config) {
	const uint32_t idx = _backend->AddCar(team, config);
	if (idx != _cars.size())
		RS_ERR_CLOSE("Arena::AddCar(): engine car index " << idx << " doesn't match car count " << _cars.size());

	return AddCarHandle(team, config, idx);
}

Car* Arena::AddCarHandle(Team team, const CarConfig& config, uint32_t idx) {
	Car* car = new Car();
	car->config = config;
	car->team = team;
	car->id = ++_lastCarID;
	car->_arena = this;
	car->_idx = idx;

	_cars.push_back(car);
	_carIDMap[car->id] = car;
	return car;
}

Car* Arena::GetCar(uint32_t id) {
	auto itr = _carIDMap.find(id);
	return itr == _carIDMap.end() ? nullptr : itr->second;
}

void Arena::GetBoostPadTimers(BoostPadTimers* out) const {
	_backend->GetPadTimers(out);
}

void Arena::Step(int ticksToSimulate) {
	if (ticksToSimulate <= 0)
		return;

	_stepControls.resize(_cars.size());
	for (size_t i = 0; i < _cars.size(); i++) {
		// Matches the clamp engines apply internally, so callers that read controls back see what was simulated.
		_cars[i]->controls.ClampFix();
		_stepControls[i] = _cars[i]->controls;
	}

	EngineBackend::StepResult& result = *_stepResult;
	result.lastScoredTick = 0;
	_backend->Step(ticksToSimulate, tickCount, _stepControls.data(), result);

	if (result.lastScoredTick > 0)
		_lastScoredTick = tickCount + result.lastScoredTick;

	tickCount += ticksToSimulate;

	if (_bumpCallback.func)
		for (const EngineBackend::StepResult::Bump& bump : result.bumps)
			_bumpCallback.func(this, _cars[bump.bumperIdx], _cars[bump.victimIdx], bump.isDemo, _bumpCallback.userInfo);
}

void Arena::ResetToRandomKickoff(int seed) {
	// Each engine would otherwise pick an unseeded kickoff, so draw the seed from the caller's engine.
	if (seed == -1)
		seed = Math::RandInt(0, INT_MAX);

	_backend->ResetToRandomKickoff(seed);
	_lastScoredTick.reset();
}

bool Arena::IsBallScored() const {
	return _backend->IsBallScored();
}

bool Arena::WasBallScoredSince(uint64_t sinceTick) const {
	// Callers may rewrite tickCount, so a recorded tick after it says nothing about this window.
	const bool scoredWithin = _lastScoredTick && *_lastScoredTick > sinceTick && *_lastScoredTick <= tickCount;
	return scoredWithin || IsBallScored();
}

// Returns negative inside the hoop; the margin is squared.
static float BallWithinHoopsGoalXYMarginSq(float x, float y) {
	constexpr float
		SCALE_Y = 0.9f,
		OFFSET_Y = 2770.f,
		RADIUS_SQ = 716 * 716;

	float dy = abs(y) * SCALE_Y - OFFSET_Y;
	float distSq = x * x + dy * dy;
	return distSq - RADIUS_SQ;
}

bool Arena::CanPredictGoals() const {
	return gameMode == GameMode::SOCCAR || gameMode == GameMode::SNOWDAY || gameMode == GameMode::HOOPS;
}

bool Arena::IsBallProbablyGoingIn(float maxTime, float extraMargin, Team* goalTeamOut) const {
	if (!CanPredictGoals())
		RS_ERR_CLOSE("Arena::IsBallProbablyGoingIn() is not supported for gamemode " << GAMEMODE_STRS[(int)gameMode]);

	const BallState ballState = ball->GetState();
	const Vec ballPos = ballState.pos;
	const Vec ballVel = ballState.vel;

	if (gameMode == GameMode::SOCCAR || gameMode == GameMode::SNOWDAY) {
		if (abs(ballVel.y) < FLT_EPSILON)
			return false;

		float scoreDirSgn = RS_SGN(ballVel.y);
		float goalY = _mutatorConfig.goalBaseThresholdY * scoreDirSgn;
		float distToGoal = abs(ballPos.y - goalY);

		float timeToGoal = distToGoal / abs(ballVel.y);

		if (timeToGoal > maxTime)
			return false;

		Vec extrapPosWhenScore = ballPos + (ballVel * timeToGoal) + (_mutatorConfig.gravity * timeToGoal * timeToGoal) / 2;

		// From: https://github.com/RLBot/RLBot/wiki/Useful-Game-Values
		constexpr float
			APPROX_GOAL_HALF_WIDTH = 892.755f,
			APPROX_GOAL_HEIGHT = 642.775;

		float scoreMargin = _mutatorConfig.ballRadius * 0.1f + extraMargin;

		if (extrapPosWhenScore.z > APPROX_GOAL_HEIGHT + scoreMargin)
			return false;

		if (abs(extrapPosWhenScore.x) > APPROX_GOAL_HALF_WIDTH + scoreMargin)
			return false;

		if (goalTeamOut)
			*goalTeamOut = RS_TEAM_FROM_Y(scoreDirSgn);

		return true;
	} else {
		// Hoops, the one other mode CanPredictGoals allows.
		constexpr float
			APPROX_RIM_HEIGHT = 365;

		float minHeight = APPROX_RIM_HEIGHT + _mutatorConfig.ballRadius * 1.2f;

		if (ballVel.z < -FLT_EPSILON && ballPos.z < minHeight) {
			if (BallWithinHoopsGoalXYMarginSq(ballPos.x, ballPos.y) < 0) {
				if (goalTeamOut)
					*goalTeamOut = RS_TEAM_FROM_Y(ballPos.y);
				return true;
			}
		}

		float margin = _mutatorConfig.ballRadius * 1.0f;
		float marginSq = margin * margin;

		float upQuadIntercept;
		float downQuadIntercept;

		// Time to reach the rim height, from the quadratic intercept
		{
			float g = _mutatorConfig.gravity.z;
			if (g > -FLT_EPSILON)
				return false;

			float v = ballVel.z;
			float h = ballPos.z - minHeight;

			float sqrtInput = v * v - 2 * g * h;
			if (sqrtInput > 0) {
				float sqrtOutput = sqrtf(sqrtInput);
				upQuadIntercept = (-v + sqrtOutput) / g;
				downQuadIntercept = (-v - sqrtOutput) / g;
			} else {
				// Never reaches the rim height, so it scores only if it is already within the hoop
				if (BallWithinHoopsGoalXYMarginSq(ballPos.x, ballPos.y) < -marginSq) {
					if (goalTeamOut)
						*goalTeamOut = RS_TEAM_FROM_Y(ballPos.y);

					return true;
				}

				return false;
			}
		}

		if (upQuadIntercept >= 0) {
			// The ball rises through the rim height first; it must not clip the rim on the way up
			Vec extrapPosUp = ballPos + (ballVel * upQuadIntercept);
			float upMarginSq = BallWithinHoopsGoalXYMarginSq(extrapPosUp.x, extrapPosUp.y);

			float minClearanceMargin = 60 + _mutatorConfig.ballRadius;

			if (upMarginSq > -marginSq && upMarginSq < (minClearanceMargin * minClearanceMargin))
				return false;
		}

		Vec extrapPosDown = ballPos + (ballVel * downQuadIntercept);
		const float sideSign = extrapPosDown.y < 0 ? -1.f : 1.f;
		float extrapAbsY = std::abs(extrapPosDown.y);

		{ // Very approximate prediction of a backboard bounce
			float wallBounceY = RLConst::ARENA_EXTENT_Y_HOOPS - _mutatorConfig.ballRadius;

			if (extrapAbsY > wallBounceY) {
				float bounceMargin = extrapAbsY - wallBounceY;
				extrapAbsY -= bounceMargin * (1 + _mutatorConfig.ballWorldRestitution);
			}
		}

		extrapPosDown.y = sideSign * extrapAbsY;

		if (BallWithinHoopsGoalXYMarginSq(extrapPosDown.x, extrapPosDown.y) < -marginSq) {
			if (goalTeamOut)
				*goalTeamOut = RS_TEAM_FROM_Y(extrapPosDown.y);

			return true;
		} else {
			return false;
		}
	}
}

BallState Arena::GetFutureBallState(float time) {
	if (time <= 0.f)
		return ball->GetState();

	const size_t predTicks = BallPredTracker::TicksForTime(time, GetTickRate());

	if (!_ballPredTracker)
		_ballPredTracker = new BallPredTracker(this, predTicks);

	if (predTicks > _ballPredTracker->numPredTicks)
		_ballPredTracker->SetNumPredTicks(predTicks);

	_ballPredTracker->UpdatePredFromArena(this);
	return _ballPredTracker->GetBallStateForTime(time);
}

bool Arena::GetPredictedScore(float& outScoreTime, Vec& outScorePos) const {
	if (!_ballPredTracker)
		return false;

	const int predScoreStepIndex = _ballPredTracker->predScoreStepIndex;
	if (predScoreStepIndex > 0 && _ballPredTracker->predData.size() > predScoreStepIndex) {
		outScoreTime = predScoreStepIndex * _ballPredTracker->ballPredArena->tickTime;
		outScorePos = _ballPredTracker->predData[predScoreStepIndex].pos;
		return true;
	}

	return false;
}

DropshotTilesState Arena::GetDropshotTilesState() const {
	if (gameMode != GameMode::DROPSHOT)
		throw std::logic_error("Arena::GetDropshotTilesState() is only valid in Dropshot");

	return _backend->GetTiles();
}

void Arena::SetDropshotTilesState(const DropshotTilesState& tilesState) {
	if (gameMode != GameMode::DROPSHOT)
		throw std::logic_error("Arena::SetDropshotTilesState() is only valid in Dropshot");

	_backend->SetTiles(tilesState);
}

}
