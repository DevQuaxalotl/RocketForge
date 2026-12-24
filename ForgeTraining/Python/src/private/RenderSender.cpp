#include <ForgePython/RenderSender.h>
#include "PythonRuntime.h"
#include <ForgeDebugger.h>
#include <RocketForgeLearner/Util/Timer.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <pybind11/embed.h>

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>

using namespace nlohmann;
using namespace RLGC;

using namespace RocketForge;

namespace {
	std::atomic_flag viewerActive{};

	class PythonRenderSender final : public RenderSender {
	public:
		explicit PythonRenderSender(std::atomic<float>& scale) :
				_session(viewerActive, "A viewer is already open in this process"),
				_receiver(pybind11::module_::import("python_scripts.render_receiver")),
				_timeScale(scale) {
			if (!_receiver.attr("init")(FORGE_PYTHON_EXECUTABLE).cast<bool>())
				RG_LOG("Warning: RocketSimVis not found in build output. Re-run CMake, or start it manually on port 9273.");
		}

		~PythonRenderSender() override;
		std::vector<std::string> PollCommands() override;
		void Send(const GameState&, const ForgeDebug::RewardDebugSnapshot*, const std::string&, const RenderViewState&) override;

	private:
		PythonSession _session;
		pybind11::module_ _receiver;
		std::atomic<float>& _timeScale;
		double _adaptiveRenderDelay = -1;
		RocketForge::Timer _renderTimer;
	};
}

std::unique_ptr<RenderSender> RocketForge::OpenRenderSender(std::atomic<float>& scale) {
	EnsurePythonRuntime();
	pybind11::gil_scoped_acquire gil;

	try {
		return std::make_unique<PythonRenderSender>(scale);
	} catch (const pybind11::error_already_set& error) {
		RG_ERR_CLOSE("Failed to open the viewer: " << error.what());
	}
}

std::vector<std::string> PythonRenderSender::PollCommands() {
	std::vector<std::string> commands;

	try {
		pybind11::gil_scoped_acquire gil;
		for (const pybind11::handle& datagram : _receiver.attr("poll_commands")())
			commands.push_back(datagram.cast<std::string>());
	} catch (std::exception& e) {
		RG_LOG("RenderSender: failed to poll viewer commands: " << e.what());
	}

	return commands;
}

static json VecToList(const Vec& vec) {
	return json::array({vec.x, vec.y, vec.z});
}

static json PhysToJSON(const PhysState& obj) {
	json j = {};

	j["pos"] = VecToList(obj.pos);

	j["forward"] = VecToList(obj.rotMat.forward);
	j["right"] = VecToList(obj.rotMat.right);
	j["up"] = VecToList(obj.rotMat.up);

	j["vel"] = VecToList(obj.vel);
	j["ang_vel"] = VecToList(obj.angVel);

	return j;
}

static json PlayerToJSON(const Player& player) {
	json j = {};

	j["car_id"] = player.carId;
	j["team_num"] = (int)player.team;
	j["phys"] = PhysToJSON(player);
	j["is_demoed"] = player.isDemoed;
	j["on_ground"] = player.isOnGround;
	j["ball_touched"] = player.ballTouchedStep;
	j["has_flip"] = player.HasFlipOrJump();
	j["boost_amount"] = player.boost / 100;

	return j;
}

static json GameStateToJSON(const GameState& state) {
	json j = {};

	j["ball"] = PhysToJSON(state.ball);

	json& players = j["players"] = json::array();
	for (const auto& player : state.players)
		players.push_back(PlayerToJSON(player));
	j["boost_pads"] = state.boostPads;

	return j;
}

static json DebugLineToJSON(const RLGC::DebugLine& line) {
	json j = {};
	j["start"] = VecToList(line.start);
	j["end"] = VecToList(line.end);
	j["color"] = VecToList(line.color);
	return j;
}

static json DebugSnapshotToJSON(const ForgeDebug::RewardDebugSnapshot& snapshot) {
	json j = {};
	j["frame"] = snapshot.frameNumber;
	j["norm_mode"] = (int)snapshot.normMode;
	j["total_continuous"] = snapshot.totalContinuousWeighted;
	j["total_event"] = snapshot.totalEventWeighted;
	j["total"] = snapshot.totalWeighted;
	j["player_index"] = snapshot.playerIndex;
	j["player_car_id"] = snapshot.playerCarId;
	j["player_team"] = snapshot.playerTeam;

	json& rewards = j["rewards"] = json::array();

	for (const auto& rd : snapshot.rewards) {
		json rj = {};

		rj["name"] = rd.name;
		rj["category"] = (int)rd.category;
		rj["raw"] = rd.rawValue;
		rj["weight"] = rd.weight;
		rj["weighted"] = rd.weightedValue;
		rj["abs_sum"] = rd.episodeAbsWeightedSum;
		rj["normalized"] = rd.normalizedValue;
		rj["event_decay"] = rd.eventDecayValue;
		rj["event_fired"] = rd.eventFiredThisFrame;

		rj["range_min"] = rd.declaredRange.minValue;
		rj["range_max"] = rd.declaredRange.maxValue;

		if (!rd.debugLines.empty()) {
			json& lines = rj["debug_lines"] = json::array();
			for (const auto& line : rd.debugLines)
				lines.push_back(DebugLineToJSON(line));
		}

		rewards.push_back(std::move(rj));
	}

	return j;
}

void PythonRenderSender::Send(
	const GameState& state,
	const ForgeDebug::RewardDebugSnapshot* debugSnapshot,
	const std::string& contextLabel,
	const RenderViewState& view
) {
	const float currentScale = _timeScale.load(std::memory_order_relaxed);
	if (!(currentScale > 0) || !std::isfinite(currentScale))
		RG_ERR_CLOSE("Viewer speed must be finite and positive");

	json j = {};
	j["gamemode"] = state.lastArena ? GAMEMODE_STRS[(int)state.lastArena->gameMode] : "soccar";
	j["state"] = GameStateToJSON(state);
	j["context_label"] = contextLabel;
	j["game_speed"] = currentScale;
	j["paused"] = view.paused;
	if (view.spectateIndex >= 0)
		j["spectate_index"] = view.spectateIndex;

	json& actions = j["actions"] = json::array();
	for (const auto& player : state.players)
		actions.emplace_back(json::array_t(player.prevAction.begin(), player.prevAction.end()));

	if (debugSnapshot)
		j["debug"] = DebugSnapshotToJSON(*debugSnapshot);

	std::string jStr = j.dump();

	// The GIL scope ends before frame pacing, so other Python services can run while this thread sleeps.
	try {
		pybind11::gil_scoped_acquire gil;
		_receiver.attr("render_state")(jStr);
	} catch (std::exception& e) {
		RG_ERR_CLOSE("RenderSender: Failed to send gamestate, exception: " << e.what());
	}

	// Account for both frame preparation and the last sleep when pacing the next frame.
	const double targetDelay = state.deltaTime / currentScale;
	const double realDelay = _renderTimer.Elapsed();
	_renderTimer.Reset();
	constexpr double CORRECTION_SCALE = 0.3;
	_adaptiveRenderDelay = _adaptiveRenderDelay < 0
		? targetDelay
		: std::clamp(_adaptiveRenderDelay + (targetDelay - realDelay) * CORRECTION_SCALE, 0.0, targetDelay);
	std::this_thread::sleep_for(std::chrono::duration<double>(_adaptiveRenderDelay));
}

PythonRenderSender::~PythonRenderSender() {
	pybind11::gil_scoped_acquire gil;

	try {
		_receiver.attr("_stop_rsvis")();
	} catch (const pybind11::error_already_set& error) {
		RG_LOG("Failed to close the viewer: " << error.what());
	}

	// Release the member reference before leaving the GIL scope.
	_receiver = pybind11::module();
}
