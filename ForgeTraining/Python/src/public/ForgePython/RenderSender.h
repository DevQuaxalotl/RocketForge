#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace RLGC {
	struct GameState;
}

namespace ForgeDebug {
	struct RewardDebugSnapshot;
}

namespace RocketForge {
	/** Viewer-facing state that is not part of the game state itself. */
	struct RenderViewState {
		/** Player index the viewer camera should follow; negative leaves the viewer's own choice. */
		int spectateIndex = -1;

		bool paused = false;
	};

	class RenderSender {
	public:
		virtual ~RenderSender() = default;

		/**
		 * Sends one frame, then sleeps to pace frames at the game's delta time divided by the live speed.
		 * Throws if the speed isn't finite and positive, or if the viewer rejects the frame.
		 */
		virtual void Send(
			const RLGC::GameState& state,
			const ForgeDebug::RewardDebugSnapshot* debugSnapshot = nullptr,
			const std::string& contextLabel = {},
			const RenderViewState& view = {}
		) = 0;

		/** Drains control datagrams received since the last poll; logs and returns none on failure. */
		virtual std::vector<std::string> PollCommands() = 0;
	};

	/**
	 * The caller owns the live speed setting for the lifetime of the viewer.
	 * Throws if a viewer is already open in this process, if Python fails to start the viewer,
	 * or if the build has no Python support.
	 */
	std::unique_ptr<RenderSender> OpenRenderSender(std::atomic<float>& timeScale);
}
