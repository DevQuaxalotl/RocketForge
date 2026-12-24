#include "ConsoleControl.h"

#include "Confirm.h"

#include <ForgeTraining.h>
#include <RocketForgeLearner/Util/KeyPressDetector.h>

#include <atomic>
#include <cctype>
#include <condition_variable>
#include <csignal>
#include <iostream>
#include <mutex>
#include <thread>

#ifdef _MSC_VER
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <system_error>
#include <unistd.h>
#endif

using namespace RocketForge::Cli;

static std::atomic<int> s_stopRequestCount{ 0 };

namespace {

	struct RunFinishedState {
		std::mutex mutex;
		std::condition_variable changed;
		bool finished = false;
	};

	/** Counts a stop request; true for the first one, which is the graceful one. */
	bool CountStopRequest() {
		return s_stopRequestCount.fetch_add(1) == 0;
	}

	// Never destroyed: a close handler may still be waiting on it while the process exits.
	RunFinishedState& RunFinished()
	{
		static RunFinishedState* state = new RunFinishedState();
		return *state;
	}

}

ConsoleKeyAction RocketForge::Cli::ConsoleKeyActionFor(char key)
{
	switch (std::toupper(static_cast<unsigned char>(key))) {
	case 'Q':
		return ConsoleKeyAction::StopQueue;
	case 'S':
		return ConsoleKeyAction::SkipStage;
	default:
		return ConsoleKeyAction::None;
	}
}

bool RocketForge::Cli::HandleStopRequest()
{
	if (!CountStopRequest())
		return false;

	RocketForgeTraining::RequestStop();
	return true;
}

bool RocketForge::Cli::StopRequested() {
	return s_stopRequestCount > 0;
}

void RocketForge::Cli::ResetStopRequestCountForTests()
{
	s_stopRequestCount = 0;

	RunFinishedState& state = RunFinished();
	const std::lock_guard lock(state.mutex);
	state.finished = false;
}

void RocketForge::Cli::NotifyRunFinished()
{
	RunFinishedState& state = RunFinished();
	{
		const std::lock_guard lock(state.mutex);
		state.finished = true;
	}

	state.changed.notify_all();
}

bool RocketForge::Cli::WaitForRunFinished(std::chrono::milliseconds timeout)
{
	RunFinishedState& state = RunFinished();
	std::unique_lock lock(state.mutex);
	return state.changed.wait_for(lock, timeout, [&state] { return state.finished; });
}

#ifdef _MSC_VER

// Stays under the roughly 5 s the OS allows a handler before it kills the process.
static constexpr std::chrono::milliseconds CLOSE_SAVE_BUDGET{ 4500 };

// Returning FALSE hands the event to the next handler, which ends the process.
static BOOL WINAPI ConsoleCtrlHandler(DWORD controlType)
{
	switch (controlType) {
	case CTRL_C_EVENT:
	case CTRL_BREAK_EVENT:
		return HandleStopRequest() ? TRUE : FALSE;
	case CTRL_CLOSE_EVENT:
	case CTRL_LOGOFF_EVENT:
	case CTRL_SHUTDOWN_EVENT:
		// The process ends as soon as this returns, whatever it returns, so the save has to finish in here.
		HandleStopRequest();
		WaitForRunFinished(CLOSE_SAVE_BUDGET);
		return TRUE;
	default:
		return FALSE;
	}
}

void RocketForge::Cli::InstallStopAndSkipHandlers()
{
	SetConsoleCtrlHandler(ConsoleCtrlHandler, TRUE);
}

#else

// A handler can interrupt a thread that holds any lock, so it may only touch lock-free atomics and call async-signal-safe functions.
// Requesting a stop or skip takes a lock, so the handlers send the request through this pipe to a thread that makes it.
static int s_requestPipe[2] = {-1, -1};
static constexpr char STOP_REQUEST = 'q';
static constexpr char SKIP_REQUEST = 's';
static_assert(decltype(s_stopRequestCount)::is_always_lock_free);

static void SendRequest(char request) {
	const int interruptedErrno = errno;
	[[maybe_unused]] const ssize_t written = write(s_requestPipe[1], &request, sizeof(request));
	errno = interruptedErrno;
}

static void StopSignalHandler(int sig)
{
	if (CountStopRequest()) {
		SendRequest(STOP_REQUEST);
		return;
	}

	std::signal(sig, SIG_DFL);
	std::raise(sig);
}

// A closing terminal can send several hangups, from the kernel and from the shell, so a repeated one doesn't cut the save short.
static void HangupSignalHandler(int /*sig*/) {
	if (CountStopRequest())
		SendRequest(STOP_REQUEST);
}

static void SkipSignalHandler(int /*sig*/)
{
	SendRequest(SKIP_REQUEST);
}

static void StartRequestThread() {
	if (pipe2(s_requestPipe, O_CLOEXEC) != 0)
		throw std::system_error(errno, std::generic_category(), "Could not create the pipe for stop signals");

	// Detached: the process outlives every run, and the blocking read has nothing to wait for at exit.
	std::thread([] {
		while (true) {
			char request = 0;
			const ssize_t count = read(s_requestPipe[0], &request, sizeof(request));

			if (count == sizeof(request)) {
				if (request == STOP_REQUEST)
					RocketForgeTraining::RequestStop();
				else
					RocketForgeTraining::RequestSkipStage();
			} else if (count == 0 || errno != EINTR) {
				return;
			}
		}
	}).detach();
}

void RocketForge::Cli::InstallStopAndSkipHandlers()
{
	static std::once_flag started;
	std::call_once(started, StartRequestThread);

	std::signal(SIGTERM, StopSignalHandler);
	std::signal(SIGINT, StopSignalHandler);
	std::signal(SIGUSR1, SkipSignalHandler);

	// nohup starts the trainer with hangups ignored, so that it keeps training after the terminal closes.
	if (std::signal(SIGHUP, HangupSignalHandler) == SIG_IGN)
		std::signal(SIGHUP, SIG_IGN);

	// Output to a closed terminal or pipe then fails instead of ending the process before its save.
	std::signal(SIGPIPE, SIG_IGN);
}

#endif

void RocketForge::Cli::StartTrainingKeyListener()
{
	static std::once_flag started;

	std::call_once(started, [] {
		if (!StdinIsInteractive())
			return;

		std::cout << "Press 'Q' to save and stop the queue, 'S' to save and skip to the next stage.\n";

		// Detached: the blocking read cannot be interrupted, and the process outlives every stage.
		std::thread([] {
			while (true) {
				const ConsoleKeyAction action = ConsoleKeyActionFor(RocketForge::KeyPressDetector::GetPressedChar());

				if (action == ConsoleKeyAction::StopQueue) {
					if (HandleStopRequest())
						std::cout << "Save queued, will save and stop the queue.\n";
				} else if (action == ConsoleKeyAction::SkipStage) {
					std::cout << "Save queued, will save and skip to the next stage.\n";
					RocketForgeTraining::RequestSkipStage();
				}
			}
		}).detach();
	});
}
