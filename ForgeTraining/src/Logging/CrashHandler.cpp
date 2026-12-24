#include "Logging/CrashHandler.h"

#include <atomic>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <sstream>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <dbghelp.h>
#endif

namespace {
	std::atomic<RocketForge::RunLogFile*> activeLog{nullptr};
	std::terminate_handler previousTerminate = nullptr;

#ifdef _WIN32
	LPTOP_LEVEL_EXCEPTION_FILTER previousFilter = nullptr;
#endif

	void Write(const std::string& text) {
		if (RocketForge::RunLogFile* log = activeLog.load())
			log->WriteWithoutWaiting(text);
	}

#ifdef _WIN32
	/** Writes up to MAX_FRAMES frames of the calling thread's stack. Symbols are best effort; a frame without one shows its address. */
	void WriteBacktrace() {
		const int MAX_FRAMES = 62;
		const int MAX_SYMBOL_NAME = 256;

		try {
			const HANDLE process = GetCurrentProcess();
			SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME);
			SymInitialize(process, nullptr, TRUE);

			void* frames[MAX_FRAMES];
			const USHORT count = CaptureStackBackTrace(0, MAX_FRAMES, frames, nullptr);

			std::ostringstream text;
			text << "Stack trace:\n";

			for (USHORT index = 0; index < count; index++) {
				alignas(SYMBOL_INFO) char buffer[sizeof(SYMBOL_INFO) + MAX_SYMBOL_NAME] = {};
				SYMBOL_INFO* symbol = reinterpret_cast<SYMBOL_INFO*>(buffer);
				symbol->SizeOfStruct = sizeof(SYMBOL_INFO);
				symbol->MaxNameLen = MAX_SYMBOL_NAME;

				const DWORD64 address = reinterpret_cast<DWORD64>(frames[index]);
				DWORD64 displacement = 0;
				const bool found = SymFromAddr(process, address, &displacement, symbol);

				text << "  #" << index << " " << frames[index] << " " << (found ? symbol->Name : "?") << "\n";
			}

			Write(text.str());
		} catch (...) {
		}
	}

	LONG WINAPI UnhandledExceptionHandler(EXCEPTION_POINTERS* info) {
		std::ostringstream text;
		text << "\n=== Unhandled exception 0x" << std::hex << info->ExceptionRecord->ExceptionCode << " at "
			 << info->ExceptionRecord->ExceptionAddress << " ===\n";
		Write(text.str());
		WriteBacktrace();

		return previousFilter ? previousFilter(info) : EXCEPTION_CONTINUE_SEARCH;
	}
#else
	void WriteBacktrace() {
	}
#endif

	void TerminateHandler() {
		std::string text = "\n=== std::terminate ===\n";

		if (std::current_exception()) {
			try {
				std::rethrow_exception(std::current_exception());
			} catch (const std::exception& error) {
				text += std::string("Active exception: ") + error.what() + "\n";
			} catch (...) {
				text += "Active exception of an unknown type\n";
			}
		}

		Write(text);
		WriteBacktrace();

		if (previousTerminate)
			previousTerminate();

		std::abort();
	}

	void SignalHandler(int signalNumber) {
		Write("\n=== Signal " + std::to_string(signalNumber) + " ===\n");
		WriteBacktrace();

		// Hand the signal back to the default action so the process ends the way it would have.
		std::signal(signalNumber, SIG_DFL);
		std::raise(signalNumber);
	}
}

void RocketForge::InstallCrashHandler(RunLogFile& log) {
	static bool installed = false;
	activeLog.store(&log);

	if (installed)
		return;

	installed = true;
	previousTerminate = std::set_terminate(TerminateHandler);

	for (const int signalNumber : {SIGSEGV, SIGABRT, SIGFPE, SIGILL})
		std::signal(signalNumber, SignalHandler);

#ifdef _WIN32
	previousFilter = SetUnhandledExceptionFilter(UnhandledExceptionHandler);
#endif
}

void RocketForge::UninstallCrashHandler() {
	activeLog.store(nullptr);
}
