#include "PythonRuntime.h"

#include <ForgePython/PythonOutputLog.h>
#include <pybind11/embed.h>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {
	std::mutex outputLogMutex;
	std::function<void(std::string_view)> outputLog;

	void ForwardPythonOutput(const std::string& text) {
		// Called under the lock, so the writer's owner can clear it and then destroy what it writes to.
		std::lock_guard lock(outputLogMutex);

		if (outputLog)
			outputLog(text);
	}

	/** Replaces sys.stdout and sys.stderr with wrappers that keep the original stream working and also report to ForwardPythonOutput. */
	void InstallOutputTee() {
		pybind11::dict scope;
		scope["forward"] = pybind11::cpp_function(&ForwardPythonOutput);

		// A GUI process may start with no stdout or stderr; the wrapper then only reports.
		pybind11::exec(
			R"(
import sys

class _OutputTee:
    def __init__(self, original):
        self._original = original

    def write(self, text):
        forward(text)
        if self._original is None:
            return len(text)

        try:
            return self._original.write(text)
        except OSError:
            # A closed terminal must not stop training or its metrics.
            return len(text)

    def flush(self):
        if self._original is not None:
            try:
                self._original.flush()
            except OSError:
                pass

    def isatty(self):
        return self._original is not None and self._original.isatty()

    def __getattr__(self, name):
        if name == "_original" or self._original is None:
            raise AttributeError(name)
        return getattr(self._original, name)

sys.stdout = _OutputTee(sys.stdout)
sys.stderr = _OutputTee(sys.stderr)
)",
			scope
		);
	}
}

void RocketForge::SetPythonOutputLog(std::function<void(std::string_view)> writer) {
	std::lock_guard lock(outputLogMutex);
	outputLog = std::move(writer);
}

void RocketForge::EnsurePythonRuntime() {
	static std::once_flag started;
	std::call_once(started, [] {
		if (!Py_IsInitialized()) {
			PyConfig config;
			PyConfig_InitPythonConfig(&config);
			config.parse_argv = 0;

			// The native application owns SIGINT and its cooperative checkpoint shutdown.
			config.install_signal_handlers = 0;
			PyStatus status = PyConfig_SetBytesString(&config, &config.program_name, FORGE_PYTHON_EXECUTABLE);
#ifdef _WIN32
			// The build copies the Python DLL beside the executable, where Python can't find its standard library on its own.
			if (!PyStatus_Exception(status))
				status = PyConfig_SetBytesString(&config, &config.home, FORGE_PYTHON_HOME);
#endif
			if (PyStatus_Exception(status)) {
				std::runtime_error error(status.err_msg ? status.err_msg : "Cannot configure embedded Python");
				PyConfig_Clear(&config);
				throw error;
			}

			pybind11::initialize_interpreter(&config);

			// Leave the interpreter alive across runs and allow GUI worker threads to acquire the GIL.
			PyEval_SaveThread();
		}

		pybind11::gil_scoped_acquire gil;
		pybind11::module_::import("sys").attr("path").attr("insert")(0, FORGE_PYTHON_SCRIPTS_ROOT);
		InstallOutputTee();
	});
}

RocketForge::PythonSession::PythonSession(std::atomic_flag& active, const char* duplicateError) : _active(active) {
	if (_active.test_and_set(std::memory_order_acquire))
		throw std::runtime_error(duplicateError);
}

RocketForge::PythonSession::~PythonSession() {
	_active.clear(std::memory_order_release);
}
