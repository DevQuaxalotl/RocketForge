#pragma once

#include <atomic>

namespace RocketForge {
	/**
	 * Starts the interpreter on first use; it outlives all training runs and viewer sessions in the process.
	 * Throws std::runtime_error if Python can't be configured.
	 */
	void EnsurePythonRuntime();

	/** Each receiver module keeps process-wide state and can have one owner, even while Python releases the GIL. */
	class PythonSession {
	public:
		/** Throws std::runtime_error with duplicateError if another session already holds active. */
		PythonSession(std::atomic_flag& active, const char* duplicateError);
		~PythonSession();
		PythonSession(const PythonSession&) = delete;
		PythonSession& operator=(const PythonSession&) = delete;

	private:
		std::atomic_flag& _active;
	};
}
