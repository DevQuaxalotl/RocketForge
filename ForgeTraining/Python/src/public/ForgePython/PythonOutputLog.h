#pragma once

#include <functional>
#include <string_view>

namespace RocketForge {
	/**
	 * Copies everything the embedded Python writes to sys.stdout and sys.stderr to writer, in addition to where it went before.
	 * Python's output doesn't pass through std::cout, so the run log can't see it otherwise.
	 * Takes effect for output written after the call, including from a Python started later; an empty writer stops the copying.
	 * The writer may be called from any thread that runs Python, and must not throw.
	 */
	void SetPythonOutputLog(std::function<void(std::string_view)> writer);
}
