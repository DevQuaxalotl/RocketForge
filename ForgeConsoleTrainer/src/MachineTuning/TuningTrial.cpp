#include "TuningTrial.h"

#include "Cli/ConsoleControl.h"
#include "Utils/ChildProcess.h"

#include <RocketForgeInference/Core/JsonArchive.h>

#include <chrono>
#include <exception>
#include <sstream>

namespace fs = std::filesystem;

namespace {
	/** Enough of a failed trial's output to show why it failed. */
	constexpr size_t FAILURE_OUTPUT_LINES = 40;

	std::vector<std::string> Lines(const std::string& text) {
		std::vector<std::string> lines;
		std::istringstream stream(text);

		for (std::string line; std::getline(stream, line);) {
			if (!line.empty() && line.back() == '\r')
				line.pop_back();

			lines.push_back(line);
		}

		return lines;
	}

	/**
	 * The reason and the output's last non-empty line, on the one line that reports show,
	 * then the output's last lines for the log.
	 */
	std::string DescribeFailure(const std::string& reason, const std::string& output) {
		const std::vector<std::string> lines = Lines(output);
		std::string lastLine;

		for (const std::string& line : lines) {
			if (line.find_first_not_of(" \t") != std::string::npos)
				lastLine = line;
		}

		std::string description = lastLine.empty() ? reason : reason + ": " + lastLine;
		const size_t first = lines.size() > FAILURE_OUTPUT_LINES ? lines.size() - FAILURE_OUTPUT_LINES : 0;
		for (size_t i = first; i < lines.size(); i++)
			description += "\n" + lines[i];

		return description;
	}
}

RocketForge::MachineTuning::TrialOutcome RocketForge::MachineTuning::RunTrialProcess(
	const Trial& trial,
	const std::vector<std::string>& arguments,
	const fs::path& resultPath
) {
	// A result that an earlier trial left behind would otherwise count as this one's.
	std::error_code removeError;
	fs::remove(resultPath, removeError);

	ChildProcessOptions options;
	options.executable = CurrentExecutablePath();
	options.arguments = arguments;
	options.workingDirectory = fs::current_path();
	options.environment = {{"ROCKETFORGE_DISABLE_RUN_LOG", "1"}};
	options.stopRequested = Cli::StopRequested;
	if (trial.timeLimitSeconds)
		options.timeLimit = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::duration<double>(*trial.timeLimitSeconds));

	TrialOutcome outcome;
	const auto start = std::chrono::steady_clock::now();
	ChildProcessResult process;

	try {
		process = RunChildProcess(options);
	} catch (const std::exception& error) {
		outcome.end = TrialEnd::Failed;
		outcome.failure = std::string("could not start the trial: ") + error.what();
		return outcome;
	}

	outcome.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

	if (process.end == ChildProcessEnd::Stopped) {
		outcome.end = TrialEnd::Stopped;
		return outcome;
	}

	if (process.end == ChildProcessEnd::TimedOut) {
		outcome.end = TrialEnd::TimedOut;
		outcome.failure = DescribeFailure("over the time limit", process.output);
		return outcome;
	}

	if (process.exitCode != 0) {
		outcome.end = TrialEnd::Failed;
		outcome.failure = DescribeFailure("exit code " + std::to_string(process.exitCode), process.output);
		return outcome;
	}

	std::vector<JsonError> errors;
	const bool loaded = JsonLoadFromFile(resultPath, outcome.result, errors) && errors.empty();

	if (!loaded || outcome.result.overallSps <= 0) {
		outcome.end = TrialEnd::Failed;
		outcome.failure = DescribeFailure("no speed in the trial's result", process.output);
	}

	return outcome;
}
