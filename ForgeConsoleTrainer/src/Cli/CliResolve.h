#pragma once

#include "CliArgs.h"

#include "Storage/BuildStorage.h"
#include "TrainingSetup/SegmentVersioning.h"

#include <RocketForgeLearner/Opponents/StaticSelectionKey.h>

#include <filesystem>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace RocketForgeTraining {
	class TrainingBuildLock;
}

namespace RocketForge::Cli {

/**
 * Returns value when it is in known.
 * Otherwise throws CliUsageError: "unknown <kind> '<value>'. Did you mean: a, b? Run `ForgeConsoleTrainer <listCommand>`".
 */
std::string RequireKnownName(const std::string& kind, const std::string& value, const std::vector<std::string>& known, const std::string& listCommand);

/** savedAgent, else "example-agent": the agent --agent defaults to. */
std::string DefaultAgentName(const std::string& savedAgent);

/** --agent, else savedAgent, else "example-agent"; validated against known. */
std::string ResolveAgentName(const CliArgs& args, const std::string& savedAgent, const std::vector<std::string>& known);

/** ResolveAgentName over the GUI-selected agent and the registered agents. Never writes the selection. */
std::string ResolveAgent(const CliArgs& args);

/** Throws CliUsageError when presetName could never name a preset file; whether the file exists is not checked. */
void RequireValidPresetName(const std::string& presetName, const std::string& agentName);

/**
 * --preset validated against the agent's presets, else the selected preset, else "main".
 * Throws CliUsageError for --preset with --file unless allowBoth.
 * With both, --file is the settings read and the preset file is never opened, so --preset is checked as a name only.
 */
std::string ResolvePresetName(const CliArgs& args, const std::string& agentName, bool allowBoth = false);

/** The resolved "preset" value commands print: "(file)" when --file chose the settings, else ResolvePresetName. */
std::string ResolvedPresetLabel(const CliArgs& args, const std::string& agentName);

/** --file (relative paths resolve from the working directory), else the resolved preset's settings file. allowBoth as in ResolvePresetName. */
std::filesystem::path ResolveSettingsPath(const CliArgs& args, const std::string& agentName, bool allowBoth = false);

/** --file (relative paths resolve from the working directory), else presetName's settings file. */
std::filesystem::path SettingsPathForPreset(const CliArgs& args, const std::string& agentName, const std::string& presetName);

/** --stage validated against the registered stages; empty when absent and not required. */
std::string ResolveStage(const CliArgs& args, bool required);

/**
 * --build validated against the agent's builds, else the settings file's buildName, else RocketForge::DEFAULT_BUILD_NAME.
 * Throws CliUsageError when an explicit --file is missing, and CliRuntimeError when the settings file fails to load.
 */
std::string ResolveBuild(const CliArgs& args, const std::string& agentName, const std::filesystem::path& settingsPath);

/** --segment, else the build's active segment; throws CliRuntimeError when the build has neither. */
RocketForge::SegmentVersionSummary ResolveSegment(const CliArgs& args, const std::string& agentName, const std::string& buildName);

/** --checkpoint timesteps, else the newest checkpoint; autosaves count, and a durable checkpoint wins a tie. */
RocketForgeTraining::ResolvedCheckpoint ResolveCheckpoint(const CliArgs& args, const std::filesystem::path& segmentRoot);

/**
 * Holds the build's writer lock, so a running trainer or GUI session keeps the build to itself.
 * Throws CliRuntimeError when the build is in use.
 */
std::unique_ptr<RocketForgeTraining::TrainingBuildLock> LockAgentBuild(const std::string& agentName, const std::string& buildName);

/** Prints "name: value" pairs on one line, e.g. "agent: x  build: y  segment: z". */
void PrintResolved(std::ostream& out, const std::vector<std::pair<std::string, std::string>>& fields);

}
