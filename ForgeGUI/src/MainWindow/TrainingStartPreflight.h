#pragma once

#include <QString>

#include <Settings/ForgeSettings.h>

#include <filesystem>
#include <string>
#include <vector>

class QWidget;

/**
 * Checks the Training tab makes before it dispatches a queue run,
 * prompting the user where a saved segment and the current setup disagree.
 */
namespace ForgeGUI
{
    /** Resolves the build folder the queue's learner writes, without creating a segment. */
    std::filesystem::path TrainingBuildRoot(const RocketForgeTraining::ForgeSettings& settings);

    /**
     * Loads this machine's execution settings into settings.globals.executionOverrides.
     * Returns why the file can't be used, naming it, or an empty string; a missing file adds nothing.
     */
    QString ApplyMachineSettings(RocketForgeTraining::ForgeSettings& settings, const std::filesystem::path& machineSettingsPath);

    /** Everything that stops settings from starting: ValidateForgeSettings, then for a param test its checks against the build. */
    std::vector<std::string> ValidateSettingsForStart(const RocketForgeTraining::ForgeSettings& settings);

    /** Returns why the queue's Static Opponents selection can't be used, or an empty string when it can. */
    QString StaticOpponentSelectionWarning(const RocketForgeTraining::ForgeSettings& settings);

    /**
     * Asks what to do with finished rows whose overrides were edited since they trained, which the run would skip.
     * Train Again resets those rows in settings so the run trains them as new segments.
     * Returns false when the user cancels or a row has nothing left to train.
     */
    bool ConfirmChangedFinishedSegments(QWidget* parent, RocketForgeTraining::ForgeSettings& settings);

    /**
     * Compares each continued or source segment's saved Agent setup with the current one,
     * and asks the user which to train with, except about fields that only differ because of overrides.
     * Sets each stage's agentSetupOverride accordingly.
     * Returns false when the user cancels or a saved setup can't be read.
     */
    bool ResolveAgentSetupOverridesForContinuation(QWidget* parent, RocketForgeTraining::ForgeSettings& settings);

    /**
     * Asks before continuing a segment whose saved training setup differs from its row's:
     * train on in a new segment, or overwrite the saved setup (sets allowSegmentSetupMismatch).
     * A param test's arm can do neither, so it's told what changed instead.
     * Returns false when the user cancels or an arm's setup changed.
     */
    bool ConfirmContinueSegmentMetadataOverwrite(QWidget* parent, RocketForgeTraining::ForgeSettings& settings);

    /**
     * Asks whether to delete or keep what later training left that this run won't use, as FindUnusedPolicies lists it.
     * Delete sets globals.deleteUnusedPolicies, and the run deletes the files once it has loaded its checkpoint.
     * Returns false when the user cancels.
     */
    bool ConfirmUnusedPolicies(QWidget* parent, RocketForgeTraining::ForgeSettings& settings, const std::filesystem::path& settingsPath);
}
