#include "MainWindow/TrainingStartPreflight.h"

#include <AgentModelPaths.h>
#include <ForgeTraining.h>
#include <TrainingStage.h>
#include <RocketForgeLearner/Opponents/StaticSelectionKey.h>
#include <ParamTesting/ParamTestExpansion.h>
#include <Settings/MachineSettings.h>
#include <StageQueue/StageQueueRunner.h>
#include <StageQueue/UnusedPolicies.h>
#include <StaticOpponents/StaticOpponentSelection.h>
#include <Storage/BuildStorage.h>
#include <TrainingSetup/TrainingSetupSnapshot.h>

#include <QDialog>
#include <QDialogButtonBox>
#include <QHeaderView>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QStringList>
#include <QTableWidget>
#include <QVBoxLayout>

#include <algorithm>
#include <exception>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace RocketForge;
using namespace RocketForgeTraining;

namespace
{
    enum class AgentSetupMismatchChoice
    {
        UseSaved,
        UseCurrent,
        Cancel,
    };

    QTableWidgetItem* SetupDiffItem(const QString& text)
    {
        auto* item = new QTableWidgetItem(text);
        item->setFlags(item->flags() & ~Qt::ItemIsEditable);
        item->setToolTip(text);

        return item;
    }

    AgentSetupMismatchChoice PromptAgentSetupMismatch(
        QWidget* parent,
        int stageIndex,
        const QString& stageName,
        const QString& segmentId,
        bool startNewFromSource,
        const std::vector<AgentSetupDiff>& diffs)
    {
        QDialog dialog(parent);
        dialog.setWindowTitle("Agent Setup Changed");

        auto* layout = new QVBoxLayout(&dialog);
        const QString intro = startNewFromSource
            ? QString(
                "Stage %1 (%2) is starting a new segment from checkpoint %3, but the current Agent setup "
                "does not match the setup saved with that source segment.")
                .arg(stageIndex + 1)
                .arg(stageName)
                .arg(segmentId)
            : QString(
                "Stage %1 (%2) is continuing segment %3, but the current Agent setup "
                "does not match the setup saved with that segment.")
                .arg(stageIndex + 1)
                .arg(stageName)
                .arg(segmentId);
        auto* label = new QLabel(intro, &dialog);
        label->setWordWrap(true);
        layout->addWidget(label);

        auto* table = new QTableWidget((int)diffs.size(), 3, &dialog);
        table->setHorizontalHeaderLabels({ "Field", "Saved", "Current" });
        table->setEditTriggers(QAbstractItemView::NoEditTriggers);
        table->setSelectionMode(QAbstractItemView::NoSelection);
        table->verticalHeader()->setVisible(false);
        table->horizontalHeader()->setSectionResizeMode(0, QHeaderView::ResizeToContents);
        table->horizontalHeader()->setSectionResizeMode(1, QHeaderView::Stretch);
        table->horizontalHeader()->setSectionResizeMode(2, QHeaderView::Stretch);

        for (int row = 0; row < (int)diffs.size(); ++row) {
            const AgentSetupDiff& diff = diffs[row];
            table->setItem(row, 0, SetupDiffItem(QString::fromStdString(diff.field)));
            table->setItem(row, 1, SetupDiffItem(QString::fromStdString(diff.savedValue)));
            table->setItem(row, 2, SetupDiffItem(QString::fromStdString(diff.currentValue)));
        }

        table->resizeRowsToContents();
        layout->addWidget(table);

        const QString detailText = startNewFromSource
            ? "Use Saved Agent Setup keeps the new segment compatible with the source checkpoint. "
              "Use Current Agent Setup trains the new segment with the current Agent values."
            : "Use Saved Agent Setup keeps training compatible with the existing segment. "
              "Use Current Agent Setup updates the segment metadata to the current Agent values.";
        auto* detail = new QLabel(detailText, &dialog);
        detail->setWordWrap(true);
        layout->addWidget(detail);

        AgentSetupMismatchChoice choice = AgentSetupMismatchChoice::Cancel;
        auto* buttons = new QDialogButtonBox(&dialog);
        QPushButton* savedButton = buttons->addButton("Use Saved Agent Setup", QDialogButtonBox::AcceptRole);
        QPushButton* currentButton = buttons->addButton("Use Current Agent Setup", QDialogButtonBox::ActionRole);
        QPushButton* cancelButton = buttons->addButton(QDialogButtonBox::Cancel);

        QObject::connect(savedButton, &QPushButton::clicked, [&]() {
            choice = AgentSetupMismatchChoice::UseSaved;
            dialog.accept();
        });
        QObject::connect(currentButton, &QPushButton::clicked, [&]() {
            choice = AgentSetupMismatchChoice::UseCurrent;
            dialog.accept();
        });
        QObject::connect(cancelButton, &QPushButton::clicked, [&]() {
            choice = AgentSetupMismatchChoice::Cancel;
            dialog.reject();
        });

        layout->addWidget(buttons);
        dialog.resize(760, 420);

        return dialog.exec() == QDialog::Accepted ? choice : AgentSetupMismatchChoice::Cancel;
    }

    bool PromptAssignMissingAgentSetup(
        QWidget* parent,
        int stageIndex,
        const QString& stageName,
        const QString& segmentId,
        bool startNewFromSource,
        const AgentSetupSnapshot& currentSetup)
    {
        QMessageBox message(parent);
        message.setIcon(QMessageBox::Warning);
        message.setWindowTitle("Agent Setup Missing");
        message.setText(startNewFromSource
            ? QString(
                "Stage %1 (%2) is starting a new segment from checkpoint %3, but that source segment "
                "does not have a complete saved Agent setup.")
                .arg(stageIndex + 1)
                .arg(stageName)
                .arg(segmentId)
            : QString(
                "Stage %1 (%2) is continuing segment %3, but that segment does not have a complete saved Agent setup.")
                .arg(stageIndex + 1)
                .arg(stageName)
                .arg(segmentId));
        message.setInformativeText(QString(
            "This includes older setup snapshots with no Agent setup and snapshots missing "
            "Observation Builder or Action Parser.\n\n"
            "Assign the current active Agent setup to this segment?\n\n"
            "Observation Builder: %1\n"
            "Action Parser: %2")
            .arg(QString::fromStdString(currentSetup.obsBuilderName))
            .arg(QString::fromStdString(currentSetup.actionParserName)));
        QPushButton* assignButton =
            message.addButton("Assign Current Agent Setup", QMessageBox::AcceptRole);
        message.addButton(QMessageBox::Cancel);
        message.setDefaultButton(assignButton);
        message.exec();

        return message.clickedButton() == assignButton;
    }

    bool AssignCurrentAgentSetupToSegment(
        BuildStorage& storage,
        TrainingSegmentMetadata& segment,
        TrainingSetupSnapshot snapshot,
        const AgentSetupSnapshot& currentSetup,
        std::string* error)
    {
        if (snapshot.agentName.empty())
            snapshot.agentName = currentSetup.agentName;
        if (snapshot.stageName.empty())
            snapshot.stageName = segment.stageName;
        if (snapshot.versionId.empty())
            snapshot.versionId = segment.segmentId;

        snapshot.savedAt = BuildStorage::MakeTimestamp();
        snapshot.agentSetup = currentSetup;

        const std::string setupHash = BuildStorage::MakeSetupHash(snapshot);
        const std::filesystem::path setupPath =
            storage.SegmentRoot(segment.folderName) / TrainingSetupSnapshot::FILE_NAME;

        if (!RocketForge::JsonSaveToFile(snapshot, setupPath, error))
            return false;

        segment.setupHash = setupHash;
        segment.updatedAt = BuildStorage::MakeTimestamp();
        storage.SaveSegment(segment);

        return true;
    }

    /** The Agent setup fields that overrides name directly, by DiffAgentSetupSnapshots' field names. */
    std::set<std::string> AgentFieldsNamedByOverrides(const std::vector<StageParameterOverride>& overrides) {
        std::set<std::string> fields;

        for (const StageParameterOverride& override : overrides) {
            if (override.kind == StageParameterOverrideKind::Hyperparameter && override.group == "Environment")
                fields.insert(override.name == "Obs Builder" ? std::string("Observation Builder") : override.name);
        }

        return fields;
    }

    /** AgentFieldsNamedByOverrides plus the fields a mode change configures along with it. */
    std::set<std::string> AgentFieldsSetByOverrides(
        const ForgeSettings& settings,
        StageSettings entry,
        const std::vector<StageParameterOverride>& overrides
    ) {
        // An override equal to the stage's own value changes nothing below, but the user still chose it.
        std::set<std::string> fields = AgentFieldsNamedByOverrides(overrides);

        if (overrides.empty())
            return fields;

        entry.agentSetupOverride.reset();
        entry.parameterOverrides = overrides;

        try {
            const auto overridden = CreateTrainingStage(settings.agentName, entry.stageName, settings.globals, entry);
            entry.parameterOverrides.clear();
            const auto plain = CreateTrainingStage(settings.agentName, entry.stageName, settings.globals, entry);

            if (overridden && overridden->agent && plain && plain->agent) {
                const std::vector<AgentSetupDiff> changes =
                    DiffAgentSetupSnapshots(CaptureAgentSetupSnapshot(*plain->agent), CaptureAgentSetupSnapshot(*overridden->agent));

                for (const AgentSetupDiff& change : changes)
                    fields.insert(change.field);
            }
        } catch (const std::exception&) {
            // Overrides recorded for another stage may not apply to this one; the names above still count.
        }

        return fields;
    }

    /**
     * Returns no differences when overrides explain them all, on this entry now or on the saved segment when it trained.
     * Otherwise returns every difference that "Use Saved Agent Setup" would undo.
     */
    std::vector<AgentSetupDiff> UnexplainedAgentSetupDiffs(
        const ForgeSettings& settings,
        const StageSettings& entry,
        const TrainingSetupSnapshot& saved,
        std::vector<AgentSetupDiff> diffs
    ) {
        std::set<std::string> explained = AgentFieldsSetByOverrides(settings, entry, entry.parameterOverrides);
        explained.merge(AgentFieldsSetByOverrides(settings, entry, saved.parameterOverrides));

        const bool allExplained =
            std::all_of(diffs.begin(), diffs.end(), [&](const AgentSetupDiff& diff) { return explained.contains(diff.field); });

        if (allExplained)
            return {};

        // The saved setup replaces the fields a mode change configured, but not those an override on this entry names.
        const std::set<std::string> named = AgentFieldsNamedByOverrides(entry.parameterOverrides);
        std::erase_if(diffs, [&](const AgentSetupDiff& diff) { return named.contains(diff.field); });

        return diffs;
    }

    QString FormatSetupDiffText(
        const std::vector<TrainingSetupDiff>& diffs,
        const std::string& savedHash,
        const std::string& currentHash)
    {
        constexpr int MaxDiffLines = 12;

        if (diffs.empty()) {
            return QString(
                "- Saved setup hash: %1\n"
                "- Current setup hash: %2")
                .arg(QString::fromStdString(savedHash),
                     QString::fromStdString(currentHash));
        }

        QStringList lines;
        const int visibleCount = std::min(MaxDiffLines, static_cast<int>(diffs.size()));

        for (int i = 0; i < visibleCount; ++i) {
            const TrainingSetupDiff& diff = diffs[i];
            lines << QString("- %1: %2 -> %3")
                .arg(QString::fromStdString(diff.field),
                     QString::fromStdString(diff.savedValue),
                     QString::fromStdString(diff.currentValue));
        }

        const int remainingCount = static_cast<int>(diffs.size()) - visibleCount;
        if (remainingCount > 0)
            lines << QString("- ... and %1 more").arg(remainingCount);

        return lines.join('\n');
    }

    QString BuildSegmentSetupDiffText(
        const BuildStorage& storage,
        const TrainingSegmentMetadata& segment,
        const TrainingSetupSnapshot& currentSnapshot,
        const std::string& currentHash)
    {
        const std::filesystem::path setupPath =
            storage.SegmentRoot(segment.folderName) / TrainingSetupSnapshot::FILE_NAME;
        const std::optional<TrainingSetupSnapshot> savedSnapshot = LoadTrainingSetupSnapshot(setupPath);

        if (!savedSnapshot.has_value()) {
            return QString(
                "- Saved training setup snapshot is missing or unreadable.\n"
                "- Saved setup hash: %1\n"
                "- Current setup hash: %2")
                .arg(QString::fromStdString(segment.setupHash),
                     QString::fromStdString(currentHash));
        }

        return FormatSetupDiffText(
            DiffTrainingSetupSnapshots(savedSnapshot.value(), currentSnapshot),
            segment.setupHash,
            currentHash);
    }
}

namespace ForgeGUI
{
    std::filesystem::path TrainingBuildRoot(const ForgeSettings& settings)
    {
        const std::string buildName = settings.buildName.empty() ? std::string(RocketForge::DEFAULT_BUILD_NAME) : settings.buildName;
        BuildStorage storage(ResolveAgentModelsFolder(settings.agentName), buildName);

        return std::filesystem::absolute(storage.BuildRoot());
    }

    QString StaticOpponentSelectionWarning(const ForgeSettings& settings)
    {
        QStringList enabledStages;

        for (int i = 0; i < (int)settings.stages.size(); ++i) {
            const StageSettings& stage = settings.stages[i];

            if (!StageTrainsAgainstStaticOpponents(settings.agentName, stage.stageName, stage.staticOpponentsEnabled))
                continue;

            const QString stageName = QString::fromStdString(stage.stageName.empty()
                ? std::string("<unnamed>")
                : stage.stageName);
            enabledStages.push_back(QString("%1. %2").arg(i + 1).arg(stageName));
        }

        if (enabledStages.empty())
            return {};

        const std::string buildName = settings.buildName.empty() ? std::string(RocketForge::DEFAULT_BUILD_NAME) : settings.buildName;

        try {
            const std::vector<StaticOpponentSelectionEntry> entries = LoadStaticOpponentSelection(settings.agentName, buildName);

            if (entries.empty()) {
                return QString(
                    "Static Opponents is enabled for one or more stages, but build \"%1\" has no selected static opponents.\n\n"
                    "Stages:\n%2\n\n"
                    "Open Static Opponents... and select at least one model, or uncheck Static Opponents for those stages.")
                    .arg(QString::fromStdString(buildName), enabledStages.join("\n"));
            }

            SyncStaticOpponentSelection(settings.agentName, buildName);
        } catch (const std::exception& e) {
            return QString(
                "Static Opponents is enabled for one or more stages, but build \"%1\" has an invalid static opponent selection.\n\n"
                "Stages:\n%2\n\n"
                "%3\n\n"
                "Open Static Opponents... and update the selection before starting training.")
                .arg(
                    QString::fromStdString(buildName),
                    enabledStages.join("\n"),
                    QString::fromStdString(e.what()));
        } catch (...) {
            return QString(
                "Static Opponents is enabled for one or more stages, but build \"%1\" has an invalid static opponent selection.\n\n"
                "Stages:\n%2\n\n"
                "Open Static Opponents... and update the selection before starting training.")
                .arg(QString::fromStdString(buildName), enabledStages.join("\n"));
        }

        return {};
    }

    QString ApplyMachineSettings(ForgeSettings& settings, const std::filesystem::path& machineSettingsPath)
    {
        const MachineSettingsLoadResult loaded = LoadMachineSettings(machineSettingsPath);

        if (!loaded.ok) {
            QStringList errors;
            for (const std::string& error : loaded.errors)
                errors << QString::fromStdString(error);

            return QString("The machine settings file %1 can't be used. Fix it in Machine Settings... or remove it.\n\n%2")
                .arg(QString::fromStdString(machineSettingsPath.string()), errors.join("\n"));
        }

        settings.globals.executionOverrides = loaded.value.executionOverrides;
        settings.globals.fitGamesToStages = true;
        return {};
    }

    std::vector<std::string> ValidateSettingsForStart(const ForgeSettings& settings)
    {
        const std::string buildName = BuildNameOrDefault(settings);
        const SegmentInspector inspect = [&buildName](const std::string& agentName, const std::string&, const std::string& segmentId) {
            return InspectSegmentFromDisk(agentName, buildName, segmentId);
        };

        std::vector<std::string> errors = ValidateForgeSettings(settings);
        const std::vector<std::string> buildErrors = ValidateParamTestAgainstBuild(settings, inspect);
        const std::vector<std::string> planErrors = ValidateQueuePlan(settings);
        errors.insert(errors.end(), buildErrors.begin(), buildErrors.end());
        errors.insert(errors.end(), planErrors.begin(), planErrors.end());

        return errors;
    }

    bool ConfirmChangedFinishedSegments(QWidget* parent, ForgeSettings& settings) {
        if (settings.stages.empty() || settings.agentName.empty())
            return true;

        const BuildStorage storage(ResolveAgentModelsFolder(settings.agentName), BuildNameOrDefault(settings));
        std::vector<FinishedEntryChange> finished;

        try {
            finished = FindFinishedEntriesWithChangedOverrides(settings, storage);
        } catch (const std::exception& error) {
            QMessageBox::warning(parent, "Cannot start training", QString::fromUtf8(error.what()));
            return false;
        }

        if (finished.empty())
            return true;

        QStringList rows;

        for (const FinishedEntryChange& entry : finished) {
            const QString stageName = QString::fromStdString(settings.stages[entry.stageIndex].stageName);
            rows << QString("Segment %1 (%2) finished as %3:\n%4")
                        .arg(entry.stageIndex + 1)
                        .arg(stageName, QString::fromStdString(entry.segmentId), FormatSetupDiffText(entry.changes, {}, {}));
        }

        QMessageBox message(parent);
        message.setIcon(QMessageBox::Question);
        message.setWindowTitle("Finished Segments Changed");
        message.setText("These segments already reached their target, and their overrides have changed since:\n\n" + rows.join("\n\n"));
        message.setInformativeText("Train Again trains each of them as a new segment from where it first started, "
                                   "and then the segments after it that build on it. The finished segments stay in the build.\n\n"
                                   "Keep Finished skips them, so the changes have no effect.");
        QPushButton* trainButton = message.addButton("Train Again", QMessageBox::AcceptRole);
        QPushButton* keepButton = message.addButton("Keep Finished", QMessageBox::ActionRole);
        message.addButton(QMessageBox::Cancel);
        message.setDefaultButton(trainButton);
        message.exec();

        if (message.clickedButton() == keepButton)
            return true;
        if (message.clickedButton() != trainButton)
            return false;

        ForgeSettings restarted = settings;
        RestartFinishedEntries(restarted, storage, finished);

        const std::vector<QueueCheckpoint> checkpoints = ResolveQueueCheckpoints(restarted, storage);

        for (const FinishedEntryChange& entry : finished) {
            const std::string& startId = checkpoints[entry.stageIndex].segmentId;

            // Empty for a new model, or when the row before it is trained again too.
            if (startId.empty())
                continue;

            const std::optional<TrainingSegmentMetadata> start = storage.LoadSegmentById(startId);
            const std::optional<ResolvedCheckpoint> latest = start ? storage.LatestSegmentCheckpoint(start->folderName) : std::nullopt;

            if (latest && latest->timesteps < restarted.stages[entry.stageIndex].EffectiveTarget())
                continue;

            const QString problem =
                latest ? "is already at its target, so there is nothing to train again" : "no longer has a checkpoint in this build";
            QMessageBox::warning(
                parent,
                "Cannot start training",
                QString("Segment %1 starts from %2, which %3.\n\n"
                        "Change its target, or choose another start under Bootstrap Segment From.")
                    .arg(entry.stageIndex + 1)
                    .arg(QString::fromStdString(startId), problem)
            );
            return false;
        }

        // The new segments can take a version that a later row asks for.
        const std::vector<std::string> planErrors = ValidateQueuePlan(restarted);

        if (!planErrors.empty()) {
            QMessageBox::warning(parent, "Cannot start training", QString::fromStdString(planErrors.front()));
            return false;
        }

        settings = std::move(restarted);
        return true;
    }

    bool ResolveAgentSetupOverridesForContinuation(QWidget* parent, ForgeSettings& settings)
    {
        if (settings.stages.empty() || settings.agentName.empty() || settings.buildName.empty())
            return true;

        BuildStorage storage(ResolveAgentModelsFolder(settings.agentName), settings.buildName);
        const auto checkpoints = ResolveQueueCheckpoints(settings, storage);

        for (int i = 0; i < (int)settings.stages.size(); ++i) {
            StageSettings& entry = settings.stages[i];
            entry.agentSetupOverride.reset();

            const QueueCheckpoint& checkpoint = checkpoints[i];

            // The row starts from what the row before it is about to train, so the answer for that row holds for this one too.
            const bool followsTrainingRow =
                checkpoint.kind == ActionKind::StartNew && !IsChainStart(settings, i) && checkpoints[i - 1].kind != ActionKind::Skip;

            if (followsTrainingRow) {
                entry.agentSetupOverride = settings.stages[i - 1].agentSetupOverride;
                entry.preserveRestoredAgentSetup = settings.stages[i - 1].preserveRestoredAgentSetup;
                continue;
            }

            if (checkpoint.kind == ActionKind::Skip || checkpoint.segmentId.empty())
                continue;

            const bool startNewFromSource = checkpoint.kind == ActionKind::StartNew;
            std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(checkpoint.segmentId);

            if (!segment.has_value())
                continue;

            const std::filesystem::path setupPath = storage.SegmentRoot(segment->folderName) / TrainingSetupSnapshot::FILE_NAME;

            // A setup that exists but can't be read must stop the run, never be offered for overwriting as "missing".
            std::optional<TrainingSetupSnapshot> savedSnapshot;

            try {
                savedSnapshot = LoadExistingTrainingSetupSnapshot(setupPath);
            } catch (const std::exception& error) {
                QMessageBox::warning(parent, "Cannot start training", QString::fromUtf8(error.what()));
                return false;
            }

            auto currentStage = CreateTrainingStage(settings.agentName, entry.stageName, settings.globals, entry);

            if (!currentStage || !currentStage->agent)
                continue;

            AgentSetupSnapshot currentSetup = CaptureAgentSetupSnapshot(*currentStage->agent);

            if (savedSnapshot && savedSnapshot->agentSetup) {
                // What a lineage passes on follows the checkpoint automatically,
                // even if the user chooses current network/training settings in the existing setup comparison.
                CopyAgentLineage(currentSetup, *savedSnapshot->agentSetup);
                entry.agentSetupOverride = currentSetup;
            }

            if (!savedSnapshot.has_value() || !savedSnapshot->agentSetup.has_value()) {
                try {
                    currentSetup = ResolveSavedAgentSetup(savedSnapshot, currentSetup);
                } catch (const std::exception& error) {
                    QMessageBox::warning(parent, "Cannot start training", QString::fromUtf8(error.what()));
                    return false;
                }

                entry.agentSetupOverride = currentSetup;

                const QString stageName = QString::fromStdString(entry.stageName);
                const QString savedSegmentId = QString::fromStdString(segment->segmentId);

                if (!PromptAssignMissingAgentSetup(parent, i, stageName, savedSegmentId, startNewFromSource, currentSetup))
                    return false;

                TrainingSetupSnapshot snapshotToSave = savedSnapshot.value_or(TrainingSetupSnapshot{});
                std::string error = {};

                if (!AssignCurrentAgentSetupToSegment(storage, segment.value(), snapshotToSave, currentSetup, &error)) {
                    QMessageBox::warning(
                        parent,
                        "Agent Setup Missing",
                        QString("Failed to assign current Agent setup to segment %1.\n\n%2")
                            .arg(savedSegmentId)
                            .arg(QString::fromStdString(error)));
                    return false;
                }

                continue;
            }

            const std::vector<AgentSetupDiff> diffs = UnexplainedAgentSetupDiffs(
                settings,
                entry,
                *savedSnapshot,
                DiffAgentSetupSnapshots(savedSnapshot->agentSetup.value(), currentSetup)
            );

            if (diffs.empty())
                continue;

            const AgentSetupMismatchChoice choice = PromptAgentSetupMismatch(
                parent,
                i,
                QString::fromStdString(entry.stageName),
                QString::fromStdString(segment->segmentId),
                startNewFromSource,
                diffs);

            if (choice == AgentSetupMismatchChoice::Cancel)
                return false;

            if (choice == AgentSetupMismatchChoice::UseSaved) {
                entry.agentSetupOverride = savedSnapshot->agentSetup.value();
                entry.preserveRestoredAgentSetup = true;
            } else if (checkpoint.kind == ActionKind::Continue && !entry.paramTestOrigin &&
                       entry.parameterOverrides == savedSnapshot->parameterOverrides) {
                // With edited overrides, ConfirmContinueSegmentMetadataOverwrite still asks whether to overwrite the segment,
                // and it stops a param test, whose arms must each train under one setup.
                entry.allowSegmentSetupMismatch = true;
            }
        }

        return true;
    }

    bool ConfirmContinueSegmentMetadataOverwrite(QWidget* parent, ForgeSettings& settings)
    {
        if (settings.stages.empty() || settings.buildName.empty())
            return true;

        const std::string& buildName = settings.buildName;
        BuildStorage storage(ResolveAgentModelsFolder(settings.agentName), buildName);
        const auto checkpoints = ResolveQueueCheckpoints(settings, storage);

        for (int i = 0; i < (int)settings.stages.size(); ++i) {
            StageSettings& entry = settings.stages[i];
            const QueueCheckpoint& checkpoint = checkpoints[i];

            if (checkpoint.kind != ActionKind::Continue || checkpoint.segmentId.empty() || entry.allowSegmentSetupMismatch)
                continue;

            std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(checkpoint.segmentId);

            if (!segment.has_value())
                continue;

            auto stage = CreateTrainingStage(settings.agentName, entry.stageName, settings.globals, entry);

            if (!stage)
                continue;

            stage->ApplySegmentId(segment->segmentId, entry.versionNotes);
            stage->ApplyParameterOverrides();

            RocketForge::LearnerRuntimeConfig& runtimeConfig = stage->learnerConfig.runtime;
            runtimeConfig.buildName = buildName;
            runtimeConfig.segmentId = segment->segmentId;
            runtimeConfig.trainingStageName = segment->stageName;
            runtimeConfig.staticOpponentsRegistryPath = storage.StaticOpponentsPath();
            runtimeConfig.skillReferencesRegistryPath = storage.SkillReferencesPath();
            TrainingSetupSnapshot snapshot = MakeTrainingSetupSnapshot(stage.get(), segment->segmentId);
            const std::string setupHash = BuildStorage::MakeSetupHash(snapshot);

            if (storage.SegmentSetupHashMatches(segment.value(), snapshot, setupHash))
                continue;

            const QString differences = BuildSegmentSetupDiffText(storage, segment.value(), snapshot, setupHash);

            if (entry.paramTestOrigin && settings.paramTest) {
                const std::string& armName = settings.paramTest->arms.at(entry.paramTestOrigin->armIndex).name;
                QMessageBox::warning(
                    parent,
                    "Cannot start training",
                    QString("Arm \"%1\" has trained part of %2 with a different setup than it has now:\n%3\n\n"
                            "Reset the arm to train it again, or change its setup back.")
                        .arg(QString::fromStdString(armName), QString::fromStdString(segment->segmentId), differences)
                );
                return false;
            }

            const QString message = QString("Segment %1 (%2) continues %3, which was trained on stage \"%4\" with a different setup:\n%5")
                                        .arg(
                                            QString::number(i + 1),
                                            QString::fromStdString(entry.stageName),
                                            QString::fromStdString(segment->segmentId),
                                            QString::fromStdString(segment->stageName),
                                            differences
                                        );
            const bool isTransfer = entry.transfer.has_value();
            const QString transferNote = isTransfer ? " The teacher's fade starts over." : "";

            QMessageBox prompt(parent);
            prompt.setIcon(QMessageBox::Warning);
            prompt.setWindowTitle("Segment Setup Changed");
            prompt.setText(message);
            prompt.setInformativeText(
                "Start New Segment trains on from the latest checkpoint in a new segment and keeps this one as it is." + transferNote +
                "\n\n"
                "Overwrite keeps training the same segment and replaces its saved setup."
            );
            QPushButton* newButton = prompt.addButton("Start New Segment", QMessageBox::AcceptRole);
            QPushButton* overwriteButton = prompt.addButton("Overwrite", QMessageBox::DestructiveRole);
            prompt.addButton(QMessageBox::Cancel);
            prompt.setDefaultButton(isTransfer ? overwriteButton : newButton);
            prompt.exec();

            if (prompt.clickedButton() == overwriteButton)
                entry.allowSegmentSetupMismatch = true;
            else if (prompt.clickedButton() != newButton)
                return false;

            entry.setupChangesConfirmed = true;

            // Without allowSegmentSetupMismatch the runner itself branches a new segment from the latest checkpoint.
        }

        return true;
    }

    bool ConfirmUnusedPolicies(QWidget* parent, ForgeSettings& settings, const std::filesystem::path& settingsPath) {
        const BuildStorage storage(ResolveAgentModelsFolder(settings.agentName), BuildNameOrDefault(settings));
        const std::vector<UnusedPolicies> unused = FindUnusedPolicies(settings, storage, settingsPath);

        if (unused.empty())
            return true;

        QStringList starts;

        for (const UnusedPolicies& entry : unused) {
            const QString segmentId = QString::fromStdString(entry.startSegmentId);
            if (!starts.contains(segmentId))
                starts << segmentId;
        }

        QMessageBox prompt(parent);
        prompt.setIcon(QMessageBox::Question);
        prompt.setWindowTitle("Files From Later Training");
        prompt.setText(QString("Continuing from %1. Later training left %2 that this run won't use.")
                           .arg(starts.join(", "), QString::fromStdString(DescribeUnusedPolicies(unused))));
        prompt.setInformativeText("Delete removes them for good once training has loaded its checkpoint. Keep leaves them in the build.\n\n"
                                  "Segments and their checkpoints stay either way; delete those in File Management.");
        QPushButton* deleteButton = prompt.addButton("Delete", QMessageBox::AcceptRole);
        QPushButton* keepButton = prompt.addButton("Keep", QMessageBox::ActionRole);
        prompt.addButton(QMessageBox::Cancel);
        prompt.setDefaultButton(deleteButton);
        prompt.exec();

        settings.globals.deleteUnusedPolicies = prompt.clickedButton() == deleteButton;

        return prompt.clickedButton() == deleteButton || prompt.clickedButton() == keepButton;
    }
}
