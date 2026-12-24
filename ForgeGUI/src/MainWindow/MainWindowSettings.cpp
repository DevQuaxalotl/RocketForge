#include "MainWindow/mainwindow.h"
#include "ui_mainwindow.h"

#include "Debug/DebugTabWidget.h"
#include "MainWindow/MachineSettingsDialog.h"
#include "MainWindow/TrainingStartPreflight.h"
#include "ModelBenchmark/ModelBenchmarkWidget.h"
#include "ParamTesting/ParamTestingWidget.h"
#include "RewardVisualizer/ImpactAnalysisWidget.h"
#include "SaveConversionPrompt.h"
#include "StaticOpponentSelectionDialog.h"
#include "TrainingSetup/TrainingQueueWidget.h"
#include "TrainingSetup/TrainingSetupWindow.h"
#include "VersionManagementDialog.h"
#include "Widgets/AgentComboBox.h"
#include "Widgets/BuildComboBox.h"

#include <AgentModelPaths.h>
#include <Utils/BotScaffold.h>
#include <ForgeTraining.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <StageRegistry.h>
#include <TrainingStage.h>
#include <StaticOpponents/SkillReferenceSelection.h>
#include <StaticOpponents/StaticOpponentSelection.h>
#include <StageQueue/QueueFileChanges.h>
#include <StageQueue/StageQueueRunner.h>
#include <Storage/BuildStorage.h>
#include <Storage/SettingsFileLock.h>
#include <Storage/TrainingBuildLock.h>
#include <TrainingSetup/BuildRename.h>
#include <TrainingSetup/TrainingSetupSnapshot.h>
#include <TrainingSetup/VersionManagement.h>

#include <QCoreApplication>
#include <QInputDialog>
#include <QLineEdit>
#include <QMessageBox>
#include <QProcess>
#include <QPushButton>
#include <QRegularExpression>
#include <QSignalBlocker>
#include <QStatusBar>
#include <QTimer>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <exception>
#include <filesystem>
#include <memory>
#include <vector>

using namespace RocketForgeTraining;
using namespace ForgeGUI;

namespace
{
    constexpr int StatusMessageMilliseconds = 2000;

    QString ProposedNextBuildName(const std::string& agentName)
    {
        int next = 1;
        static const QRegularExpression rxVersion(R"(^V(\d+)$)", QRegularExpression::CaseInsensitiveOption);

        for (const BuildSummary& build : ListAgentBuilds(agentName)) {
            const QRegularExpressionMatch match = rxVersion.match(QString::fromStdString(build.buildName));

            if (!match.hasMatch())
                continue;

            bool ok = false;
            const int number = match.captured(1).toInt(&ok);
            if (ok)
                next = std::max(next, number + 1);
        }

        return QString("V%1").arg(next);
    }

    QString DescribeUnreadableSettings(const std::filesystem::path& path, const std::vector<RocketForge::JsonError>& errors) {
        QString text = QString("The settings file %1 can't be read, so it won't be saved to:").arg(QString::fromStdString(path.string()));

        for (const RocketForge::JsonError& error : errors)
            text += "\n  " + QString::fromStdString(error.ToString());

        return text + "\nRepair or delete the file, then press Start Training to load it again.";
    }
}

// ---------------------------------------------------------------------------
// Loading and saving
// ---------------------------------------------------------------------------

void MainWindow::LoadOrCreateForgeSettings()
{
    const std::string agent = m_currentAgent.toStdString();

    if (agent.empty())
        return;

    m_settingsLoadError.clear();
    const std::filesystem::path path = CurrentSettingsPath();
    ForgeSettingsLoadResult result = LoadForgeSettings(path);

    ForgeSettings settings;

    if (result.ok) {
        settings = result.value;
    } else if (m_currentPreset.toStdString() != MAIN_PRESET_NAME) {
        // Showing defaults here would let the next auto-save overwrite the preset, so leave the file alone and show main.
        AppendLog(QString("Preset '%1' could not be loaded:").arg(m_currentPreset), "#cc6666");
        for (const RocketForge::JsonError& error : result.errors)
            AppendLog("  " + QString::fromStdString(error.ToString()), "#cc6666");

        m_currentPreset = QString::fromStdString(MAIN_PRESET_NAME);
        SaveSelectedPreset(agent, MAIN_PRESET_NAME, m_appStatePath);
        RefreshPresetCombo();
        LoadOrCreateForgeSettings();
        return;
    } else {
        const std::filesystem::path examplePath = GetExampleForgeSettingsPath(agent);

        if (!std::filesystem::exists(path) && std::filesystem::exists(examplePath)) {
            std::filesystem::copy_file(examplePath, path);
            result = LoadForgeSettings(path);
        }

        settings = result.ok ? result.value : MakeDefaultForgeSettings(agent, "");

        // The defaults only fill the window: saving them would replace a file the user may still be able to repair.
        if (!result.ok && std::filesystem::exists(path)) {
            m_settingsLoadError = DescribeUnreadableSettings(path, result.errors);
            AppendLog(m_settingsLoadError, "#cc6666");
        }
    }

    // Populating the UI fires its change signals, which must not schedule a save of what was just loaded.
    m_autoSaveSuspended = true;
    m_loadedParamTest = settings.paramTest;
    m_loadedGlobals = settings.globals;

    RefreshBuildCombo(BuildToShow(settings));
    m_queueWidget->SetAgentName(QString::fromStdString(settings.agentName));
    m_queueWidget->SetBuildName(CurrentBuildName());
    m_queueWidget->SetStages(settings.stages);

    ui->metricsCheck->setChecked(settings.globals.metricsEnabled);
    ui->debugMetricsCheck->setChecked(settings.globals.debugMetrics);
    ui->persistSnapshotsCheck->setChecked(settings.globals.persistSegmentSnapshotsDuringTraining);

    m_autoSaveSuspended = false;
    RememberPresetFile();
    UpdatePresetControls();
    SyncFileManagementContext();
}

QString MainWindow::BuildToShow(const ForgeSettings& settings) {
    const std::vector<BuildSummary> builds = ListAgentBuilds(settings.agentName);
    const auto isNamed = [&](const BuildSummary& build) { return build.buildName == BuildNameOrDefault(settings); };
    const bool namesSegment = std::any_of(settings.stages.begin(), settings.stages.end(), [](const StageSettings& stage) {
        return !stage.createdSegmentId.empty() || !stage.bootstrap.selectedExistingVersionId.empty() ||
            !stage.bootstrap.sourceVersionId.empty();
    });

    // A new preset holds the default name without anyone having chosen it.
    const bool neverChosen = BuildNameOrDefault(settings) == RocketForge::DEFAULT_BUILD_NAME && !namesSegment;
    if (neverChosen && !builds.empty() && std::none_of(builds.begin(), builds.end(), isNamed))
        return QString::fromStdString(builds.front().buildName);

    return QString::fromStdString(settings.buildName);
}

void MainWindow::RememberPresetFile() {
    m_queueEditBase.reset();
    m_queueEditsUnsaved = false;
    m_queueWidget->ClearRowsRearranged();

    const ForgeSettingsLoadResult file = LoadForgeSettings(CurrentSettingsPath());
    if (!file.ok)
        return;

    m_queueEditBase = QueueEditBase{file.value, {}};
    m_queueEditBase->shown = BuildForgeSettingsFromUI(); // Reads what the file holds that the window doesn't show.
}

ForgeSettings MainWindow::BuildForgeSettingsFromUI() const
{
    ForgeSettings settings;
    settings.schemaVersion                  = kForgeSettingsSchemaVersion;
    settings.agentName                      = m_currentAgent.toStdString();
    settings.buildName                      = CurrentBuildName().toStdString();
    settings.globals = m_loadedGlobals; // Keeps the settings that have no control here.
    settings.globals.metricsEnabled         = ui->metricsCheck->isChecked();
    settings.globals.debugMetrics = ui->debugMetricsCheck->isChecked();
    settings.globals.render                 = false;   // Queue training never renders; use the Debug tab.
    settings.globals.persistSegmentSnapshotsDuringTraining = ui->persistSnapshotsCheck->isChecked();
    settings.stages                         = m_queueWidget->Stages();
    settings.paramTest                      = m_loadedParamTest;

    // The list belongs to the build it was recorded in.
    if (m_queueEditBase && m_queueEditBase->file.buildName == settings.buildName)
        settings.finishedRunSegmentIds = m_queueEditBase->file.finishedRunSegmentIds;

    return settings;
}

void MainWindow::OnQueueChanged()
{
    m_queueEditsUnsaved = true;
    m_saveDebounceTimer->start();
}

void MainWindow::OnResetProgressRequested()
{
    const ForgeSettings settings = BuildForgeSettingsFromUI();
    const QueueProgressDescription progress = DescribeQueueProgress(settings);

    if (progress.recordedCount == 0)
        return;

    const QString buildName = QString::fromStdString(BuildNameOrDefault(settings));
    const QString message = "Forget this queue's recorded progress so the next run starts it over?\n\n" +
        QString::fromStdString(progress.text) + QString("Trained segments stay in build %1.").arg(buildName);

    const QMessageBox::StandardButton answer =
        QMessageBox::question(this, "Reset Progress", message, QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Cancel);

    QString error;
    if (answer == QMessageBox::Yes && !ResetQueueProgressNow(&error))
        QMessageBox::warning(this, "Reset Progress", "The progress was not reset.\n\n" + error);
}

bool MainWindow::ResetQueueProgressNow(QString* error)
{
    if (m_trainingActive || m_loadedParamTest) {
        *error = "The queue is locked while it trains or shows a param test.";
        return false;
    }

    // The file is written first so a refused save, such as another trainer holding the build, leaves the queue as it was.
    // Saving the queue itself takes over any progress another program recorded, which the reset then clears too.
    if (!WriteSettingsToPreset(BuildForgeSettingsFromUI(), error))
        return false;

    ForgeSettings settings = BuildForgeSettingsFromUI();
    ResetQueueProgress(settings);
    if (!WriteSettingsToPreset(settings, error))
        return false;

    m_queueWidget->SetStages(settings.stages);
    RememberPresetFile();
    m_saveDebounceTimer->stop();
    statusBar()->showMessage("Progress reset.", StatusMessageMilliseconds);

    return true;
}

bool MainWindow::WriteSettingsToPreset(ForgeSettings settings, QString* error) {
    if (!m_settingsLoadError.isEmpty()) {
        *error = m_settingsLoadError;
        return false;
    }

    std::unique_ptr<TrainingBuildLock> buildLock;
    std::unique_ptr<SettingsFileLock> settingsLock;

    try {
        // Taking the lock would create the folder of a build that this agent doesn't have.
        if (!settings.buildName.empty() && std::filesystem::exists(TrainingBuildRoot(settings)))
            buildLock = std::make_unique<TrainingBuildLock>(TrainingBuildRoot(settings));

        settingsLock = std::make_unique<SettingsFileLock>(CurrentSettingsPath());
    } catch (const std::exception& lockError) {
        *error = QString::fromUtf8(lockError.what());
        return false;
    }

    const PresetFileChange change = ResolvePresetFileChange(settings, error);
    if (change == PresetFileChange::Refused)
        return false;

    std::string saveError;

    if (!RocketForge::JsonSaveToFile(settings, CurrentSettingsPath(), &saveError)) {
        *error = QString::fromStdString(saveError);
        return false;
    }

    if (change == PresetFileChange::Adopted) {
        m_queueWidget->SetStages(settings.stages);
        AppendLog("Took over the progress another program recorded in this preset.");
    }

    RememberPresetFile();

    return true;
}

MainWindow::PresetFileChange MainWindow::ResolvePresetFileChange(ForgeSettings& settings, QString* error) {
    const std::filesystem::path path = CurrentSettingsPath();
    if (!std::filesystem::exists(path))
        return PresetFileChange::None;

    const ForgeSettingsLoadResult onDisk = LoadForgeSettings(path);

    if (!onDisk.ok) {
        *error = DescribeUnreadableSettings(path, onDisk.errors);
        return PresetFileChange::Refused;
    }

    if (m_queueEditBase && IsSameSettingsFile(m_queueEditBase->file, onDisk.value))
        return PresetFileChange::None;

    const bool sameRowOrder = !m_queueWidget->RowsRearranged();
    if (m_queueEditBase && sameRowOrder && AdoptRecordedQueueProgress(settings, *m_queueEditBase, onDisk.value))
        return PresetFileChange::Adopted;

    QMessageBox message(this);
    message.setIcon(QMessageBox::Question);
    message.setWindowTitle("Preset Changed");
    message.setText(
        "Another program changed this preset's file since it was loaded here, and the changes can't be combined with this queue."
    );
    message.setInformativeText("Load File shows the file's queue and drops the edits made here.\n\n"
                               "Keep This Queue replaces the file, including any progress a run recorded in it.");
    QPushButton* loadButton = message.addButton("Load File", QMessageBox::AcceptRole);
    QPushButton* keepButton = message.addButton("Keep This Queue", QMessageBox::DestructiveRole);
    message.addButton(QMessageBox::Cancel);
    message.setDefaultButton(loadButton);
    message.exec();

    if (message.clickedButton() == keepButton)
        return PresetFileChange::None;

    *error = "The preset's file was changed by another program.";

    if (message.clickedButton() == loadButton) {
        m_saveDebounceTimer->stop();
        LoadOrCreateForgeSettings();
        *error = "The queue was loaded again from the preset's file.";
    }

    return PresetFileChange::Refused;
}

bool MainWindow::SaveSettingsNow(QString* error) {
    // The Param Testing tab owns a param-test preset; the Training tab only displays it.
    if (m_autoSaveSuspended || m_trainingActive || m_loadedParamTest)
        return true;

    const ForgeSettings settings = BuildForgeSettingsFromUI();

    if (settings.agentName.empty())
        return true;

    QString saveError;

    if (WriteSettingsToPreset(settings, &saveError)) {
        statusBar()->showMessage("Settings saved.", StatusMessageMilliseconds);
        return true;
    }

    AppendLog("Settings were not saved: " + saveError, "#cc6666");
    if (error != nullptr)
        *error = saveError;

    return false;
}

bool MainWindow::FlushPendingSettingsSave(QString* error) {
    m_queueWidget->FlushPendingNotes();
    m_saveDebounceTimer->stop();

    return !m_queueEditsUnsaved || SaveSettingsNow(error);
}

bool MainWindow::ConfirmDroppingEdits(const QString& text, const QString& error) {
    QMessageBox message(this);
    message.setIcon(QMessageBox::Warning);
    message.setWindowTitle("Edits Not Saved");
    message.setText(text);
    message.setInformativeText(error);
    QPushButton* dropButton = message.addButton("Drop Edits", QMessageBox::DestructiveRole);
    message.setDefaultButton(message.addButton(QMessageBox::Cancel));
    message.exec();

    return message.clickedButton() == dropButton;
}

bool MainWindow::ConfirmLeavingEdits() {
    QString error;

    // A refused save has already dropped the edits when the user chose to load the file instead.
    if (FlushPendingSettingsSave(&error) || !m_queueEditsUnsaved)
        return true;

    if (!ConfirmDroppingEdits("The last edits to this queue could not be saved, so leaving it drops them.", error))
        return false;

    m_queueEditsUnsaved = false;
    return true;
}

bool MainWindow::FlushPresetEdits(QString* error) {
    const bool queueSaved = FlushPendingSettingsSave(error);

    QString paramTestError;
    if (!m_paramTestingWidget || m_paramTestingWidget->FlushPendingSave(&paramTestError))
        return queueSaved;

    AppendLog("The param test was not saved: " + paramTestError, "#cc6666");
    if (error != nullptr)
        *error = paramTestError;

    return false;
}

bool MainWindow::PrepareAgentSaves(const QString& agentName) {
    const bool shown = agentName == m_currentAgent;

    if (HasOldSaves(agentName.toStdString())) {
        m_saveConversionOffered.insert(agentName);

        if (m_remoteSyncActive) {
            QMessageBox::warning(
                this,
                "Convert Saves",
                agentName + "'s saves are from an older RocketForge. Wait for the sync to finish before you convert them."
            );
            return false;
        }
    }

    // The conversion holds every build's writer lock and the reload reads the preset from disk, so pending edits are saved first.
    const SaveConversionResult result = OfferSaveConversion(this, agentName.toStdString(), [&] {
        if (shown)
            FlushPresetEdits();
    });

    if (result == SaveConversionResult::Converted && shown)
        LoadOrCreateForgeSettings();

    return result != SaveConversionResult::Unusable;
}

void MainWindow::ScheduleSaveConversionOffer() {
    QTimer::singleShot(0, this, [this]() {
        // Asked first: it needs no look at the folder, which a running conversion may be rewriting.
        if (!m_saveConversionOffered.contains(m_currentAgent) && HasOldSaves(m_currentAgent.toStdString()))
            PrepareAgentSaves(m_currentAgent);
    });
}

// ---------------------------------------------------------------------------
// Agent and build selection
// ---------------------------------------------------------------------------

QString MainWindow::CurrentBuildName() const
{
    if (!ui || !ui->buildCombo)
        return {};

    return ui->buildCombo->CurrentBuildName();
}

void MainWindow::RefreshBuildCombo(const QString& preferredBuild)
{
    if (!ui || !ui->buildCombo)
        return;

    ui->buildCombo->SetAgent(m_currentAgent);
    ui->buildCombo->Refresh(preferredBuild);

    UpdateBuildPromptState();
}

void MainWindow::OnAgentChanged()
{
    if (!ConfirmLeavingEdits()) {
        ui->agentCombo->SetCurrentAgent(m_currentAgent);
        return;
    }

    LoadTrainingAgent(ui->agentCombo->currentText());

    m_modelBenchmarkWidget->FollowTrainingAgent(m_currentAgent);
    m_paramTestingWidget->FollowTrainingAgent(m_currentAgent);
    m_impactAnalysisWidget->FollowTrainingAgent(m_currentAgent);
    m_debugTab->FollowTrainingAgent(m_currentAgent);

    ScheduleSaveConversionOffer();
}

void MainWindow::LoadTrainingAgent(const QString& agentName)
{
    m_currentAgent = agentName;
    SaveLastSelectedAgent(m_currentAgent.toStdString(), m_appStatePath);
    LoadSelectedPresetForAgent();
}

bool MainWindow::ConfirmForgettingProgress(const QString& newBuild) {
    const QueueProgressDescription progress = DescribeQueueProgress(BuildForgeSettingsFromUI());
    if (progress.recordedCount == 0)
        return true;

    const QString message = QString("Switching to build %1 forgets this queue's recorded progress:\n\n%2"
                                    "Trained segments stay in build %3.")
                                .arg(newBuild, QString::fromStdString(progress.text), m_queueWidget->BuildName());

    return QMessageBox::question(this, "Switch Build", message, QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Cancel) ==
        QMessageBox::Yes;
}

void MainWindow::OnBuildChanged()
{
    // The picker already shows the new build, so a save while the question is open would pair it with the old build's segments.
    m_queueWidget->FlushPendingNotes();
    const bool savePending = m_saveDebounceTimer->isActive();
    m_saveDebounceTimer->stop();

    if (!ConfirmForgettingProgress(CurrentBuildName())) {
        ui->buildCombo->SetCurrentBuild(m_queueWidget->BuildName());

        if (savePending)
            m_saveDebounceTimer->start();

        return;
    }

    m_queueWidget->SetBuildName(CurrentBuildName());
    m_queueWidget->ClearCreatedIds();
    UpdateBuildPromptState();
    SyncFileManagementContext();
    OnQueueChanged();
}

void MainWindow::OnNewBuildClicked()
{
    if (!PrepareAgentSaves(m_currentAgent))
        return;

    const std::string agentName = m_currentAgent.toStdString();
    bool ok = false;
    const QString buildName = QInputDialog::getText(
        this,
        "New Build",
        "Build name:",
        QLineEdit::Normal,
        ProposedNextBuildName(agentName),
        &ok).trimmed();

    if (!ok || buildName.isEmpty())
        return;

    if (!ConfirmForgettingProgress(buildName))
        return;

    BuildStorage storage(ResolveAgentModelsFolder(agentName), buildName.toStdString());

    // An exception that left this slot would end the program, so a folder that can't be written is reported here.
    try {
        storage.EnsureBuildExists();
    } catch (const std::exception& error) {
        QMessageBox::warning(this, "Cannot create build", QString::fromUtf8(error.what()));
        return;
    }

    RefreshBuildCombo(buildName);
    m_queueWidget->SetBuildName(buildName);
    m_queueWidget->ClearCreatedIds();
    UpdateBuildPromptState();
    SyncFileManagementContext();
    OnQueueChanged();
}

void MainWindow::OnNewBotClicked()
{
    bool ok = false;
    const QString botName = QInputDialog::getText(
        this,
        "New Bot",
        "Bot name:",
        QLineEdit::Normal,
        QString(),
        &ok).trimmed();

    if (!ok || botName.isEmpty())
        return;

    const std::string name = botName.toStdString();
    const RocketForge::CreateBotResult result = RocketForge::CreateBotFromExample(
        name,
        RocketForge::DefaultExampleBotRoot(),
        RocketForge::DefaultBotsRoot(),
        AgentRegistry::GetAvailableAgents());

    if (!result.Ok()) {
        QMessageBox::warning(this, "Cannot create bot", QString::fromStdString(result.error));
        return;
    }

    QMessageBox createdBox(this);
    createdBox.setWindowTitle("Bot created");
    createdBox.setText(
        QString("Created %1.\n\nRocketForge has to be re-configured and rebuilt before %2 appears in the agent list.")
            .arg(QString::fromStdString(result.botFolder.string()),
                 QString::fromStdString(RocketForge::MakeBotNameForms(name).AgentName())));

    // The rebuild helper is a PowerShell script, so only Windows can offer to rebuild and restart.
    QPushButton* rebuildButton = nullptr;
#ifdef _WIN32
    rebuildButton = createdBox.addButton("Rebuild and restart", QMessageBox::AcceptRole);
    createdBox.addButton("Later", QMessageBox::RejectRole);
#else
    createdBox.addButton(QMessageBox::Ok);
#endif
    createdBox.exec();

    if (rebuildButton == nullptr || createdBox.clickedButton() != rebuildButton)
        return;

#ifdef _WIN32
    // closeEvent can refuse the close; the helper waits for this process to exit, so it must not start while the GUI stays open.
    if (!close()) {
        QMessageBox::information(this, "Rebuild not started", "Rebuild not started; rebuild after RocketForge has closed.");
        return;
    }

    const std::filesystem::path repoRoot = std::filesystem::path(TRAINING_ROOT).parent_path();
    const std::filesystem::path script = repoRoot / "tools" / "build" / "rebuild_and_relaunch.ps1";

    // The script only hands the rebuild off to a process outside this one's job and exits, so wait for it: the GUI must not
    // exit (and take the job down) before the hand-off is done.
    QProcess helper;
    helper.setProgram("powershell.exe");
    helper.setArguments({
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", QString::fromStdString(script.string()),
        "-WaitPid", QString::number(QCoreApplication::applicationPid()),
        "-Relaunch", QCoreApplication::applicationFilePath()});
    helper.setCreateProcessArgumentsModifier([](QProcess::CreateProcessArguments* arguments) {
        arguments->flags |= CREATE_NO_WINDOW;
    });
    helper.start();

    constexpr int HANDOFF_TIMEOUT_MS = 30000;
    if (!helper.waitForFinished(HANDOFF_TIMEOUT_MS) || helper.exitStatus() != QProcess::NormalExit || helper.exitCode() != 0) {
        const QString details = QString::fromLocal8Bit(helper.readAllStandardError()).trimmed();
        QMessageBox::warning(nullptr, "Rebuild not started",
            "Could not start the rebuild. Rebuild RocketForge manually.\n\n" + details);
    }
#endif
}

void MainWindow::OnRenameBuildClicked()
{
    const QString oldBuildName = CurrentBuildName();

    if (oldBuildName.isEmpty()) {
        UpdateBuildPromptState();
        return;
    }

    if (m_trainingActive || m_modelBenchmarkActive || m_debugRenderActive) {
        QMessageBox::warning(
            this,
            "Cannot rename build",
            "Stop training or model benchmarking before renaming a build.");
        UpdateBuildPromptState();
        return;
    }

    if (!PrepareAgentSaves(m_currentAgent))
        return;

    const std::string agentName = m_currentAgent.toStdString();
    bool ok = false;
    const QString newBuildName = QInputDialog::getText(
        this,
        "Rename Build",
        "Build name:",
        QLineEdit::Normal,
        oldBuildName,
        &ok).trimmed();

    if (!ok || newBuildName.isEmpty() || newBuildName == oldBuildName)
        return;

    // The rename edits the preset files and every tab then reads them again, so edits on screen are saved first.
    QString saveError;

    if (!FlushPresetEdits(&saveError)) {
        QMessageBox::warning(this, "Cannot rename build", "The edits to this preset could not be saved first.\n\n" + saveError);
        return;
    }

    if (m_debugTab)
        m_debugTab->FlushPendingSave();
    if (m_modelBenchmarkWidget)
        m_modelBenchmarkWidget->FlushPendingSetup();

    std::vector<std::string> problems;
    const RenamedBuild renamed = PlanBuildRename(agentName, oldBuildName.toStdString(), newBuildName.toStdString());

    try {
        problems = RenameAgentBuild(agentName, renamed.oldName, renamed.newName);
    } catch (const std::exception& error) {
        QMessageBox::warning(this, "Cannot rename build", QString::fromUtf8(error.what()));
        RefreshBuildCombo(oldBuildName);
        return;
    }

    LoadOrCreateForgeSettings();
    UpdateBuildPromptState();

    if (m_paramTestingWidget)
        m_paramTestingWidget->ReloadShownPreset();
    if (m_debugTab)
        m_debugTab->ReloadSettings();

    if (m_modelBenchmarkWidget) {
        for (const QString& problem : m_modelBenchmarkWidget->RenameBuildInPresets(renamed))
            problems.push_back(problem.toStdString());

        m_modelBenchmarkWidget->ReloadPersistedSetup();
    }

    if (!problems.empty()) {
        QString details;
        for (const std::string& problem : problems)
            details += "\n  " + QString::fromStdString(problem);

        QMessageBox::warning(this, "Build renamed", QString("These files still name build %1:\n").arg(oldBuildName) + details);
    }

    statusBar()->showMessage("Build renamed.", StatusMessageMilliseconds);
}

void MainWindow::SyncFileManagementContext()
{
    UpdateStaticOpponentsButtonText();

    if (!m_fileManagementWidget)
        return;

    QString initialStage;

    if (m_queueWidget) {
        const std::vector<StageSettings> stages = m_queueWidget->Stages();
        if (!stages.empty())
            initialStage = QString::fromStdString(stages.front().stageName);
    }

    m_fileManagementWidget->SetTrainingContext(m_trainingActive, m_currentAgent, m_activeBuildName, m_activeStageName, m_activeVersionId);
    m_fileManagementWidget->SetContext(m_currentAgent, CurrentBuildName(), initialStage);
}

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------

QString MainWindow::CurrentPresetName() const
{
    return m_currentPreset;
}

std::filesystem::path MainWindow::CurrentSettingsPath() const
{
    return GetPresetSettingsPath(m_currentAgent.toStdString(), m_currentPreset.toStdString());
}

void MainWindow::LoadSelectedPresetForAgent()
{
    const std::string agent = m_currentAgent.toStdString();

    if (agent.empty())
        return;

    m_currentPreset = QString::fromStdString(LoadSelectedPreset(agent, m_appStatePath));
    RefreshPresetCombo();
    LoadOrCreateForgeSettings();
}

void MainWindow::SelectPreset(const QString& presetName)
{
    if (!ConfirmLeavingEdits()) {
        RefreshPresetCombo();
        return;
    }

    ShowPreset(presetName);
}

void MainWindow::ShowPreset(const QString& presetName)
{
    m_currentPreset = presetName;
    SaveSelectedPreset(m_currentAgent.toStdString(), presetName.toStdString(), m_appStatePath);

    RefreshPresetCombo();
    LoadOrCreateForgeSettings();
}

void MainWindow::RefreshPresetCombo()
{
    if (!ui || !ui->presetCombo)
        return;

    QSignalBlocker blocker(ui->presetCombo);
    ui->presetCombo->clear();

    const std::string agent = m_currentAgent.toStdString();

    if (agent.empty())
        return;

    for (const std::string& name : ListPresetNames(agent)) {
        const QString presetName = QString::fromStdString(name);
        const ForgeSettingsLoadResult loaded = LoadForgeSettings(GetPresetSettingsPath(agent, name));
        const bool isParamTest = loaded.ok && loaded.value.paramTest.has_value();

        ui->presetCombo->addItem(isParamTest ? presetName + " (param test)" : presetName, presetName);
    }

    ui->presetCombo->setCurrentIndex(ui->presetCombo->findData(m_currentPreset));
}

void MainWindow::UpdatePresetControls()
{
    if (!ui || !m_renamePresetAction)
        return;

    const bool runLocked = m_trainingActive || m_remoteSyncActive;
    const bool isParamTest = m_loadedParamTest.has_value();
    const bool isMain = m_currentPreset.toStdString() == MAIN_PRESET_NAME;
    const bool unreadable = !m_settingsLoadError.isEmpty();
    const bool editable = !isParamTest && !unreadable;

    ui->presetCombo->setEnabled(!runLocked);
    ui->presetActionsBtn->setEnabled(!runLocked);
    m_renamePresetAction->setEnabled(!isMain);
    m_deletePresetAction->setEnabled(!isMain);

    // A param test's build and globals are edited with it in the Param Testing tab.
    // The Training tab never saves it, so a build change here would leave the preset naming a build that is not shown or no longer exists.
    ui->paramTestNoticeLabel->setVisible(isParamTest);
    ui->settingsErrorLabel->setVisible(unreadable);
    ui->settingsErrorLabel->setToolTip(m_settingsLoadError);
    ui->buildSelectorGroup->setEnabled(editable);
    ui->newBuildBtn->setEnabled(!runLocked && editable);
    if (!editable)
        ui->renameBuildBtn->setEnabled(false);
    ui->optionsGroup->setEnabled(editable);

    if (m_queueWidget)
        m_queueWidget->SetReadOnly(runLocked || !editable);
}

void MainWindow::OnPresetChanged()
{
    const QString presetName = ui->presetCombo->currentData().toString();

    if (presetName.isEmpty() || presetName == m_currentPreset)
        return;

    SelectPreset(presetName);
}

bool MainWindow::AskPresetName(const QString& title, const QString& initialName, QString* presetName)
{
    bool ok = false;
    *presetName = QInputDialog::getText(this, title, "Preset name:", QLineEdit::Normal, initialName, &ok).trimmed();

    return ok && !presetName->isEmpty();
}

void MainWindow::OnNewPresetClicked()
{
    QString presetName;

    if (!AskPresetName("New Preset", QString(), &presetName))
        return;

    FlushPresetEdits();

    ForgeSettings content = BuildForgeSettingsFromUI();
    ClearPresetProgress(content);

    std::string error;

    if (!CreatePreset(m_currentAgent.toStdString(), presetName.toStdString(), content, &error)) {
        QMessageBox::warning(this, "Cannot create preset", QString::fromStdString(error));
        return;
    }

    m_paramTestingWidget->RefreshPresets(m_currentAgent);
    ShowPreset(presetName);
}

void MainWindow::OnDuplicatePresetClicked()
{
    QString presetName;

    if (!AskPresetName("Duplicate Preset", m_currentPreset + " copy", &presetName))
        return;

    // The copy is made from the file, so it must hold the edits on screen.
    QString saveError;

    if (!FlushPresetEdits(&saveError)) {
        QMessageBox::warning(this, "Cannot duplicate preset", "The preset's last edits could not be saved.\n\n" + saveError);
        return;
    }

    std::string error;

    if (!DuplicatePreset(m_currentAgent.toStdString(), m_currentPreset.toStdString(), presetName.toStdString(), &error)) {
        QMessageBox::warning(this, "Cannot duplicate preset", QString::fromStdString(error));
        return;
    }

    m_paramTestingWidget->RefreshPresets(m_currentAgent);
    ShowPreset(presetName);
}

void MainWindow::OnRenamePresetClicked()
{
    QString presetName;

    if (!AskPresetName("Rename Preset", m_currentPreset, &presetName) || presetName == m_currentPreset)
        return;

    QString error;
    if (!RenameCurrentPresetNow(presetName, &error))
        QMessageBox::warning(this, "Cannot rename preset", error);
}

bool MainWindow::RenameCurrentPresetNow(const QString& newName, QString* error)
{
    if (!FlushPresetEdits(error))
        return false;

    const QString oldName = m_currentPreset;
    std::string renameError;

    if (!RenamePreset(m_currentAgent.toStdString(), oldName.toStdString(), newName.toStdString(), &renameError)) {
        *error = QString::fromStdString(renameError);
        return false;
    }

    m_paramTestingWidget->PresetRenamed(m_currentAgent, oldName, newName);
    ShowPreset(newName);
    return true;
}

void MainWindow::OnDeletePresetClicked()
{
    const QMessageBox::StandardButton answer = QMessageBox::question(this, "Delete Preset",
        QString("Delete the preset \"%1\"? Its settings file is removed; its training segments stay in the build.").arg(m_currentPreset),
        QMessageBox::Yes | QMessageBox::No, QMessageBox::No);

    QString error;
    if (answer == QMessageBox::Yes && !DeleteCurrentPresetNow(&error))
        QMessageBox::warning(this, "Cannot delete preset", error);
}

bool MainWindow::DeleteCurrentPresetNow(QString* error)
{
    // A pending save would write the deleted preset's file back.
    m_saveDebounceTimer->stop();

    std::string deleteError;

    if (!DeletePreset(m_currentAgent.toStdString(), m_currentPreset.toStdString(), &deleteError)) {
        *error = QString::fromStdString(deleteError);
        return false;
    }

    m_paramTestingWidget->RefreshPresets(m_currentAgent);
    ShowPreset(QString::fromStdString(MAIN_PRESET_NAME));

    return true;
}

// ---------------------------------------------------------------------------
// Queue tools
// ---------------------------------------------------------------------------

void MainWindow::UpdateStaticOpponentsButtonText()
{
    if (!ui || !ui->staticOpponentsBtn)
        return;

    int selectedCount = 0;
    int referenceCount = 0;
    const QString agentName = ui->agentCombo ? ui->agentCombo->currentText().trimmed() : QString();
    const QString buildName = CurrentBuildName();

    if (!agentName.isEmpty() && !buildName.isEmpty()) {
        try {
            selectedCount = static_cast<int>(LoadStaticOpponentSelection(agentName.toStdString(), buildName.toStdString()).size());
        } catch (...) {
            selectedCount = 0;
        }

        try {
            referenceCount = static_cast<int>(LoadSkillReferenceSelection(agentName.toStdString(), buildName.toStdString()).size());
        } catch (...) {
            referenceCount = 0;
        }
    }

    ui->staticOpponentsBtn->setText(selectedCount > 0
        ? QString("Static Opponents (%1)...").arg(selectedCount)
        : QString("Static Opponents..."));

    ui->skillReferencesBtn->setText(referenceCount > 0
        ? QString("Skill References (%1)...").arg(referenceCount)
        : QString("Skill References..."));
}

void MainWindow::OnStaticOpponentsClicked()
{
    if (!PrepareAgentSaves(m_currentAgent))
        return;

    StaticOpponentSelectionDialog dialog(ui->agentCombo->currentText(), CurrentBuildName(), m_trainingActive, this);
    dialog.exec();
    UpdateStaticOpponentsButtonText();
}

void MainWindow::OnSkillReferencesClicked()
{
    if (!PrepareAgentSaves(m_currentAgent))
        return;

    StaticOpponentSelectionDialog dialog(
        ui->agentCombo->currentText(), CurrentBuildName(), m_trainingActive, this, SelectionPurpose::SkillReferences);
    dialog.exec();
    UpdateStaticOpponentsButtonText();
}

void MainWindow::OnMachineSettingsClicked() {
    QStringList stageNames;
    for (const StageSettings& stage : m_queueWidget->Stages())
        stageNames << QString::fromStdString(stage.stageName);

    MachineSettingsDialog dialog(ui->agentCombo->currentText(), stageNames, m_machineSettingsPath, this);

    if (!dialog.LoadErrors().isEmpty()) {
        QMessageBox::warning(
            this,
            "Machine settings not loaded",
            "The machine settings file can't be used, so the dialog starts empty; OK replaces the file.\n\n" + dialog.LoadErrors()
        );
    }

    dialog.exec();
}

void MainWindow::OnRewardTableClicked()
{
    const std::string agentName = ui->agentCombo->currentText().toStdString();
    std::string stageName;
    const std::vector<StageSettings> stages = m_queueWidget->Stages();
    const std::vector<std::string> availableStages = RocketForge::StageRegistry::GetAvailableStages();

    if (!stages.empty())
        stageName = stages.front().stageName;
    else if (!availableStages.empty())
        stageName = availableStages.front();

    // A row keeps a saved stage name that isn't registered any more, and creating that stage would throw.
    if (!stageName.empty() && std::find(availableStages.begin(), availableStages.end(), stageName) == availableStages.end()) {
        AppendLog(
            QString("Error: Unknown training stage '%1' - cannot open reward table.").arg(QString::fromStdString(stageName)),
            "#ff4444"
        );
        return;
    }

    if (stageName.empty()) {
        AppendLog("Error: No training stages are registered - cannot open reward table.", "#ff4444");
        return;
    }

    auto stage = CreateTrainingStage(agentName, stageName, {}, {});

    if (!stage) {
        AppendLog("Error: Failed to create training stage for reward table.", "#ff4444");
        return;
    }

    const RocketForge::TrainingSetupSnapshot snapshot = CaptureTrainingSetupSnapshot(stage.get());
    const std::filesystem::path checkpointPath = stage->GetMostRecentCheckpoint();
    const QString checkpointPathText = QString::fromStdString(checkpointPath.string());
    const QString versionPathText = QString::fromStdString(checkpointPath.parent_path().string());
    const QString versionId;

    delete m_trainingSetupWindow;
    m_trainingSetupWindow = new TrainingSetupWindow(snapshot, versionId, checkpointPathText, versionPathText, CurrentBuildName());
    m_trainingSetupWindow->setWindowTitle(QString("Training Setup - %1 / %2").arg(ui->agentCombo->currentText(), CurrentBuildName()));
    m_trainingSetupWindow->show();
    m_trainingSetupWindow->raise();
}
