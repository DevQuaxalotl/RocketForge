#pragma once

#include <QElapsedTimer>
#include <QMainWindow>
#include <QMap>
#include <QSet>
#include <QString>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "RemoteSync/RemoteSyncCommand.h"
#include "RewardVisualizer/TrainingLogParser.h"
#include "Settings/ForgePresets.h"
#include "Settings/ForgeSettings.h"
#include "Settings/ForgeDebugSettings.h"
#include "Settings/MachineSettings.h"
#include "StageQueue/QueueFileChanges.h"

QT_BEGIN_NAMESPACE
namespace Ui { class MainWindow; }
QT_END_NAMESPACE

namespace ForgeGUI { class RemoteSyncPanel; }
namespace RocketForge { class RunLog; }

class ConsoleCapture;
class TrainingQueueWidget;
class TrainingWorker;
class DebugRenderWorker;
class DebugBridge;
class DebugTabWidget;
class RewardVisualizerWindow;
class TrainingSetupWindow;
class ModelBenchmarkWidget;
class ParamTestingWidget;
class ImpactAnalysisWidget;
class VersionManagementDialog;
class TrainingMonitorWindow;
class SkillRatingsPanel;
class TransferDashboardCards;
struct TrainingMonitorSnapshot;
class QAction;
class QCheckBox;
class QCloseEvent;
class QEvent;
class QGroupBox;
class QLabel;
class QPushButton;
class QTabBar;
class QStackedWidget;
class QThread;
class QTimer;

/**
 * MainWindow
 *
 * The application's primary window. It provides a GUI for the ForgeSettings-based
 * stage-queue training workflow. The left pane contains the agent selector, global
 * settings, and the TrainingQueueWidget. The right pane shows live training stats
 * and the console log.
 *
 * Architecture overview:
 *   - Training runs on a background QThread via TrainingWorker so the UI stays
 *     responsive throughout a run.
 *   - Stage configuration is owned by TrainingQueueWidget / TrainingStageRowWidget.
 *   - Global settings (metrics, prune) live in the main window; debug/render options live in the Debug tab (DebugTabWidget).
 *   - std::cout is redirected through ConsoleCapture, which emits each line as
 *     a Qt signal. TrainingLogParser classifies the lines into typed events
 *     (TrainingStat, RunInfo, SkillRating, Error, Raw) that are routed to the
 *     appropriate panel by OnLogEvent().
 *   - The Skill card (SkillRatingsPanel) displays the latest parsed skill-rating result for each mode.
 *   - Settings are auto-saved (debounced 500 ms) whenever the user changes anything
 *     in the queue or global settings.
 *
 * The member functions are defined across several files, one per section below:
 *   mainwindow.cpp                    window construction, theme, window events, training monitor, log panel
 *   MainWindowSettings.cpp            agent/build/preset selection and settings persistence
 *   MainWindowRunControl.cpp          queue and param-test runs, debug render runs, and locking other tabs while one is active
 *   MainWindowDashboard.cpp           the live stats cards, log event routing, and ETA tracking
 */
class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget* parent = nullptr);
    ~MainWindow();

    /** The Training tab's preset for the current agent: "main" or a file in its presets folder. */
    QString CurrentPresetName() const;

    /** The settings file of the current agent's selected preset; every queue load, save and run uses it. */
    std::filesystem::path CurrentSettingsPath() const;

protected:
    void closeEvent(QCloseEvent* event) override;
    void changeEvent(QEvent* event) override;

private slots:
    /**************** Settings (MainWindowSettings.cpp) ****************/
    void OnAgentChanged();
    void OnBuildChanged();
    void OnNewBuildClicked();
    void OnNewBotClicked();
    void OnRenameBuildClicked();
    void OnPresetChanged();
    void OnNewPresetClicked();
    void OnDuplicatePresetClicked();
    void OnRenamePresetClicked();
    void OnDeletePresetClicked();
    void OnQueueChanged();
    void OnResetProgressRequested();
    void OnStaticOpponentsClicked();
    void OnSkillReferencesClicked();
    void OnRewardTableClicked();
    void OnMachineSettingsClicked();

    /**************** Run control (MainWindowRunControl.cpp) ****************/
    void OnStartTrainingClicked();
    void OnSaveAndStopClicked();
    void OnSaveAndSkipClicked();
    void OnTrainingFinished();
    void OnTrainingError(const QString& message, bool simulatorUnavailable);
    void OnStageStarted(int index, QString stageName, QString versionId);
    void OnStageCompleted(int index);
    void OnStageSkipped(int index, QString reason);
    void OnStartDebugRequested(RocketForgeTraining::ForgeDebugSettings settings, QString agentName,
                               QString stageName, QString checkpointFolder, bool isImported);
    void OnDebugRenderFinished();
    void OnDebugRenderFailed(const QString& error, bool simulatorUnavailable);
    void OnModelBenchmarkRunningChanged(bool running);
    void OnModelBenchmarkEnded(bool gamesUnsaved);
    void OnRemoteSyncRunningChanged(bool running, ForgeGUI::RemoteSyncKind kind);
    void OnRemoteSyncFinished(ForgeGUI::RemoteSyncKind kind, ForgeGUI::RemoteSyncOutcome outcome, int exitCode);
    void UpdateRemoteSyncPanelState();

    /** Shows the agent's preset on the Training tab, reloaded from its file, and starts it as the Start button does. */
    void OnParamTestRunRequested(const QString& agentName, const QString& presetName);

    void OnRunCompleted(bool benchmarkSetupWritten, const QString& benchmarkSetupError);
    void OnParamTestingBenchmarkRunRequested();

    /**************** Dashboard (MainWindowDashboard.cpp) ****************/
    void OnLogEvent(TrainingLogEvent event);

private:
    friend class TrainingDashboardTests;

    MainWindow(QWidget* parent, bool loadSettings);

    /**************** Window (mainwindow.cpp) ****************/
    void SetupModeTabs();
    void SetupTrainingPane();
    void SetupLogCapture();
    void SetupWorkerThreads();
    void SetupDebugTab();
    void ConnectTrainingControls();
    void ConfigurePaneSizing();
    void ApplyTheme();
    void SetColorsEnabled(bool enabled, bool savePreference);
    void RestoreWindowState();
    void SaveWindowState() const;
    void SetupTrainingMonitor();
    void SetTrainingMonitorVisible(bool visible);
    void AppendLog(const QString& text, const QString& colorHex = {});

    /**************** Settings (MainWindowSettings.cpp) ****************/
    void LoadOrCreateForgeSettings();
    RocketForgeTraining::ForgeSettings BuildForgeSettingsFromUI() const;

    /** Shows agentName with its selected preset and records it as the selected agent, without saving the preset shown before. */
    void LoadTrainingAgent(const QString& agentName);

    /** Reads the current agent's selected preset from the app state and loads it. */
    void LoadSelectedPresetForAgent();

    /** Saves the edits to the current preset, then shows presetName. Stays when they can't be saved and the user keeps them. */
    void SelectPreset(const QString& presetName);

    /** Records presetName as the agent's selected preset and loads it, without saving the preset shown before. */
    void ShowPreset(const QString& presetName);

    void RefreshPresetCombo();

    /** Saves the shown queue to its preset. False, with the reason logged and put in error, when the save was refused. */
    bool SaveSettingsNow(QString* error = nullptr);

    /** Saves the queue's edits that haven't reached its preset yet. True when there were none. */
    bool FlushPendingSettingsSave(QString* error = nullptr);

    /** Shows why edits could not be saved and asks whether to drop them. False to stay. */
    bool ConfirmDroppingEdits(const QString& text, const QString& error);

    /** Saves the queue's edits before another one is shown, and asks whether to drop them when that fails. False to stay. */
    bool ConfirmLeavingEdits();

    /** Saves the edits of the Training and Param Testing tabs, so the preset files hold what both tabs show. */
    bool FlushPresetEdits(QString* error = nullptr);

    /**
     * Offers to convert the agent's saves when an older RocketForge wrote them, and reloads the tab if it shows that agent.
     * Returns false when they can't be used, so what the user started must stop.
     */
    bool PrepareAgentSaves(const QString& agentName);

    /** Offers the conversion for the agent just shown, once in a session, after the window has finished updating. */
    void ScheduleSaveConversionOffer();

    /** Enables the preset picker and queue editing for the active run state and the preset's kind. */
    void UpdatePresetControls();

    /**
     * Puts the shown queue back to "never run" and saves it to the current preset. OnResetProgressRequested confirms first.
     * False with error set, and the queue untouched, when the preset could not be written.
     */
    bool ResetQueueProgressNow(QString* error);

    /** Deletes the current preset's file and shows main. OnDeletePresetClicked confirms first. False with error set on failure. */
    bool DeleteCurrentPresetNow(QString* error);

    /** Renames the current preset's file to newName and shows it. OnRenamePresetClicked asks for the name. False with error set on failure. */
    bool RenameCurrentPresetNow(const QString& newName, QString* error);

    /**
     * Writes settings to the current preset, holding the build and the preset's file.
     * Progress another program recorded in the file since it was loaded is taken over and shown; other changes are asked about.
     * False with error set when nothing was written, such as while the file can't be read.
     */
    bool WriteSettingsToPreset(RocketForgeTraining::ForgeSettings settings, QString* error);

    enum class PresetFileChange { None, Adopted, Refused };

    /**
     * Settles what another program changed in the current preset's file before settings replace it.
     * Adopted when its recorded progress was merged into settings; Refused, with error set, when settings must not be written.
     */
    PresetFileChange ResolvePresetFileChange(RocketForgeTraining::ForgeSettings& settings, QString* error);

    /** Records the preset's file and the queue shown for it, so a later save can tell the user's edits from another program's. */
    void RememberPresetFile();

    /** Asks before a switch to newBuild forgets the queue's recorded progress. True without asking when there is none. */
    bool ConfirmForgettingProgress(const QString& newBuild);

    /** Asks for a preset name; false when the user cancels or leaves it empty. */
    bool AskPresetName(const QString& title, const QString& initialName, QString* presetName);

    QString CurrentBuildName() const;
    void RefreshBuildCombo(const QString& preferredBuild = {});

    /** The build to show for a preset: the one it names, or the agent's first build when the preset never chose one. */
    static QString BuildToShow(const RocketForgeTraining::ForgeSettings& settings);
    void UpdateStaticOpponentsButtonText();
    void SyncFileManagementContext();

    /**************** Run control (MainWindowRunControl.cpp) ****************/
    void SetTrainingActive(bool active);

    /** Ends the run on the Training and Param Testing tabs once the worker reports it finished or failed. */
    void EndTrainingRun();

    /** The arm of the running param test's entry at index when that arm has been abandoned, read from the preset's file. */
    std::optional<size_t> AbandonedParamTestArm(int index) const;

    /** Tells the File Management tab which segment is training, so it can mark that row, then refreshes the tab. */
    void RefreshFileManagementRunContext(bool runActive, const QString& agentName);

    void UpdateBuildPromptState();
    void UpdateStatusBarState();

    /**************** Dashboard (MainWindowDashboard.cpp) ****************/
    void ConfigureDashboardBlocks();
    void UpdateProgressBlock(const QString& etaText = {});

    /** "Arm <name> — stage <n> of <chain>" for an entry of the running param test, or empty for a queue run. */
    QString ParamTestStageText(int index) const;
    void LoadActiveTrainingDurationBaselines(const QString& segmentId);

    /** Resets the cards and clocks for a run that is about to start. */
    void StartTrainingSessionClock();

    /** Stops the clocks and clears the active stage once a run ends. */
    void StopTrainingSessionClock();

    /** Points the cards and ETA tracking at a stage that just started. */
    void BeginActiveStage(int index, const QString& buildName, const QString& stageName, const QString& versionId);

    /** Clears the active stage once it completes or is skipped. */
    void EndActiveStage();

    /** Swaps the PPO cards for the transfer cards, or back, and relabels the shared cards' rows to match. */
    void ShowTransferLayout(bool transferRun);

    /** Shows the active stage's teacher in Run Info, or hides the row when the stage isn't a transfer. */
    void UpdateTeacherRunInfo();

    double CurrentRunTrainingSeconds() const;
    double CurrentSessionTrainingSeconds() const;
    void UpdateTrainingDurationDisplays();
    void ResetIterationMetrics(const QSet<QLabel*>& keep = {});
    void ResetSkillRatings();
    void SeedSkillRatingsFromActiveSegment();
    void UpdateSkillTestTimingRows();
    void UpdateSkillTestEtaStateFromRawLine(const QString& line);
    double EstimateRemainingSkillTestSeconds(quint64 target, quint64 current) const;
    void UpdateActiveStageEta();
    TrainingMonitorSnapshot BuildTrainingMonitorSnapshot() const;

    Ui::MainWindow*    ui        = nullptr;
    ConsoleCapture*    m_capture = nullptr;
    std::unique_ptr<RocketForge::RunLog> m_runLog;
    TrainingLogParser* m_parser  = nullptr;
    TrainingWorker*    m_worker  = nullptr;
    QThread*           m_thread  = nullptr;

    DebugRenderWorker* m_debugWorker = nullptr;
    QThread*           m_debugThread = nullptr;

    DebugBridge*            m_bridge              = nullptr;
    DebugTabWidget*         m_debugTab            = nullptr;
    RewardVisualizerWindow* m_vizWindow           = nullptr;
    TrainingSetupWindow*    m_trainingSetupWindow = nullptr;
    TrainingQueueWidget*    m_queueWidget         = nullptr;
    ModelBenchmarkWidget*   m_modelBenchmarkWidget = nullptr;
    ParamTestingWidget*     m_paramTestingWidget  = nullptr;
    ImpactAnalysisWidget*   m_impactAnalysisWidget = nullptr;
    VersionManagementDialog* m_fileManagementWidget = nullptr;
    QTabBar*                m_modeSelector        = nullptr;
    QPushButton*            m_colorToggleButton   = nullptr;
    QStackedWidget*         m_modeStack           = nullptr;
    QLabel*                 m_statusStateLabel    = nullptr;
    QGroupBox*              m_progressMetricsGroup = nullptr;

    /**************** Run state ****************/
    enum class ActiveRunMode { None, Queue, Debug };
    ActiveRunMode m_activeRunMode = ActiveRunMode::None;

    bool    m_trainingActive = false;
    bool    m_modelBenchmarkActive = false;
    bool    m_remoteSyncActive = false;
    ForgeGUI::RemoteSyncPanel* m_remoteSyncPanel = nullptr;
    bool    m_colorsEnabled = true;

    // NOTE: Always equals (m_activeRunMode == ActiveRunMode::Debug); the bool is a convenience for guard expressions.
    bool    m_debugRenderActive = false;

    /** Agent that owns the in-flight debug render, which the Debug tab selects independently of the Training tab. */
    QString m_debugRenderAgent;

    /** Set while a param test runs: the expanded settings it was dispatched with, whose entries name their arm. */
    std::optional<RocketForgeTraining::ForgeSettings> m_runningParamTest;

    /** Hands a prepared run and its settings path to the training worker; false when it could not be dispatched. */
    std::function<bool(const RocketForgeTraining::ForgeSettings&, const QString&)> m_dispatchRun;

    QString m_currentAgent;
    QString m_currentPreset = QString::fromStdString(RocketForgeTraining::MAIN_PRESET_NAME);

    /** Set when the current preset is a param test: the Training tab shows its expanded stages and never saves it. */
    std::optional<RocketForgeTraining::ParamTestSettings> m_loadedParamTest;

    /** The loaded file's global settings, which hold more than the Training tab has controls for. */
    RocketForgeTraining::GlobalSettings m_loadedGlobals;

    /** Why the main preset's file can't be read, or empty. The queue is locked and never saved while it is set. */
    QString m_settingsLoadError;

    /** Unset while the current preset has no readable file. */
    std::optional<RocketForgeTraining::QueueEditBase> m_queueEditBase;

    /** Set from an edit until the preset is saved or loaded, so an edit whose save was refused isn't forgotten. */
    bool m_queueEditsUnsaved = false;

    /** forge_app_state.json, which holds the selected agent and each agent's selected preset. */
    std::filesystem::path m_appStatePath = RocketForgeTraining::GetAppStatePath();

    /** forge_machine_settings.json, this machine's execution settings for every run. */
    std::filesystem::path m_machineSettingsPath = RocketForgeTraining::GetMachineSettingsPath();

    QAction* m_renamePresetAction = nullptr;
    QAction* m_deletePresetAction = nullptr;

    /** Agents whose save conversion was offered this session; only an action that needs the saves asks again. */
    QSet<QString> m_saveConversionOffered;

    bool    m_stopRequested = false;

    /** Set by the worker's Completed signal for the run that is ending, with its benchmark setup outcome. */
    bool    m_runCompleted = false;
    bool    m_runBenchmarkSetupWritten = false;
    QString m_runBenchmarkSetupError;

    bool    m_closeAfterTraining = false;
    bool m_closeAfterBenchmark = false;
    QString m_runOutcome = "Idle";
    QString m_lastTrainingError;

    /**************** Dashboard cards ****************/
    std::unique_ptr<SkillRatingsPanel> m_skillRatings;
    std::unique_ptr<TransferDashboardCards> m_transferCards;

    /** Report key -> the iteration metric label it updates. */
    QMap<QString, QLabel*>     m_iterationMetricLabels;

    /** Labels the report being received has updated so far; the rest are cleared when it finishes. */
    QSet<QLabel*>              m_reportedMetricLabels;

    QLabel*                    m_progressTargetValueLabel = nullptr;
    QLabel*                    m_progressSegmentStepsValueLabel = nullptr;
    QLabel*                    m_progressRemainingValueLabel = nullptr;
    QLabel*                    m_progressEtaValueLabel = nullptr;
    QLabel*                    m_progressSegmentTimeValueLabel = nullptr;
    QLabel*                    m_totalTimeValueLabel = nullptr;
    QLabel*                    m_sessionTimeValueLabel = nullptr;
    QLabel* m_runInfoTeacherNameLabel = nullptr;
    QLabel* m_runInfoTeacherValueLabel = nullptr;

    /**************** Training monitor ****************/
    TrainingMonitorWindow* m_monitorWindow         = nullptr;
    QPushButton*           m_monitorToggleButton   = nullptr;
    QCheckBox*             m_monitorAutoShowCheck  = nullptr;

    /** True while the monitor is showing only because the main window was minimized; restoring hides it again. */
    bool m_monitorAutoShown = false;

    /** Set when the user closes the monitor while minimized, so it stays hidden until the next minimize. */
    bool m_monitorDismissedWhileMinimized = false;

    /**************** Settings auto-save ****************/
    QTimer* m_saveDebounceTimer  = nullptr;
    bool    m_autoSaveSuspended  = false;

    /**************** Live progress and ETA ****************/
    QTimer* m_trainingDurationRefreshTimer = nullptr;
    int     m_activeStageIndex   = -1;
    QString m_activeBuildName;
    QString m_activeStageName;
    QString m_activeVersionId;
    double  m_rollingStepsPerSec = 0.0;
    double  m_smoothedEtaSecs    = 0.0;
    double  m_avgSkillTestSecs   = 0.0;
    double  m_lastSkillTestSecs  = 0.0;
    double  m_activeSegmentTrainingSecondsBase = 0.0;
    double  m_activeLineageTrainingSecondsBase = 0.0;
    QElapsedTimer m_trainingDurationTimer;
    QElapsedTimer m_trainingSessionTimer;
    bool    m_trainingDurationTimerActive = false;
    bool    m_trainingSessionTimerActive = false;
    quint64 m_lastTotalTimesteps = 0;
    quint64 m_activeSegmentStartTimesteps = 0;
    quint64 m_nextSkillTestTimestep      = 0;
    quint64 m_skillTestIntervalTimesteps = 0;
    bool    m_hasNextSkillTest           = false;
    bool    m_hasLastSkillTest           = false;
    bool    m_skillTestInProgress        = false;
};
