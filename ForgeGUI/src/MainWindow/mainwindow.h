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

QT_BEGIN_NAMESPACE
namespace Ui { class MainWindow; }
QT_END_NAMESPACE

namespace ForgeGUI { class RemoteSyncPanel; }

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
    void OnPruneToggleClicked(bool checked);
    void OnStaticOpponentsClicked();
    void OnSkillReferencesClicked();
    void OnRewardTableClicked();
    void SaveSettingsNow();
    void FlushPendingSettingsSave();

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

    /** Saves any pending edit, then shows agentName with its selected preset and records it as the selected agent. */
    void LoadTrainingAgent(const QString& agentName);

    /** Reads the current agent's selected preset from the app state and loads it. */
    void LoadSelectedPresetForAgent();

    /** Saves any pending edit to the current preset, then shows presetName. */
    void SelectPreset(const QString& presetName);

    /** Records presetName as the agent's selected preset and loads it, without saving the preset shown before. */
    void ShowPreset(const QString& presetName);

    void RefreshPresetCombo();

    /** Saves the pending edits of the Training and Param Testing tabs, so the preset files hold what both tabs show. */
    void FlushPresetEdits();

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

    /** Writes settings to the current preset under the build's writer lock. False with error set when it could not. */
    bool WriteSettingsToPreset(const RocketForgeTraining::ForgeSettings& settings, QString* error);

    /** Asks for a preset name; false when the user cancels or leaves it empty. */
    bool AskPresetName(const QString& title, const QString& initialName, QString* presetName);

    QString CurrentBuildName() const;
    void RefreshBuildCombo(const QString& preferredBuild = {});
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

    /** forge_app_state.json, which holds the selected agent and each agent's selected preset. */
    std::filesystem::path m_appStatePath = RocketForgeTraining::GetAppStatePath();

    QAction* m_renamePresetAction = nullptr;
    QAction* m_deletePresetAction = nullptr;

    bool    m_stopRequested = false;

    /** Set by the worker's Completed signal for the run that is ending, with its benchmark setup outcome. */
    bool    m_runCompleted = false;
    bool    m_runBenchmarkSetupWritten = false;
    QString m_runBenchmarkSetupError;

    bool    m_closeAfterTraining = false;
    QString m_runOutcome = "Idle";
    QString m_lastTrainingError;

    /**************** Dashboard cards ****************/
    std::unique_ptr<SkillRatingsPanel> m_skillRatings;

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
