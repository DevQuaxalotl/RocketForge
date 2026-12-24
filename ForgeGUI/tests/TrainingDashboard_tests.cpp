// LibTorch's headers must come before Qt's, whose slots macro breaks them.
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>
#include <RocketForgeLearner/Optimizers/CustomOptimizer.h>

#include "test_runner.h"
#include "GuiTestSupport.h"
#include "ImportModelDialog.h"
#include "MainWindow/mainwindow.h"
#include "MainWindow/MachineSettingsDialog.h"
#include "MainWindow/SkillRatingsPanel.h"
#include "MainWindow/TransferDashboardCards.h"
#include "Debug/DebugTabWidget.h"
#include "ConsoleCapture.h"
#include "Debug/DebugRenderWorker.h"
#include "DebugBridge.h"
#include "ModelBenchmark/ModelBenchmarkWidget.h"
#include "RLBotModeRoutingWidget.h"
#include "VersionManagementDialog.h"
#include "ParamTesting/ParamTestingWidget.h"
#include "ParamTesting/ParamTestOverrideEditor.h"
#include "RemoteSync/RemoteSyncPanel.h"
#include "RewardVisualizer/AnalysisWorker.h"
#include "RewardVisualizer/ImpactAnalysisWidget.h"
#include "RewardVisualizer/RewardComparisonWidget.h"
#include "RewardVisualizer/RewardImpactWidget.h"
#include "RewardVisualizer/RewardVisualizerWindow.h"
#include "SaveConversionPrompt.h"
#include "StaticOpponentSelectionDialog.h"
#include "FormatUtils.h"
#include "TimestepSpinBox.h"
#include "TrainingSetup/TrainingQueueWidget.h"
#include "TrainingSetup/TrainingSetupWindow.h"
#include "TrainingSetup/TrainOnGroup.h"
#include "TrainingSetup/TrainingStageRowWidget.h"
#include "TrainingSetup/TransferTargetHint.h"
#include "Widgets/AgentComboBox.h"
#include "Widgets/BuildComboBox.h"
#include "Widgets/ElidedLabel.h"
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Core/SaveFormat.h>
#include <RocketForgeLearner/Ratings/MmrScale.h>
#include <nlohmann/json.hpp>
#include <QComboBox>
#include <QDialog>
#include <QElapsedTimer>
#include <QTableWidget>
#include <QThread>
#include "ui_mainwindow.h"
#include "Widgets/TrainingMonitorWindow.h"
#include <Settings/ForgeDebugSettings.h>
#include <Settings/ForgePresets.h>
#include <Settings/MachineSettings.h>
#include <StageQueue/StageQueueRunner.h>
#include <StageRegistry.h>
#include <TrainingStage.h>
#include <TrainingSetup/HyperparameterOverrides.h>
#include <TrainingSetup/TrainingSetupSnapshot.h>
#include <Storage/BuildStorage.h>
#include <Storage/ImportedModelStorage.h>
#include <Storage/SettingsFileLock.h>
#include <Storage/TrainingBuildLock.h>
#include <TrainingSetup/SegmentVersioning.h>
#include "MainWindow/TrainingStartPreflight.h"
#include <RocketForgeLearner/Metrics/DisplayedMetrics.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <QApplication>
#include <QCheckBox>
#include <QDir>
#include <QFile>
#include <QGroupBox>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QRadioButton>
#include <QRegularExpression>
#include <QSettings>
#include <QStackedWidget>
#include <QTemporaryDir>
#include <QTimer>
#include <QToolButton>
#include <QTreeWidget>
#include <QVBoxLayout>
#include <QWheelEvent>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <iostream>
#include <sstream>
#include <thread>

using namespace RocketForgeTraining;
namespace fs = std::filesystem;

namespace {
    constexpr uint64_t OneMillion = 1000000;

    /** An add-on that lists two settings and adds no loss. */
    class DashboardAddOn : public RocketForge::TrainingAddOn {
    public:
        static std::vector<RocketForge::TunableSetting> Settings() {
            return {
                {.name = "strength", .defaultValue = 0.5f, .minimum = 0},
                {.name = "shape", .defaultValue = "ramp", .choices = {"flat", "ramp"}}
            };
        }

        explicit DashboardAddOn(const RocketForge::TrainingAddOnBuild&) {}

        torch::Tensor Loss(const RocketForge::TrainingRows&) override { return {}; }
    };

    REGISTER_TRAINING_ADDON("DashboardAddOn", DashboardAddOn)

    /** An optimizer that lists one setting and leaves the weights alone. */
    class DashboardOptimizer : public RocketForge::CustomOptimizer {
    public:
        static std::vector<RocketForge::TunableSetting> Settings() {
            return {{.name = "decay", .defaultValue = 0.9f, .minimum = 0, .maximum = 1}};
        }

        explicit DashboardOptimizer(const RocketForge::CustomOptimizerBuild&) {}

        void Step() override {}
    };

    REGISTER_OPTIMIZER("DashboardOptimizer", DashboardOptimizer)

    class AddOnStage : public RocketForge::TrainingStage {
    public:
        explicit AddOnStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {
            learnerConfig.PPO().addOns = {{"DashboardAddOn", {{"strength", 0.25f}}}};
            learnerConfig.training.policy.customOptimizer = RocketForge::CustomOptimizerConfig{"DashboardOptimizer"};
        }
    };

    /**
     * Two agents whose settings folders live in a temp dir, each with a queue as its main preset,
     * plus a queue preset "p" and a param-test preset "sweep" on the first.
     */
    struct PresetFixture {
        QTemporaryDir directory;
        fs::path appStatePath;
        std::string agentA;
        std::string agentB;

        explicit PresetFixture(const std::string& label)
            : agentA("PresetFixture" + label + "A"), agentB("PresetFixture" + label + "B") {
            ASSERT_TRUE(directory.isValid());
            const fs::path root(directory.path().toStdString());
            appStatePath = root / "forge_app_state.json";

            for (const std::string& agentName : {agentA, agentB}) {
                const fs::path modelsRoot = root / agentName / "Models";
                fs::create_directories(modelsRoot);
                AgentRegistry::RegisterOrReplace(agentName, [agentName, modelsRoot] {
                    std::unique_ptr<Agent> agent = std::make_unique<Agent>();
                    agent->agentName = agentName;
                    agent->modelPath = modelsRoot;

                    // Up to 3v3, so the stage pickers offer example-basic-score.
                    agent->maxTeamSize = 3;
                    return agent;
                });
                fs::create_directories(GetPresetsFolder(agentName));
            }

            Save(agentA, MAIN_PRESET_NAME, MakeQueue(agentA, {1}));
            Save(agentA, "p", MakeQueue(agentA, {3, 7}));
            Save(agentA, "sweep", MakeParamTest(agentA));
            Save(agentB, MAIN_PRESET_NAME, MakeQueue(agentB, {5}));
        }

        /** Creates an empty build for agentName, so the window and queue have a build to plan and lock against. */
        void AddBuild(const std::string& agentName, const std::string& buildName) const {
            BuildStorage(fs::path(directory.path().toStdString()) / agentName / "Models", buildName).EnsureBuildExists();
        }

        static ForgeSettings MakeQueue(const std::string& agentName, const std::vector<uint64_t>& targetsInMillions) {
            ForgeSettings settings;
            settings.agentName = agentName;

            for (uint64_t target : targetsInMillions) {
                StageSettings stage;
                stage.stageName = "example-basic-score";
                stage.targetTotalTimesteps = target * OneMillion;
                settings.stages.push_back(stage);
            }

            return settings;
        }

        static ForgeSettings MakeParamTest(const std::string& agentName) {
            ParamTestSettings paramTest;
            paramTest.chain = {{"example-basic-score", 2 * OneMillion}, {"example-basic-score", 4 * OneMillion}};
            paramTest.arms.resize(2);
            paramTest.arms[0].name = "baseline";
            paramTest.arms[1].name = "wide";

            ForgeSettings settings;
            settings.agentName = agentName;
            settings.paramTest = paramTest;
            return settings;
        }

        static void Save(const std::string& agentName, const std::string& presetName, const ForgeSettings& settings) {
            std::string error;
            ASSERT_TRUE(RocketForge::JsonSaveToFile(settings, GetPresetSettingsPath(agentName, presetName), &error));
        }
    };

    std::string ReadBytes(const fs::path& path) {
        std::ifstream in(path, std::ios::binary);
        std::ostringstream bytes;
        bytes << in.rdbuf();
        return bytes.str();
    }

    std::vector<uint64_t> QueueTargets(const TrainingQueueWidget& queue) {
        std::vector<uint64_t> targets;
        for (const StageSettings& stage : queue.Stages())
            targets.push_back(stage.targetTotalTimesteps);
        return targets;
    }
}

class TrainingDashboardTests {
public:
    /** A window that reads and writes only the fixture's app state and benchmark setup, showing the fixture's first agent. */
    static std::unique_ptr<MainWindow> MakePresetWindow(const PresetFixture& fixture) {
        const bool loadSettings = false;
        std::unique_ptr<MainWindow> window(new MainWindow(nullptr, loadSettings));
        window->m_saveDebounceTimer->stop();

        const fs::path benchmarkSettingsPath = fs::path(fixture.directory.path().toStdString()) / "forge_model_benchmark_settings.json";
        window->m_appStatePath = fixture.appStatePath;
        window->m_modelBenchmarkWidget->m_settingsPath = benchmarkSettingsPath;
        window->m_paramTestingWidget->m_benchmarkSettingsPath = benchmarkSettingsPath;

        window->LoadTrainingAgent(QString::fromStdString(fixture.agentA));
        return window;
    }

    static void SelectPresetInPicker(MainWindow& window, const QString& presetName) {
        QComboBox* picker = window.ui->presetCombo;
        const int index = picker->findData(presetName);
        ASSERT_TRUE(index >= 0);
        picker->setCurrentIndex(index);
    }

    /** The dashboard reads its cards from the printed report, so a card's metric printed only on some iterations would go blank in between. */
    static void DashboardReadsNoPeriodicMetric() {
        PresetFixture fixture("Metrics");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        QStringList read = window->m_iterationMetricLabels.keys();
        read << "Progress/Total Timesteps" << "Progress/Total Iterations" << "Progress/Game Hours" << "Progress/Collected Timesteps"
             << "Skill/Next Run Timestep"
             << "Skill/Rating 1v1" << "Skill/Rating 2v2" << "Skill/Rating 3v3";

        QStringList periodic;

        for (const QString& key : read) {
            if (RocketForge::IsPeriodicConsoleMetric(key.toStdString()))
                periodic << key;
        }

        if (!periodic.isEmpty())
            std::cerr << "The dashboard reads these metrics, which the console prints only periodically: " << periodic.join(", ").toStdString() << '\n';

        ASSERT_TRUE(periodic.isEmpty());
        ASSERT_TRUE(read.size() > 20);

        std::cout << "Dashboard metric checks passed.\n";
    }

    static void PresetSelectionLoadsItsStages() {
        PresetFixture fixture("Load");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        const std::vector<uint64_t> mainTargets = {1 * OneMillion};
        const std::vector<uint64_t> presetTargets = {3 * OneMillion, 7 * OneMillion};
        ASSERT_EQ(window->CurrentPresetName(), QString("main"));
        ASSERT_TRUE(QueueTargets(*window->m_queueWidget) == mainTargets);

        SelectPresetInPicker(*window, "p");
        ASSERT_EQ(window->CurrentPresetName(), QString("p"));
        ASSERT_TRUE(window->CurrentSettingsPath() == GetPresetSettingsPath(fixture.agentA, "p"));
        ASSERT_TRUE(QueueTargets(*window->m_queueWidget) == presetTargets);
        ASSERT_EQ(LoadSelectedPreset(fixture.agentA, fixture.appStatePath), std::string("p"));

        window->SetTrainingActive(true);
        ASSERT_FALSE(window->ui->presetCombo->isEnabled());
        window->SetTrainingActive(false);
        ASSERT_TRUE(window->ui->presetCombo->isEnabled());

        std::cout << "Preset selection checks passed.\n";
    }

    static void PresetSelectionSurvivesAgentSwitch() {
        PresetFixture fixture("Switch");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        const std::vector<uint64_t> otherAgentTargets = {5 * OneMillion};
        const std::vector<uint64_t> presetTargets = {3 * OneMillion, 7 * OneMillion};
        SelectPresetInPicker(*window, "p");

        window->LoadTrainingAgent(QString::fromStdString(fixture.agentB));
        ASSERT_EQ(window->CurrentPresetName(), QString("main"));
        ASSERT_TRUE(QueueTargets(*window->m_queueWidget) == otherAgentTargets);

        window->LoadTrainingAgent(QString::fromStdString(fixture.agentA));
        ASSERT_EQ(window->CurrentPresetName(), QString("p"));
        ASSERT_TRUE(QueueTargets(*window->m_queueWidget) == presetTargets);

        std::cout << "Preset agent-switch checks passed.\n";
    }

    static void PresetSaveWritesOnlyThatPreset() {
        PresetFixture fixture("Save");
        const fs::path mainPath = GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME);
        const fs::path presetPath = GetPresetSettingsPath(fixture.agentA, "p");
        const std::string mainBytes = ReadBytes(mainPath);

        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        SelectPresetInPicker(*window, "p");

        window->ui->metricsCheck->setChecked(!window->ui->metricsCheck->isChecked());
        const bool metricsEnabled = window->ui->metricsCheck->isChecked();
        window->FlushPendingSettingsSave();

        const ForgeSettingsLoadResult saved = LoadForgeSettings(presetPath);
        ASSERT_TRUE(saved.ok);
        ASSERT_EQ(saved.value.globals.metricsEnabled, metricsEnabled);
        ASSERT_EQ(saved.value.stages.size(), size_t(2));
        ASSERT_TRUE(ReadBytes(mainPath) == mainBytes);

        std::cout << "Preset save checks passed.\n";
    }

    static void SavingKeepsSettingsWithoutAControl() {
        PresetFixture fixture("Globals");
        ForgeSettings settings = PresetFixture::MakeQueue(fixture.agentA, {1});
        fixture.AddBuild(fixture.agentA, settings.buildName);
        settings.globals.skillTestingEnabled = false;
        settings.globals.metricsProject = "my-project";
        settings.finishedRunSegmentIds = {"v1.00"};
        PresetFixture::Save(fixture.agentA, MAIN_PRESET_NAME, settings);

        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        window->ui->metricsCheck->setChecked(!window->ui->metricsCheck->isChecked());
        window->FlushPendingSettingsSave();

        const ForgeSettingsLoadResult saved = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME));
        ASSERT_TRUE(saved.ok);
        ASSERT_TRUE(saved.value.globals.metricsEnabled != settings.globals.metricsEnabled);
        ASSERT_FALSE(saved.value.globals.skillTestingEnabled);
        ASSERT_EQ(saved.value.globals.metricsProject, std::string("my-project"));
        ASSERT_TRUE(saved.value.finishedRunSegmentIds == settings.finishedRunSegmentIds);

        std::cout << "Kept settings checks passed.\n";
    }

    static void AnUnreadableSettingsFileIsNeverReplaced(const QString& output) {
        PresetFixture fixture("Unreadable");
        const fs::path path = GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME);
        const std::string broken = "{ \"stages\": [";
        std::ofstream(path, std::ios::binary | std::ios::trunc) << broken;

        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        ASSERT_FALSE(window->ui->settingsErrorLabel->isHidden());
        ASSERT_TRUE(window->m_queueWidget->IsReadOnly());
        ASSERT_FALSE(window->ui->newBuildBtn->isEnabled());

        if (!output.isEmpty()) {
            ASSERT_TRUE(QDir().mkpath(output));
            window->resize(window->minimumSize());
            window->show();
            QApplication::processEvents();
            ASSERT_TRUE(window->grab().save(output + "/settings-unreadable.png"));
        }

        window->SaveSettingsNow();
        ASSERT_EQ(ReadBytes(path), broken);

        bool dispatched = false;
        window->m_dispatchRun = [&](const ForgeSettings&, const QString&) { return dispatched = true; };
        const auto start = [&] { window->ui->continueTrainingBtn->click(); };

        // Start reads the file again, so it must work before the agent has a build.
        ASSERT_TRUE(window->ui->continueTrainingBtn->isEnabled());
        ASSERT_TRUE(AnswerPrompts(start, {"OK"}, {}, {}, {}).first().contains("can't be read"));
        ASSERT_EQ(ReadBytes(path), broken);

        // Once the file is repaired, Start shows its queue instead of training it unseen.
        PresetFixture::Save(fixture.agentA, MAIN_PRESET_NAME, PresetFixture::MakeQueue(fixture.agentA, {4}));
        ASSERT_TRUE(AnswerPrompts(start, {"OK"}, {}, {}, {}).first().contains("loaded again"));
        const std::vector<uint64_t> repairedTargets = {4 * OneMillion};
        ASSERT_TRUE(QueueTargets(*window->m_queueWidget) == repairedTargets);
        ASSERT_TRUE(window->ui->settingsErrorLabel->isHidden());
        ASSERT_FALSE(window->m_queueWidget->IsReadOnly());
        ASSERT_FALSE(window->ui->continueTrainingBtn->isEnabled());
        ASSERT_FALSE(dispatched);

        std::cout << "Unreadable settings checks passed.\n";
    }

    /** Records segmentId for the first entry of the fixture's main preset, as a console run would while the window is open. */
    static void RecordProgressBehindTheWindow(const PresetFixture& fixture, const std::string& segmentId) {
        const fs::path path = GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME);
        ForgeSettingsLoadResult file = LoadForgeSettings(path);
        ASSERT_TRUE(file.ok);

        StageSettings& entry = file.value.stages[0];
        SaveRequestedSetup(entry);
        entry.createdSegmentId = segmentId;
        entry.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
        entry.bootstrap.selectedExistingVersionId = segmentId;
        PresetFixture::Save(fixture.agentA, MAIN_PRESET_NAME, file.value);
    }

    static void SavingTakesOverProgressRecordedElsewhere(const QString& output) {
        PresetFixture fixture("Stale");
        fixture.AddBuild(fixture.agentA, RocketForge::DEFAULT_BUILD_NAME);
        PresetFixture::Save(fixture.agentA, MAIN_PRESET_NAME, PresetFixture::MakeQueue(fixture.agentA, {1, 2}));
        const fs::path path = GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME);
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        const auto save = [&] { window->SaveSettingsNow(); };

        // The rows still match, so the progress and the edit are both kept without asking.
        RecordProgressBehindTheWindow(fixture, "v1.00");
        window->ui->debugMetricsCheck->setChecked(true);
        ASSERT_EQ(AnswerPrompts(save, {}, {}, {}, {}).size(), 0);
        ForgeSettingsLoadResult saved = LoadForgeSettings(path);
        ASSERT_TRUE(saved.ok);
        ASSERT_EQ(saved.value.stages[0].createdSegmentId, std::string("v1.00"));
        ASSERT_TRUE(saved.value.globals.debugMetrics);
        ASSERT_EQ(window->m_queueWidget->Stages()[0].createdSegmentId, std::string("v1.00"));

        // A moved row can't be matched, so the user chooses; Cancel leaves both sides as they were.
        RecordProgressBehindTheWindow(fixture, "v1.05");
        const std::string recordedBytes = ReadBytes(path);
        emit window->m_queueWidget->m_rows[1]->moveUpRequested();
        const std::vector<uint64_t> movedTargets = {2 * OneMillion, 1 * OneMillion};
        ASSERT_TRUE(QueueTargets(*window->m_queueWidget) == movedTargets);
        ASSERT_EQ(AnswerPrompts(save, {"Cancel"}, {}, output, "preset-changed").size(), 1);
        ASSERT_EQ(ReadBytes(path), recordedBytes);
        ASSERT_TRUE(QueueTargets(*window->m_queueWidget) == movedTargets);

        ASSERT_EQ(AnswerPrompts(save, {"Load File"}, {}, {}, {}).size(), 1);
        ASSERT_EQ(window->m_queueWidget->Stages()[0].createdSegmentId, std::string("v1.05"));
        ASSERT_EQ(ReadBytes(path), recordedBytes);

        // A reset clears progress recorded elsewhere too.
        RecordProgressBehindTheWindow(fixture, "v1.07");
        QString error;
        ASSERT_TRUE(window->ResetQueueProgressNow(&error));
        saved = LoadForgeSettings(path);
        ASSERT_TRUE(saved.ok);
        ASSERT_TRUE(saved.value.stages[0].createdSegmentId.empty());

        std::cout << "Preset changed elsewhere checks passed.\n";
    }

    static void APresetInUseIsNotSaved() {
        PresetFixture fixture("InUse");
        const fs::path path = GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME);
        const std::string before = ReadBytes(path);
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        window->ui->debugMetricsCheck->setChecked(true);

        {
            const SettingsFileLock otherRun(path);
            window->SaveSettingsNow();
            ASSERT_EQ(ReadBytes(path), before);
        }

        window->SaveSettingsNow();
        ASSERT_TRUE(ReadBytes(path) != before);

        std::cout << "Preset in use checks passed.\n";
    }

    static void EditsThatCannotBeSavedAreNotDroppedUnasked(const QString& output) {
        PresetFixture fixture("Refused");
        const fs::path path = GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME);
        const std::string before = ReadBytes(path);
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        const auto selectPreset = [&] { SelectPresetInPicker(*window, "p"); };
        window->ui->debugMetricsCheck->setChecked(true);

        {
            const SettingsFileLock otherRun(path);

            // The refused auto-save must not make the switch forget the edit.
            window->SaveSettingsNow();
            ASSERT_EQ(AnswerPrompts(selectPreset, {"Cancel"}, {}, output, "edits-not-saved").size(), 1);
            ASSERT_EQ(window->CurrentPresetName(), QString("main"));
            ASSERT_EQ(window->ui->presetCombo->currentData().toString(), QString("main"));
            ASSERT_TRUE(window->ui->debugMetricsCheck->isChecked());

            QString error;
            ASSERT_FALSE(window->RenameCurrentPresetNow("renamed", &error));
            ASSERT_TRUE(error.contains("in use"));

            ASSERT_EQ(AnswerPrompts(selectPreset, {"Drop Edits"}, {}, {}, {}).size(), 1);
            ASSERT_EQ(window->CurrentPresetName(), QString("p"));
        }

        ASSERT_EQ(ReadBytes(path), before);

        std::cout << "Refused save checks passed.\n";
    }

    static void SwitchingBuildsAsksBeforeForgettingProgress(const QString& output) {
        PresetFixture fixture("BuildSwitch");
        fixture.AddBuild(fixture.agentA, "First");
        fixture.AddBuild(fixture.agentA, "Second");
        ForgeSettings settings = PresetFixture::MakeQueue(fixture.agentA, {1});
        settings.buildName = "First";
        settings.stages[0].createdSegmentId = "v1.00";
        PresetFixture::Save(fixture.agentA, MAIN_PRESET_NAME, settings);
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        BuildComboBox* builds = window->ui->buildCombo;
        const auto recordedId = [&] { return window->m_queueWidget->Stages()[0].createdSegmentId; };
        const auto switchBuild = [&] { builds->setCurrentIndex(1 - builds->currentIndex()); };

        const QPointF middle = builds->rect().center();
        const QPoint noPixels, oneNotchDown(0, -120);
        const bool inverted = false;
        QWheelEvent
            wheel(middle, builds->mapToGlobal(middle), noPixels, oneNotchDown, Qt::NoButton, Qt::NoModifier, Qt::NoScrollPhase, inverted);
        QApplication::sendEvent(builds, &wheel);
        ASSERT_EQ(window->CurrentBuildName(), QString("First"));

        ASSERT_EQ(AnswerPrompts(switchBuild, {"Cancel"}, {}, output, "switch-build").size(), 1);
        ASSERT_EQ(window->CurrentBuildName(), QString("First"));
        ASSERT_EQ(recordedId(), std::string("v1.00"));

        // A save that falls due while the question is open must not write the new build with the old one's segments.
        const int saveDelay = window->m_saveDebounceTimer->interval();
        const auto savedBuild = [&] { return LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME)).value.buildName; };
        window->m_saveDebounceTimer->setInterval(0);
        window->ui->debugMetricsCheck->setChecked(true);
        ASSERT_EQ(AnswerPrompts(switchBuild, {"Cancel"}, {}, {}, {}).size(), 1);
        ASSERT_EQ(savedBuild(), std::string("First"));
        ASSERT_TRUE(window->m_saveDebounceTimer->isActive());
        window->m_saveDebounceTimer->setInterval(saveDelay);

        // New Build switches too, so it asks before it creates anything.
        ASSERT_EQ(AnswerPrompts([&] { window->OnNewBuildClicked(); }, {"Cancel"}, "Third", {}, {}).size(), 1);
        ASSERT_EQ(builds->findText("Third"), -1);

        ASSERT_EQ(AnswerPrompts(switchBuild, {"Yes"}, {}, {}, {}).size(), 1);
        ASSERT_EQ(window->CurrentBuildName(), QString("Second"));
        ASSERT_TRUE(recordedId().empty());

        // With nothing recorded there is nothing to ask about.
        ASSERT_EQ(AnswerPrompts(switchBuild, {}, {}, {}, {}).size(), 0);
        ASSERT_EQ(window->CurrentBuildName(), QString("First"));

        std::cout << "Build switch checks passed.\n";
    }

    /** Saves a segment that was trained to timesteps, with its checkpoint unless it is only on another machine. */
    static void SaveTrainedSegment(
        const BuildStorage& storage,
        const std::string& segmentId,
        const std::string& parentId,
        uint64_t timesteps,
        bool withCheckpoint
    ) {
        storage.EnsureBuildExists();
        TrainingSegmentMetadata segment;
        segment.segmentId = segmentId;
        segment.parentSegmentId = parentId;
        segment.stageName = "example-basic-score";
        segment.folderName = storage.MakeSegmentFolderName(segmentId, segment.stageName);
        segment.lastTrainedAt = "20260101-000000";
        segment.endTimestep = timesteps;
        storage.SaveSegment(segment);

        if (withCheckpoint)
            RocketForgeTests::MakeCheckpointFolder(storage.SegmentCheckpointsRoot(segment.folderName) / std::to_string(timesteps));
    }

    static BuildStorage BuildOf(const PresetFixture& fixture, const std::string& buildName) {
        return BuildStorage(fs::path(fixture.directory.path().toStdString()) / fixture.agentA / "Models", buildName);
    }

    static ForgeSettings QueueContinuing(const PresetFixture& fixture, const std::string& buildName, const std::string& segmentId) {
        ForgeSettings settings = PresetFixture::MakeQueue(fixture.agentA, {100, 200});
        settings.buildName = buildName;
        SaveRequestedSetup(settings.stages[0]);
        FlipBootstrapToContinueExisting(settings.stages[0], segmentId);
        return settings;
    }

    static void RenamingABuildKeepsTheQueuesProgress() {
        PresetFixture fixture("RenameBuild");
        const bool withCheckpoint = true;
        SaveTrainedSegment(BuildOf(fixture, "Main"), "v1.00", {}, OneMillion, withCheckpoint);
        fixture.AddBuild(fixture.agentA, "Another");
        PresetFixture::Save(fixture.agentA, MAIN_PRESET_NAME, QueueContinuing(fixture, "Main", "v1.00"));
        PresetFixture::Save(fixture.agentA, "p", QueueContinuing(fixture, "Main", "v1.00"));
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        const auto rename = [&] { window->OnRenameBuildClicked(); };

        {
            const TrainingBuildLock otherTrainer(BuildOf(fixture, "Main").BuildRoot());
            const QStringList refused = AnswerPrompts(rename, {"OK"}, "Renamed", {}, {});
            ASSERT_EQ(refused.size(), 1);
            ASSERT_TRUE(refused[0].contains("in use"));
            ASSERT_EQ(window->CurrentBuildName(), QString("Main"));
        }

        // An edit that hasn't been saved yet must reach the renamed preset.
        window->ui->debugMetricsCheck->setChecked(true);
        ASSERT_EQ(AnswerPrompts(rename, {}, "Renamed", {}, {}).size(), 0);
        ASSERT_EQ(window->CurrentBuildName(), QString("Renamed"));
        ASSERT_EQ(window->m_queueWidget->Stages()[0].createdSegmentId, std::string("v1.00"));

        for (const std::string& preset : {std::string(MAIN_PRESET_NAME), std::string("p")}) {
            const ForgeSettingsLoadResult saved = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, preset));
            ASSERT_TRUE(saved.ok);
            ASSERT_EQ(saved.value.buildName, std::string("Renamed"));
            ASSERT_EQ(saved.value.stages[0].createdSegmentId, std::string("v1.00"));
            ASSERT_EQ(saved.value.globals.debugMetrics, preset == MAIN_PRESET_NAME);
        }

        std::cout << "Build rename checks passed.\n";
    }

    static void AMissingBuildIsNotSwappedForAnother(const QString& output) {
        PresetFixture fixture("MissingBuild");
        fixture.AddBuild(fixture.agentA, "Main");
        PresetFixture::Save(fixture.agentA, "p", QueueContinuing(fixture, "Gone", "v1.00"));
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        ASSERT_EQ(window->CurrentBuildName(), QString("Main")); // The preset never chose a build.

        SelectPresetInPicker(*window, "p");
        ASSERT_EQ(window->CurrentBuildName(), QString("Gone"));
        ASSERT_EQ(window->ui->buildCombo->currentText(), QString("Gone (missing)"));
        ASSERT_FALSE(window->ui->renameBuildBtn->isEnabled());

        if (!output.isEmpty()) {
            ASSERT_TRUE(QDir().mkpath(output));
            window->resize(window->minimumSize());
            window->show();
            QApplication::processEvents();
            QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete); // The rows of the preset shown before.
            ASSERT_TRUE(window->grab().save(output + "/missing-build.png"));
        }

        bool dispatched = false;
        window->m_dispatchRun = [&](const ForgeSettings&, const QString&) { return dispatched = true; };
        const QStringList prompts = AnswerPrompts([&] { window->OnStartTrainingClicked(); }, {"OK"}, {}, {}, {});
        ASSERT_EQ(prompts.size(), 1);
        ASSERT_TRUE(prompts[0].contains("build Gone"));
        ASSERT_FALSE(dispatched);

        window->ui->debugMetricsCheck->setChecked(true);
        window->SaveSettingsNow();
        ASSERT_EQ(LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, "p")).value.buildName, std::string("Gone"));
        ASSERT_FALSE(fs::exists(BuildOf(fixture, "Gone").BuildRoot()));

        std::cout << "Missing build checks passed.\n";
    }

    static void ASegmentWhoseCheckpointsAreElsewhereSaysSo() {
        PresetFixture fixture("NotPulled");
        const bool withCheckpoint = false;
        SaveTrainedSegment(BuildOf(fixture, "Main"), "v1.00", {}, OneMillion, withCheckpoint);
        PresetFixture::Save(fixture.agentA, MAIN_PRESET_NAME, QueueContinuing(fixture, "Main", "v1.00"));
        const std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);

        ASSERT_EQ(window->m_queueWidget->m_rows[0]->m_versionLabel->text(), QString("Not on this PC: v1.00"));

        std::cout << "Segment without checkpoints checks passed.\n";
    }

    static void GoingBackAsksAboutFilesFromLaterTraining(const QString& output) {
        PresetFixture fixture("LaterFiles");
        const BuildStorage storage = BuildOf(fixture, "Main");
        const bool withCheckpoint = true;
        SaveTrainedSegment(storage, "v1.00", {}, OneMillion, withCheckpoint);
        const fs::path benchmark = storage.SkillBenchmarksRoot() / "newer";
        fs::create_directories(benchmark);
        std::ofstream(benchmark / "STATS.json") << R"({"source_version_id": "v1.00", "timesteps": 5000000})";

        if (!output.isEmpty())
            ASSERT_TRUE(QDir().mkpath(output));

        struct Case {
            QString button;
            bool starts;
            bool deletes;
        };

        for (const Case& answer : {Case{"Delete", true, true}, Case{"Keep", true, false}, Case{"Cancel", false, false}}) {
            ForgeSettings settings = QueueContinuing(fixture, "Main", "v1.00");
            bool starts = false;
            const auto ask = [&] { starts = ForgeGUI::ConfirmUnusedPolicies(nullptr, settings, {}); };
            const QStringList prompts = AnswerPrompts(ask, {answer.button}, {}, output, "later-files");

            ASSERT_EQ(prompts.size(), 1);
            ASSERT_TRUE(prompts[0].contains("Continuing from v1.00. Later training left 1 skill benchmark"));
            ASSERT_EQ(starts, answer.starts);
            ASSERT_EQ(settings.globals.deleteUnusedPolicies, answer.deletes);
            ASSERT_TRUE(fs::exists(benchmark)); // The run deletes them, once its checkpoint has loaded.
        }

        std::cout << "Later training files checks passed.\n";
    }

    static void FileManagementLeavesABuildInUseAlone() {
        PresetFixture fixture("FilesInUse");
        const BuildStorage storage = BuildOf(fixture, "Main");
        const bool withCheckpoint = true;
        SaveTrainedSegment(storage, "v1.00", {}, OneMillion, withCheckpoint);

        const bool trainingActive = false;
        VersionManagementDialog dialog(
            QString::fromStdString(fixture.agentA),
            QString(),
            QString(),
            trainingActive,
            QString(),
            QString(),
            QString(),
            QString(),
            nullptr
        );
        const qint64 timeoutMs = 10000;
        const unsigned long pollMs = 10;
        QElapsedTimer timer;
        timer.start();

        while (dialog.m_table->rowCount() < 1 && timer.elapsed() < timeoutMs) {
            QApplication::processEvents();
            QThread::msleep(pollMs);
        }

        ASSERT_EQ(dialog.m_table->rowCount(), 1);
        dialog.m_table->selectRow(0);
        const auto remove = [&] { dialog.DeleteVersion(); };

        {
            const TrainingBuildLock otherTrainer(storage.BuildRoot());
            const QStringList prompts = AnswerPrompts(remove, {"Yes", "OK"}, {}, {}, {});
            ASSERT_EQ(prompts.size(), 2);
            ASSERT_TRUE(prompts[1].contains("Build Main can't be changed now"));
            ASSERT_TRUE(storage.LoadSegmentById("v1.00").has_value());
        }

        ASSERT_EQ(AnswerPrompts(remove, {"Yes"}, {}, {}, {}).size(), 1);
        ASSERT_FALSE(storage.LoadSegmentById("v1.00").has_value());

        std::cout << "File Management lock checks passed.\n";
    }

    // A run that ends while a question is open moves File Management to its agent, and the answer must not act on that one.
    static void FileManagementKeepsItsAgentWhileADialogIsOpen() {
        PresetFixture fixture("FilesContext");
        const QString shown = QString::fromStdString(fixture.agentA);
        const QString trained = QString::fromStdString(fixture.agentB);
        const bool trainingActive = false;
        const QString none;
        VersionManagementDialog files(shown, none, none, trainingActive, none, none, none, none, nullptr);

        QDialog question;
        question.setModal(true);
        question.show();
        files.SetContext(trained, none, none);
        ASSERT_EQ(files.CurrentAgentName(), shown);

        QElapsedTimer timer;
        const qint64 waitMs = 300, timeoutMs = 10000;
        const unsigned long pollMs = 10;
        timer.start();

        while (timer.elapsed() < waitMs) {
            QApplication::processEvents();
            QThread::msleep(pollMs);
        }

        ASSERT_EQ(files.CurrentAgentName(), shown);

        question.hide();

        while (files.CurrentAgentName() != trained && timer.elapsed() < timeoutMs) {
            QApplication::processEvents();
            QThread::msleep(pollMs);
        }

        ASSERT_EQ(files.CurrentAgentName(), trained);
        std::cout << "File Management context checks passed.\n";
    }

    static void RowsKeepMissingSegmentsAndUnknownStages(const QString& output) {
        PresetFixture fixture("Missing");
        fixture.AddBuild(fixture.agentA, "Learning");
        BuildStorage storage(fs::path(fixture.directory.path().toStdString()) / fixture.agentA / "Models", "Learning");
        TrainingSegmentMetadata other;
        other.segmentId = "v1.09";
        other.stageName = "example-basic-score";
        other.folderName = storage.MakeSegmentFolderName(other.segmentId, other.stageName);
        storage.SaveSegment(other);

        ForgeSettings settings = PresetFixture::MakeQueue(fixture.agentA, {1, 2});
        settings.buildName = "Learning";
        settings.stages[0].bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
        settings.stages[0].bootstrap.sourceStage = "example-basic-score";
        settings.stages[0].bootstrap.sourceVersionId = "v1.02";
        PresetFixture::Save(fixture.agentA, MAIN_PRESET_NAME, settings);

        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        const TrainingQueueWidget& queue = *window->m_queueWidget;
        ASSERT_EQ(queue.m_rows[0]->m_sourceVersionCombo->currentText(), QString("v1.02 (missing)"));
        ASSERT_EQ(queue.m_rows[0]->m_versionLabel->text(), QString("Missing segment: v1.02"));
        ASSERT_EQ(queue.Stages()[0].bootstrap.sourceVersionId, std::string("v1.02"));

        const std::vector<std::string> missingErrors = ValidateQueuePlan(window->BuildForgeSettingsFromUI());
        ASSERT_EQ(missingErrors.size(), size_t(1));
        ASSERT_TRUE(QString::fromStdString(missingErrors[0]).contains("segment v1.02 isn't in build Learning"));

        settings.stages[1].stageName = "removed-stage";
        PresetFixture::Save(fixture.agentA, MAIN_PRESET_NAME, settings);
        window->LoadOrCreateForgeSettings();
        ASSERT_FALSE(queue.m_rows[1]->HasKnownStage());
        ASSERT_EQ(queue.m_rows[1]->m_versionLabel->text(), QString("Unknown training stage"));
        ASSERT_EQ(queue.Stages()[1].stageName, std::string("removed-stage"));
        ASSERT_FALSE(ValidateForgeSettings(window->BuildForgeSettingsFromUI()).empty());

        if (!output.isEmpty()) {
            ASSERT_TRUE(QDir().mkpath(output));
            window->resize(window->minimumSize());
            window->show();
            QApplication::processEvents();
            QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete); // The rows shown before.
            ASSERT_TRUE(window->grab().save(output + "/missing-rows.png"));
        }

        std::cout << "Missing segment and stage checks passed.\n";
    }

    static void ClosingDuringABenchmarkWaitsForItsGames(const QString& output) {
        PresetFixture fixture("BenchmarkClose");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        window->show();
        ModelBenchmarkWidget& benchmark = *window->m_modelBenchmarkWidget;
        const auto close = [&] { window->close(); };
        const auto endRun = [&](bool gamesUnsaved) {
            benchmark.m_running = false;
            emit benchmark.RunEnded(gamesUnsaved);
            QApplication::processEvents();
        };
        const bool gamesUnsaved = true;
        benchmark.m_running = true;

        ASSERT_EQ(AnswerPrompts(close, {"Cancel"}, {}, output, "close-benchmark").size(), 1);
        ASSERT_TRUE(window->isVisible());
        ASSERT_FALSE(window->m_closeAfterBenchmark);

        // Games that could not be saved keep the window open.
        ASSERT_EQ(AnswerPrompts(close, {"Yes"}, {}, {}, {}).size(), 1);
        ASSERT_TRUE(window->isVisible());
        endRun(gamesUnsaved);
        ASSERT_TRUE(window->isVisible());

        benchmark.m_running = true;
        ASSERT_EQ(AnswerPrompts(close, {"Yes"}, {}, {}, {}).size(), 1);
        endRun(!gamesUnsaved);
        ASSERT_FALSE(window->isVisible());

        std::cout << "Benchmark close checks passed.\n";
    }

    static void PresetSwitchSavesThePendingEdit() {
        PresetFixture fixture("Pending");
        const fs::path mainPath = GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME);
        const fs::path presetPath = GetPresetSettingsPath(fixture.agentA, "p");
        const std::string mainBytes = ReadBytes(mainPath);

        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        SelectPresetInPicker(*window, "p");

        window->ui->metricsCheck->setChecked(!window->ui->metricsCheck->isChecked());
        const bool metricsEnabled = window->ui->metricsCheck->isChecked();
        ASSERT_TRUE(window->m_saveDebounceTimer->isActive());
        SelectPresetInPicker(*window, "main");

        const ForgeSettingsLoadResult saved = LoadForgeSettings(presetPath);
        ASSERT_TRUE(saved.ok);
        ASSERT_EQ(saved.value.globals.metricsEnabled, metricsEnabled);
        ASSERT_TRUE(ReadBytes(mainPath) == mainBytes);

        std::cout << "Preset switch pending-save checks passed.\n";
    }

    static void ClosingSavesTheLastEdits() {
        PresetFixture fixture("CloseEdits");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        TrainingStageRowWidget* row = window->m_queueWidget->m_rows[0];
        ASSERT_FALSE(row->m_notesDebounceTimer->isActive());

        window->show();
        row->m_versionNotesEdit->setPlainText("typed just before closing");
        ASSERT_TRUE(row->m_notesDebounceTimer->isActive());
        ASSERT_EQ(AnswerPrompts([&] { window->close(); }, {}, {}, {}, {}).size(), 0);
        ASSERT_FALSE(window->isVisible());

        const ForgeSettingsLoadResult saved = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME));
        ASSERT_TRUE(saved.ok);
        ASSERT_EQ(saved.value.stages[0].versionNotes, std::string("typed just before closing"));

        std::cout << "Close with pending edits checks passed.\n";
    }

    static void SwitchingDebugAgentsSavesTheLastEdit() {
        PresetFixture fixture("DebugSwitch");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        DebugTabWidget& debugTab = *window->m_debugTab;
        debugTab.m_agentCombo->FollowAgent(QString::fromStdString(fixture.agentA));
        ASSERT_EQ(debugTab.m_currentAgent, QString::fromStdString(fixture.agentA));

        const bool showCriticHeads = false;
        debugTab.SetShowCriticHeads(showCriticHeads);
        ASSERT_TRUE(debugTab.m_saveTimer->isActive());
        debugTab.m_agentCombo->FollowAgent(QString::fromStdString(fixture.agentB));
        ASSERT_EQ(debugTab.m_currentAgent, QString::fromStdString(fixture.agentB));

        const ForgeDebugSettingsLoadResult saved = LoadForgeDebugSettings(GetDefaultForgeDebugSettingsPath(fixture.agentA));
        ASSERT_TRUE(saved.ok);
        ASSERT_EQ(saved.value.debug.showCriticHeads, showCriticHeads);

        const bool runActive = true;
        debugTab.SetRunActive(runActive);
        ASSERT_FALSE(debugTab.m_stageCombo->isEnabled());
        debugTab.SetRunActive(!runActive);
        ASSERT_TRUE(debugTab.m_stageCombo->isEnabled());

        std::cout << "Debug agent switch checks passed.\n";
    }

    static void QueueKeepsSmallTargets() {
        const uint64_t smallTarget = 250'000;
        StageSettings stage = PresetFixture::MakeQueue("example-agent", {1}).stages.front();
        stage.targetTotalTimesteps = smallTarget;

        TrainingQueueWidget queue;
        queue.SetStages({stage});
        ASSERT_EQ(queue.Stages()[0].targetTotalTimesteps, smallTarget);

        // The step buttons keep to round numbers, so stepping never goes below 1M or changes a smaller typed target downwards.
        TimestepSpinBox* target = queue.m_rows[0]->m_targetSpin;
        target->stepBy(-1);
        ASSERT_EQ(target->value(), 0.25);
        target->setValue(50.0);
        target->stepBy(-1);
        ASSERT_EQ(target->value(), 1.0);
        ASSERT_TRUE(queue.m_rows[0]->styleSheet().isEmpty());

        // A target of 0 can't be trained, so the row shows it as an error, outlining only itself.
        target->setValue(0.0);
        ASSERT_EQ(queue.Stages()[0].targetTotalTimesteps, uint64_t(0));
        ASSERT_TRUE(queue.m_rows[0]->styleSheet().startsWith("TrainingStageRowWidget {"));

        std::cout << "Small target checks passed.\n";
    }

    static void QueueLabelsWaitForTypingToPause() {
        PresetFixture fixture("LabelDelay");
        fixture.AddBuild(fixture.agentA, "Learning");
        TrainingQueueWidget queue;
        queue.SetAgentName(QString::fromStdString(fixture.agentA));
        queue.SetBuildName("Learning");
        queue.SetStages(PresetFixture::MakeQueue(fixture.agentA, {1, 2}).stages);
        ASSERT_FALSE(queue.m_versionLabelTimer->isActive());

        TrainingStageRowWidget* second = queue.m_rows[1];
        second->m_startsNewChainCheck->setChecked(true);
        ASSERT_TRUE(queue.m_versionLabelTimer->isActive());

        // A run starting right after the edit still gets up-to-date labels.
        second->m_versionLabel->setText("not refreshed yet");
        const bool readOnly = true;
        queue.SetReadOnly(readOnly);
        ASSERT_FALSE(queue.m_versionLabelTimer->isActive());
        ASSERT_TRUE(second->m_versionLabel->text().startsWith("Will create"));

        std::cout << "Label delay checks passed.\n";
    }

    static void ACancelledAnalysisNeverStarts() {
        AnalysisWorker worker;
        QList<int> failedRuns;
        QObject::connect(&worker, &AnalysisWorker::analysisFailed, [&](int runId, const QString&) { failedRuns << runId; });
        const int cancelledRun = 1;
        const int nextRun = 2;
        const int timesteps = 100;

        // Cancel can arrive while the run is still queued behind an earlier one.
        worker.Cancel(cancelledRun);
        for (const int runId : {cancelledRun, nextRun})
            worker.Start(runId, "example-agent", "stage-that-does-not-exist", {}, {}, {}, timesteps);

        ASSERT_TRUE(failedRuns == QList<int>({nextRun}));
        std::cout << "Analysis cancel checks passed.\n";
    }

    static void AnAnalysisWaitsForOtherRuns(const QString& output) {
        PresetFixture fixture("AnalysisWaits");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        RewardImpactWidget& analysis = *window->m_impactAnalysisWidget->m_results;
        ASSERT_TRUE(analysis.m_runButton->isEnabled());

        // Training that starts while an analysis runs cancels it.
        analysis.ShowRunning();
        window->SetTrainingActive(true);
        ASSERT_TRUE(analysis.m_stack->currentWidget() == analysis.m_readyPage);
        ASSERT_FALSE(analysis.m_runButton->isEnabled());
        ASSERT_TRUE(analysis.m_blockedLabel->text().contains("cancelled"));

        if (!output.isEmpty()) {
            ASSERT_TRUE(QDir().mkpath(output));
            window->m_modeStack->setCurrentWidget(window->m_impactAnalysisWidget);
            window->resize(window->minimumSize());
            window->show();
            QApplication::processEvents();
            ASSERT_TRUE(window->grab().save(output + "/analysis-blocked.png"));
        }

        window->SetTrainingActive(false);
        ASSERT_TRUE(analysis.m_runButton->isEnabled());
        ASSERT_TRUE(analysis.m_blockedLabel->isHidden());

        std::cout << "Analysis blocking checks passed.\n";
    }

    /** Closing the window sends the stop while the render may still be queued, then waits for it. */
    static void AStoppedDebugRenderNeverStarts() {
        DebugRenderWorker worker;
        int finished = 0;
        int failed = 0;
        QObject::connect(&worker, &DebugRenderWorker::Finished, [&] { finished++; });
        QObject::connect(&worker, &DebugRenderWorker::Failed, [&] { failed++; });

        const bool isImported = false;
        const bool showRewards = false;
        const bool includeStaticOpponent = false;
        const int playerIndex = 0;
        const auto runUnknownStage = [&] {
            worker
                .Run("example-agent", "stage-that-does-not-exist", {}, isImported, showRewards, playerIndex, {}, includeStaticOpponent, {});
        };

        worker.Stop();
        runUnknownStage();
        ASSERT_EQ(finished, 1);
        ASSERT_EQ(failed, 0);

        worker.ClearStop();
        runUnknownStage();
        ASSERT_EQ(failed, 1);

        std::cout << "Debug render stop checks passed.\n";
    }

    static void LinesOfTwoThreadsStayApart() {
        ConsoleCapture capture;
        QStringList lines;
        QObject::connect(
            &capture,
            &ConsoleCapture::LineReceived,
            &capture,
            [&](const QString& line) { lines << line; },
            Qt::DirectConnection
        );

        std::ostream out(&capture);
        out << "Overall Steps";
        std::thread([&] { out << "saved a checkpoint\nand a half"; }).join();
        out << ": 5\r\n";
        out << "no newline" << std::flush;

        ASSERT_TRUE(lines == QStringList({"saved a checkpoint", "Overall Steps: 5", "no newline"}));
        std::cout << "Console line checks passed.\n";
    }

    static void ComparisonBarsFollowTheWeightsSign(const QString& output) {
        struct Case {
            const char* name;
            float weight;
            double positiveShare;
            double negativeShare;
        };

        const Case cases[] = {{"Reward", 1.f, 0.25, 0.0}, {"Penalty", -4.f, 0.0, 1.0}};
        std::vector<RocketForge::RewardTableEntry> entries;

        for (const Case& testCase : cases) {
            RocketForge::RewardTableEntry entry = {};
            entry.name = testCase.name;
            entry.weight = testCase.weight;
            entry.range = {0.f, 1.f};
            entries.push_back(entry);
        }

        RewardComparisonWidget widget(RocketForge::RewardComparisonTable::Build(entries));
        QTableWidget* bars = nullptr;

        // The bars are the fifth column of the list; the ratio table has one column per reward.
        for (QTableWidget* table : widget.findChildren<QTableWidget*>()) {
            if (table->columnCount() == 5)
                bars = table;
        }

        ASSERT_TRUE(bars != nullptr);

        for (const Case& testCase : cases) {
            const QList<QTableWidgetItem*> names = bars->findItems(testCase.name, Qt::MatchExactly);
            ASSERT_EQ(names.size(), 1);
            const QTableWidgetItem* bar = bars->item(names[0]->row(), 4);
            ASSERT_EQ(bar->data(Qt::UserRole).toDouble(), testCase.positiveShare);
            ASSERT_EQ(bar->data(Qt::UserRole + 1).toDouble(), testCase.negativeShare);
        }

        if (!output.isEmpty()) {
            const QSize size(900, 400);
            widget.resize(size);
            ASSERT_TRUE(widget.grab().save(output + "/reward-comparison-bars.png"));
        }

        std::cout << "Comparison bar checks passed.\n";
    }

    /** Rewards of other stages stay in the saved selection, although the shown stage's first snapshot lacks them. */
    static void TheRewardSelectionSurvivesANewWindow() {
        DebugBridge bridge;
        RewardVisualizerWindow window(&bridge);
        QStringList selection;
        QObject::connect(&window, &RewardVisualizerWindow::SelectionChanged, [&](const QStringList& names) { selection = names; });

        ForgeDebug::DebugSettings settings;
        settings.hasRewardSelection = true;
        settings.debugEnabledRewards = {"Touch", "Reward Of Another Stage"};
        window.InitFromSettings(settings);

        const bool enabled = true;
        ForgeDebug::RewardDebugSnapshot snapshot = {};

        for (const char* name : {"Goal", "Touch"}) {
            ForgeDebug::RewardRosterEntry entry = {};
            entry.name = name;
            entry.desiredEnabled = enabled;
            snapshot.roster.push_back(entry);
        }

        window.OnSnapshotReady(snapshot);
        ASSERT_EQ(selection, QStringList({"Goal", "Touch", "Reward Of Another Stage"}));

        std::cout << "Reward selection checks passed.\n";
    }

    static void ParamTestPresetIsReadOnly() {
        PresetFixture fixture("ParamTest");
        const fs::path sweepPath = GetPresetSettingsPath(fixture.agentA, "sweep");
        const std::string sweepBytes = ReadBytes(sweepPath);

        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        SelectPresetInPicker(*window, "sweep");
        ASSERT_TRUE(window->ui->presetCombo->currentText().contains("param test"));
        ASSERT_EQ(window->m_queueWidget->Stages().size(), size_t(4));
        ASSERT_TRUE(window->m_queueWidget->IsReadOnly());
        ASSERT_FALSE(window->ui->paramTestNoticeLabel->isHidden());
        ASSERT_FALSE(window->ui->newBuildBtn->isEnabled());
        ASSERT_FALSE(window->ui->renameBuildBtn->isEnabled());

        window->SaveSettingsNow();
        ASSERT_TRUE(ReadBytes(sweepPath) == sweepBytes);

        SelectPresetInPicker(*window, "main");
        ASSERT_FALSE(window->m_queueWidget->IsReadOnly());
        ASSERT_TRUE(window->ui->paramTestNoticeLabel->isHidden());
        ASSERT_TRUE(window->ui->newBuildBtn->isEnabled());

        std::cout << "Param-test preset checks passed.\n";
    }

    /** Writes a build as the first release saved it: no format marker, one checkpoint, and a recent version without a record. */
    static fs::path WriteOldSaves(const PresetFixture& fixture, const std::string& buildName) {
        const fs::path models = fs::path(fixture.directory.path().toStdString()) / fixture.agentA / "Models";
        fixture.AddBuild(fixture.agentA, buildName);
        fs::remove(models / RocketForge::SAVE_FORMAT_FILE_NAME);

        const fs::path checkpoint = models / buildName / "segments" / "v1.00_stage" / "checkpoints" / "1000";
        fs::create_directories(checkpoint);
        std::ofstream(checkpoint / "RUNNING_STATS.json") << R"({"total_timesteps": 1000, "twin_critics": true})";
        std::ofstream(checkpoint / "CRITIC.lt") << "critic";
        std::ofstream(checkpoint / "CRITIC2.lt") << "critic";

        const fs::path version = models / buildName / "recent_policy_versions" / "v1.00_600";
        fs::create_directories(version);
        std::ofstream(version / "STATS.json") << R"({"timesteps": 600})";

        return models;
    }

    /**
     * Runs action, clicking the first button whose text is in clicks on each message box and naming a new build buildName.
     * Returns every message box's text, and saves a picture of each modal dialog to output when that is set.
     */
    static QStringList AnswerPrompts(
        const std::function<void()>& action,
        const QStringList& clicks,
        const QString& buildName,
        const QString& output,
        const QString& pictureName
    ) {
        QStringList texts;
        QTimer responder;
        QObject::connect(&responder, &QTimer::timeout, [&] {
            QWidget* modal = QApplication::activeModalWidget();
            if (modal == nullptr)
                return;

            const auto savePicture = [&](const QString& suffix) {
                if (!output.isEmpty())
                    ASSERT_TRUE(modal->grab().save(QString("%1/%2-%3.png").arg(output, pictureName, suffix)));
            };

            if (auto* input = qobject_cast<QInputDialog*>(modal)) {
                input->setTextValue(buildName);
                input->accept();
            } else if (auto* message = qobject_cast<QMessageBox*>(modal)) {
                texts << message->text() + "\n" + message->informativeText();
                savePicture(QString::number(texts.size()));

                for (QAbstractButton* button : message->buttons()) {
                    if (clicks.contains(button->text().remove('&'))) {
                        button->click();
                        return;
                    }
                }

                message->reject();
            } else if (modal->findChild<QProgressBar*>() != nullptr) {
                savePicture("progress");
            }
        });

        responder.start();
        action();
        responder.stop();

        return texts;
    }

    static void OldSavesAreConvertedOnRequest(const QString& output) {
        if (!output.isEmpty())
            ASSERT_TRUE(QDir().mkpath(output));

        PresetFixture fixture("OldSaves");
        const fs::path models = WriteOldSaves(fixture, "Old");
        const fs::path stats = models / "Old" / "segments" / "v1.00_stage" / "checkpoints" / "1000" / "RUNNING_STATS.json";
        const std::string originalStats = ReadBytes(stats);
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        const auto newBuild = [&] { window->OnNewBuildClicked(); };

        // Declined: nothing is converted and the build isn't created.
        QStringList prompts = AnswerPrompts(newBuild, {"Not Now"}, "Next", output, "old-saves-declined");
        ASSERT_EQ(prompts.size(), 1);
        ASSERT_TRUE(prompts[0].contains(QString::fromStdString(fixture.agentA) + "'s saves are from an older RocketForge"));
        ASSERT_FALSE(fs::exists(models / "Next"));
        ASSERT_TRUE(ForgeGUI::HasOldSaves(fixture.agentA));
        ASSERT_EQ(ReadBytes(stats), originalStats);

        // The offer for a shown agent isn't repeated once it was answered.
        const auto offer = [&] {
            window->ScheduleSaveConversionOffer();
            QApplication::processEvents();
        };
        ASSERT_EQ(AnswerPrompts(offer, {"Not Now"}, {}, {}, {}).size(), 0);

        // A trainer that holds the build stops the conversion before it changes anything.
        {
            const TrainingBuildLock trainer(models / "Old");
            prompts = AnswerPrompts(newBuild, {"Convert Saves", "OK"}, "Next", output, "old-saves-locked");
            ASSERT_EQ(prompts.size(), 2);
            ASSERT_TRUE(prompts[1].contains("build Old is in use by a running trainer"));
            ASSERT_TRUE(ForgeGUI::HasOldSaves(fixture.agentA));
            ASSERT_EQ(ReadBytes(stats), originalStats);
        }

        // Accepted: the saves are converted, the report names the backup, and the action the user started goes on.
        prompts = AnswerPrompts(newBuild, {"Convert Saves", "OK"}, "Next", output, "old-saves-converted");
        ASSERT_EQ(prompts.size(), 2);
        ASSERT_TRUE(prompts[1].contains("Models.backup-"));
        ASSERT_TRUE(prompts[1].contains("now only in the backup: 1"));
        ASSERT_FALSE(ForgeGUI::HasOldSaves(fixture.agentA));
        ASSERT_TRUE(ReadBytes(stats) != originalStats);
        ASSERT_TRUE(fs::exists(models / "Next" / BuildStorage::BUILD_FILE_NAME));
        ASSERT_EQ(window->CurrentBuildName(), QString("Next"));

        ASSERT_EQ(AnswerPrompts(newBuild, {}, "Third", {}, {}).size(), 0);
        ASSERT_TRUE(fs::exists(models / "Third" / BuildStorage::BUILD_FILE_NAME));

        std::cout << "Old-save conversion checks passed.\n";
    }

    /** Showing an agent makes the offer by itself, once; actions that would write to the old saves ask again. */
    static void ShowingAnAgentOffersTheConversionOnce() {
        PresetFixture fixture("OldSavesShown");
        WriteOldSaves(fixture, "Old");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        const auto offer = [&] {
            window->ScheduleSaveConversionOffer();
            QApplication::processEvents();
        };

        ASSERT_EQ(AnswerPrompts(offer, {"Not Now"}, {}, {}, {}).size(), 1);
        ASSERT_EQ(AnswerPrompts(offer, {"Not Now"}, {}, {}, {}).size(), 0);

        // Rename Build would write to the old saves, so it asks again and stops.
        window->RefreshBuildCombo("Old");
        ASSERT_EQ(AnswerPrompts([&] { window->OnRenameBuildClicked(); }, {"Not Now"}, "Renamed", {}, {}).size(), 1);
        ASSERT_EQ(window->CurrentBuildName(), QString("Old"));

        // An import into another agent leaves the shown one alone.
        ASSERT_TRUE(window->m_fileManagementWidget->m_prepareSaves(QString::fromStdString(fixture.agentB)));
        ASSERT_TRUE(ForgeGUI::HasOldSaves(fixture.agentA));

        // A sync may still be delivering old files, so the conversion waits for it.
        window->m_remoteSyncActive = true;
        const auto import = [&] { ASSERT_FALSE(window->m_fileManagementWidget->m_prepareSaves(window->m_currentAgent)); };
        const QStringList prompts = AnswerPrompts(import, {"OK"}, {}, {}, {});
        ASSERT_EQ(prompts.size(), 1);
        ASSERT_TRUE(prompts[0].contains("Wait for the sync to finish"));
        window->m_remoteSyncActive = false;

        std::cout << "Save conversion offer checks passed.\n";
    }

    /** A new agent has no Models folder yet, and its source files beside that path aren't old saves. */
    static void ANewAgentIsNotAskedAboutOldSaves() {
        PresetFixture fixture("NoSaves");
        const fs::path agentFolder = fs::path(fixture.directory.path().toStdString()) / fixture.agentA;
        fs::remove_all(agentFolder / "Models");
        std::ofstream(agentFolder / "CMakeLists.txt") << "source";
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        fs::remove_all(agentFolder / "Models");

        ASSERT_FALSE(ForgeGUI::HasOldSaves(fixture.agentA));
        ASSERT_EQ(AnswerPrompts([&] { window->OnNewBuildClicked(); }, {}, "First", {}, {}).size(), 0);
        ASSERT_TRUE(fs::exists(agentFolder / "Models" / "First" / BuildStorage::BUILD_FILE_NAME));

        std::cout << "New agent checks passed.\n";
    }

    static void StartingTrainingAsksAboutOldSavesFirst() {
        PresetFixture fixture("OldSavesStart");
        const fs::path models = WriteOldSaves(fixture, "Old");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        window->RefreshBuildCombo("Old");
        ASSERT_EQ(window->CurrentBuildName(), QString("Old"));

        bool dispatched = false;
        window->m_dispatchRun = [&](const ForgeSettings&, const QString&) { return dispatched = true; };

        // The offer when an agent is shown, and Start's own, must not both appear for one click.
        const QStringList prompts = AnswerPrompts(
            [&] {
                window->ScheduleSaveConversionOffer();
                window->OnStartTrainingClicked();
                QApplication::processEvents();
            },
            {"Not Now"},
            {},
            {},
            {}
        );

        ASSERT_EQ(prompts.size(), 1);
        ASSERT_FALSE(dispatched);
        ASSERT_FALSE(window->m_trainingActive);
        ASSERT_FALSE(fs::exists(models / RocketForge::SAVE_FORMAT_FILE_NAME));

        std::cout << "Start with old saves checks passed.\n";
    }

    static void SavesFromANewerBuildAreRefused() {
        PresetFixture fixture("NewerSaves");
        const fs::path models = WriteOldSaves(fixture, "Old");
        const int newerRelease = RocketForge::SAVE_FORMAT_VERSION.release + 1;
        std::ofstream(models / RocketForge::SAVE_FORMAT_FILE_NAME) << R"({"save_format": )" << newerRelease << "}";
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);

        const QStringList prompts = AnswerPrompts([&] { window->OnNewBuildClicked(); }, {"OK"}, "Next", {}, {});

        ASSERT_EQ(prompts.size(), 1);
        ASSERT_TRUE(prompts[0].contains("written by a newer build"));
        ASSERT_FALSE(fs::exists(models / "Next"));

        std::cout << "Newer save checks passed.\n";
    }

    /** A build that can't be created for another reason is reported in a warning instead of ending the program. */
    static void NewBuildReportsWhyItFailed() {
        PresetFixture fixture("NewBuildFails");
        const fs::path models = fs::path(fixture.directory.path().toStdString()) / fixture.agentA / "Models";
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        std::ofstream(models / "Next") << "a file where the build's folder goes";

        const QStringList prompts = AnswerPrompts([&] { window->OnNewBuildClicked(); }, {"OK"}, "Next", {}, {});

        ASSERT_EQ(prompts.size(), 1);
        ASSERT_TRUE(window->CurrentBuildName() != "Next");

        std::cout << "Failed new build checks passed.\n";
    }

    static void QueueStartFreshRoundTripsThroughStages() {
        std::vector<StageSettings> stages = PresetFixture::MakeQueue("", {1, 2, 3}).stages;
        stages[2].startsNewChain = true;

        TrainingQueueWidget queue;
        queue.SetStages(stages);
        TrainingStageRowWidget* second = queue.m_rows[1];
        ASSERT_TRUE(queue.m_rows[2]->m_startsNewChainCheck->isChecked());
        ASSERT_FALSE(second->m_startsNewChainCheck->isChecked());
        ASSERT_TRUE(second->m_bootstrapGroup->isHidden());

        second->m_startsNewChainCheck->setChecked(true);
        ASSERT_TRUE(queue.Stages()[1].startsNewChain);
        ASSERT_FALSE(second->m_bootstrapGroup->isHidden());
        ASSERT_TRUE(second->m_bootstrapLatestRadio->isHidden());

        second->m_bootstrapLoadRadio->setChecked(true);
        ASSERT_TRUE(queue.Stages()[1].bootstrap.mode == BootstrapConfig::Mode::LoadFromOtherStage);

        second->m_startsNewChainCheck->setChecked(false);
        ASSERT_FALSE(queue.Stages()[1].startsNewChain);
        ASSERT_TRUE(queue.Stages()[1].bootstrap.mode == BootstrapConfig::Mode::New);
        ASSERT_TRUE(queue.Stages()[2].startsNewChain);
        ASSERT_TRUE(second->m_bootstrapGroup->isHidden());

        std::cout << "Start-fresh toggle checks passed.\n";
    }

    static void QueueSetupFollowsTheCheckpointThatWillRun(const QString& output) {
        const PresetFixture fixture("QueueSetup");
        ForgeSettings settings = PresetFixture::MakeQueue(fixture.agentA, {1, 2});
        settings.buildName = "Main";
        BuildStorage storage(fs::path(fixture.directory.path().toStdString()) / fixture.agentA / "Models", settings.buildName);
        StageSettings& first = settings.stages.front();
        first.bootstrap.mode = BootstrapConfig::Mode::New;
        first.versionIncrement = VersionIncrement::Minor;
        first.createdSegmentId = "v1.00";

        TrainingSegmentMetadata previous;
        previous.segmentId = first.createdSegmentId;
        previous.stageName = first.stageName;
        previous.folderName = storage.MakeSegmentFolderName(previous.segmentId, previous.stageName);
        storage.SaveSegment(previous);
        RocketForgeTests::MakeCheckpointFolder(
            storage.SegmentCheckpointsRoot(previous.folderName) / std::to_string(first.targetTotalTimesteps)
        );

        const auto stage = CreateTrainingStage(settings.agentName, first.stageName, settings.globals, first);
        ASSERT_TRUE(stage && stage->agent);
        const int currentDelay = stage->agent->actionDelay;
        auto saved = RocketForge::MakeTrainingSetupSnapshot(stage.get(), previous.segmentId);
        ASSERT_TRUE(saved.agentSetup.has_value());
        saved.agentSetup->actionDelay = currentDelay == 0 ? 7 : 0;
        const fs::path setupPath = storage.SegmentRoot(previous.folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME;
        std::string error;
        ASSERT_TRUE(RocketForge::JsonSaveToFile(saved, setupPath, &error));

        // Exercise the actual dialog choice and the overrides passed on to the trainer.
        if (!output.isEmpty())
            ASSERT_TRUE(QDir().mkpath(output));

        int prompts = 0;
        bool rendered = false;
        QTimer responder;
        QObject::connect(&responder, &QTimer::timeout, [&] {
            auto* dialog = qobject_cast<QDialog*>(QApplication::activeModalWidget());
            if (!dialog)
                return;

            for (auto* button : dialog->findChildren<QPushButton*>()) {
                if (button->text() == "Use Saved Agent Setup") {
                    ++prompts;
                    if (!output.isEmpty())
                        rendered = dialog->grab().save(output + "/agent-setup-changed.png");
                    button->click();
                    return;
                }
            }

            dialog->reject();
        });
        responder.start();
        ASSERT_TRUE(ForgeGUI::ResolveAgentSetupOverridesForContinuation(nullptr, settings));
        ASSERT_EQ(prompts, 0);
        ASSERT_EQ(first.createdSegmentId, previous.segmentId);
        ASSERT_FALSE(settings.stages[1].agentSetupOverride.has_value());
        ResolveTrainingSimulation(settings);

        for (const StageSettings& entry : settings.stages) {
            const auto training = CreateTrainingStage(settings.agentName, entry.stageName, settings.globals, entry);
            ASSERT_TRUE(training && training->agent);
            ASSERT_EQ(training->agent->actionDelay, currentDelay);
        }

        // Branching from a real checkpoint asks about the parent only, since the child will use the new branch.
        first.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
        first.bootstrap.selectedExistingVersionId = previous.segmentId;
        ASSERT_TRUE(ForgeGUI::ResolveAgentSetupOverridesForContinuation(nullptr, settings));
        ASSERT_EQ(prompts, 1);
        ASSERT_TRUE(first.agentSetupOverride.has_value());
        ASSERT_EQ(first.agentSetupOverride->actionDelay, saved.agentSetup->actionDelay);
        ASSERT_TRUE(settings.stages[1].agentSetupOverride.has_value());
        ASSERT_EQ(settings.stages[1].agentSetupOverride->actionDelay, saved.agentSetup->actionDelay);
        ASSERT_TRUE(settings.stages[1].preserveRestoredAgentSetup);

        // Selecting a completed segment skips its row but makes its checkpoint the next row's real source.
        first.createdSegmentId.clear();
        first.versionIncrement = VersionIncrement::None;
        ASSERT_TRUE(ForgeGUI::ResolveAgentSetupOverridesForContinuation(nullptr, settings));
        ASSERT_EQ(prompts, 2);

        // A row that continues the segment answers for the row after it, which starts from the same segment.
        ForgeSettings continuing = settings;
        continuing.stages[0].targetTotalTimesteps = 5 * OneMillion;
        continuing.stages[1].targetTotalTimesteps = 6 * OneMillion;
        ASSERT_TRUE(ForgeGUI::ResolveAgentSetupOverridesForContinuation(nullptr, continuing));
        responder.stop();
        ASSERT_EQ(prompts, 3);
        ASSERT_TRUE(continuing.stages[0].agentSetupOverride.has_value());
        ASSERT_TRUE(continuing.stages[1].agentSetupOverride.has_value());
        ASSERT_EQ(continuing.stages[1].agentSetupOverride->actionDelay, saved.agentSetup->actionDelay);
        ASSERT_TRUE(continuing.stages[1].preserveRestoredAgentSetup);
        ASSERT_TRUE(output.isEmpty() || rendered);
        ResolveTrainingSimulation(settings);
        ASSERT_TRUE(settings.stages[1].agentSetupOverride.has_value());
        ASSERT_EQ(settings.stages[1].agentSetupOverride->actionDelay, saved.agentSetup->actionDelay);
    }

    static StageParameterOverride MakeOverride(
        StageParameterOverrideKind kind,
        const std::string& group,
        const std::string& name,
        const std::string& value
    ) {
        StageParameterOverride override;
        override.kind = kind;
        override.group = group;
        override.name = name;
        override.value = value;
        return override;
    }

    static StageParameterOverride EnvironmentOverride(const std::string& name, const std::string& value) {
        return MakeOverride(StageParameterOverrideKind::Hyperparameter, "Environment", name, value);
    }

    static void PickData(QComboBox* combo, const QString& data) {
        const int index = combo->findData(data);
        ASSERT_TRUE(index >= 0);
        combo->setCurrentIndex(index);
    }

    static void QueueOverridesSurviveTheEditor() {
        PresetFixture fixture("QueueOverrides");
        ForgeSettings settings = PresetFixture::MakeQueue(fixture.agentA, {3, 7});
        settings.stages[0].parameterOverrides = {
            EnvironmentOverride("Team Sizes", "1v1"),
            MakeOverride(StageParameterOverrideKind::RewardWeight, "", "Reward From Elsewhere", "2"),
            MakeOverride(StageParameterOverrideKind::Hyperparameter, "Training", "Epochs", "4"),
        };
        PresetFixture::Save(fixture.agentA, "p", settings);

        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        SelectPresetInPicker(*window, "p");
        window->ui->metricsCheck->setChecked(!window->ui->metricsCheck->isChecked());
        window->FlushPendingSettingsSave();

        const ForgeSettingsLoadResult saved = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, "p"));
        ASSERT_TRUE(saved.ok);
        ASSERT_TRUE(saved.value.stages[0].parameterOverrides == settings.stages[0].parameterOverrides);
        ASSERT_TRUE(saved.value.stages[1].parameterOverrides.empty());

        std::cout << "Queue override save checks passed.\n";
    }

    static void TrainOnPickersWriteOnlyWhatIsPicked() {
        PresetFixture fixture("TrainOn");
        TrainingStageRowWidget row;
        row.SetAgentName(QString::fromStdString(fixture.agentA));
        row.FromStageSettings(PresetFixture::MakeQueue(fixture.agentA, {3}).stages.front());
        row.m_expandButton->setChecked(true);
        row.OnExpandToggled();
        row.show();
        QApplication::processEvents();

        TrainOnGroup& group = *row.m_trainOnGroup;
        ASSERT_TRUE(row.ToStageSettings().parameterOverrides.empty());
        ASSERT_TRUE(row.m_overridesTag->isHidden());
        ASSERT_TRUE(group.m_teamSizesCombo->itemText(0).startsWith("Stage default ("));
        ASSERT_EQ(group.m_gameModeCombo->itemText(0), QString("Stage default (Soccar)"));

        int changes = 0;
        QObject::connect(&row, &TrainingStageRowWidget::changed, [&] { ++changes; });

        // Only the team sizes are written: a different Max Team Size would change the network's setup.
        PickData(group.m_teamSizesCombo, "1v1");
        ASSERT_EQ(changes, 1);
        ASSERT_TRUE(row.ToStageSettings().parameterOverrides == std::vector{EnvironmentOverride("Team Sizes", "1v1")});
        ASSERT_EQ(row.m_overridesTag->text(), QString("1v1"));
        ASSERT_FALSE(row.m_overridesTag->isHidden());

        PickData(group.m_gameModeCombo, "Hoops");
        ASSERT_EQ(group.Summary(), QString::fromUtf8("Hoops \xc2\xb7 1v1"));
        PickData(group.m_gameModeCombo, "");

        group.m_teamSizesCombo->setCurrentIndex(group.m_teamSizesCombo->count() - 1);
        ASSERT_FALSE(group.m_customTeamSizesEdit->isHidden());
        ASSERT_EQ(group.m_customTeamSizesEdit->text(), QString("1v1"));
        group.m_customTeamSizesEdit->setText("1v1 x1, 2v2 x0.5");
        ASSERT_TRUE(group.m_teamSizesErrorLabel->isHidden());
        emit group.m_customTeamSizesEdit->editingFinished();
        ASSERT_TRUE(row.ToStageSettings().parameterOverrides == std::vector{EnvironmentOverride("Team Sizes", "1v1 x1, 2v2 x0.5")});

        group.m_customTeamSizesEdit->setText("4v4");
        ASSERT_TRUE(group.m_teamSizesErrorLabel->text().contains("Max Team Size of 3"));
        group.m_customTeamSizesEdit->setText("many");
        ASSERT_FALSE(group.m_teamSizesErrorLabel->isHidden());

        // Clearing the mix goes back to the stage default.
        group.m_customTeamSizesEdit->clear();
        emit group.m_customTeamSizesEdit->editingFinished();
        ASSERT_EQ(group.m_teamSizesCombo->currentIndex(), 0);
        ASSERT_TRUE(row.ToStageSettings().parameterOverrides.empty());
        ASSERT_TRUE(row.m_overridesTag->isHidden());

        std::cout << "Train On picker checks passed.\n";
    }

    static void TrainOnEditorKeepsThePickersApart() {
        PresetFixture fixture("TrainOnMore");
        StageSettings stage = PresetFixture::MakeQueue(fixture.agentA, {3}).stages.front();
        stage.parameterOverrides = {EnvironmentOverride("Team Sizes", "2v2")};

        TrainingStageRowWidget row;
        row.SetAgentName(QString::fromStdString(fixture.agentA));
        row.FromStageSettings(stage);
        TrainOnGroup& group = *row.m_trainOnGroup;
        ASSERT_TRUE(group.m_editor == nullptr);
        group.m_otherOverridesButton->setChecked(true);
        ParamTestOverrideEditor* editor = group.m_editor;
        ASSERT_TRUE(editor != nullptr);
        ASSERT_TRUE(editor->Overrides().empty());

        editor->m_kindCombo->setCurrentIndex(1);
        ASSERT_FALSE(editor->SelectChoice("Environment", "Team Sizes"));
        ASSERT_FALSE(editor->SelectChoice("Environment", "Game Mode"));
        ASSERT_TRUE(editor->SelectChoice("Training", "Epochs"));
        editor->m_valueEdit->setText("4");
        editor->m_addButton->click();

        const auto epochs = MakeOverride(StageParameterOverrideKind::Hyperparameter, "Training", "Epochs", "4");
        ASSERT_TRUE(row.ToStageSettings().parameterOverrides == (std::vector{EnvironmentOverride("Team Sizes", "2v2"), epochs}));
        ASSERT_EQ(group.Summary(), QString::fromUtf8("2v2 \xc2\xb7 1 override"));
        ASSERT_EQ(group.m_otherOverridesButton->text(), QString("More overrides (1)"));

        row.SetReadOnly(true);
        ASSERT_FALSE(group.m_teamSizesCombo->isEnabled());
        ASSERT_FALSE(group.m_gameModeCombo->isEnabled());
        ASSERT_FALSE(editor->isEnabled());
        ASSERT_TRUE(group.m_otherOverridesButton->isEnabled());

        // Repeated entries written by hand: the last one takes effect, and picking the default removes them all.
        row.SetReadOnly(false);
        StageSettings repeated = row.ToStageSettings();
        repeated.parameterOverrides = {EnvironmentOverride("Team Sizes", "1v1"), EnvironmentOverride("Team Sizes", "2v2")};
        row.FromStageSettings(repeated);
        ASSERT_EQ(group.Summary(), QString("2v2"));
        group.m_teamSizesCombo->setCurrentIndex(0);
        ASSERT_TRUE(row.ToStageSettings().parameterOverrides.empty());

        std::cout << "Train On editor checks passed.\n";
    }

    /** A one-row queue whose segment v1.00 was trained with trainedOverrides and saved a checkpoint at savedSteps. */
    static ForgeSettings SaveTrainedRow(
        const PresetFixture& fixture,
        const std::vector<StageParameterOverride>& trainedOverrides,
        uint64_t targetInMillions,
        uint64_t savedSteps
    ) {
        ForgeSettings settings = PresetFixture::MakeQueue(fixture.agentA, {targetInMillions});
        settings.buildName = "Main";
        BuildStorage storage(fs::path(fixture.directory.path().toStdString()) / fixture.agentA / "Models", settings.buildName);
        StageSettings& row = settings.stages.front();
        row.parameterOverrides = trainedOverrides;

        TrainingSegmentMetadata segment;
        segment.segmentId = "v1.00";
        segment.stageName = row.stageName;
        segment.folderName = storage.MakeSegmentFolderName(segment.segmentId, segment.stageName);

        const auto stage = CreateTrainingStage(settings.agentName, row.stageName, settings.globals, row);
        const auto snapshot = RocketForge::MakeTrainingSetupSnapshot(stage.get(), segment.segmentId);
        segment.setupHash = BuildStorage::MakeSetupHash(snapshot);
        storage.SaveSegment(segment);
        RocketForgeTests::MakeCheckpointFolder(storage.SegmentCheckpointsRoot(segment.folderName) / std::to_string(savedSteps));

        std::string error;
        const fs::path setupPath = storage.SegmentRoot(segment.folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME;
        ASSERT_TRUE(RocketForge::JsonSaveToFile(snapshot, setupPath, &error));

        SaveRequestedSetup(row);
        row.createdSegmentId = segment.segmentId;
        FlipBootstrapToContinueExisting(row, segment.segmentId);
        return settings;
    }

    static void EditedFinishedRowAsksBeforeSkipping(const QString& output) {
        if (!output.isEmpty())
            ASSERT_TRUE(QDir().mkpath(output));

        PresetFixture fixture("FinishedRow");
        const ForgeSettings trained = SaveTrainedRow(fixture, {}, 1, OneMillion);
        bool proceeds = false;

        const auto answer = [&](ForgeSettings& settings, const QString& button) {
            return AnswerPrompts(
                [&] { proceeds = ForgeGUI::ConfirmChangedFinishedSegments(nullptr, settings); },
                {button},
                {},
                output,
                "finished-changed"
            );
        };

        ForgeSettings unchanged = trained;
        ASSERT_EQ(answer(unchanged, "Train Again").size(), 0);
        ASSERT_TRUE(proceeds);

        ForgeSettings edited = trained;
        edited.stages[0].parameterOverrides = {EnvironmentOverride("Team Sizes", "1v1")};

        ForgeSettings kept = edited;
        const QStringList prompts = answer(kept, "Keep Finished");
        ASSERT_EQ(prompts.size(), 1);
        ASSERT_TRUE(prompts[0].contains("v1.00"));
        ASSERT_TRUE(prompts[0].contains("Team Sizes"));
        ASSERT_TRUE(proceeds);
        ASSERT_EQ(kept.stages[0].createdSegmentId, std::string("v1.00"));

        ForgeSettings cancelled = edited;
        answer(cancelled, "Cancel");
        ASSERT_FALSE(proceeds);
        ASSERT_EQ(cancelled.stages[0].createdSegmentId, std::string("v1.00"));

        ForgeSettings again = edited;
        answer(again, "Train Again");
        ASSERT_TRUE(proceeds);
        ASSERT_TRUE(again.stages[0].createdSegmentId.empty());
        const BuildStorage storage(fs::path(fixture.directory.path().toStdString()) / fixture.agentA / "Models", "Main");
        ASSERT_TRUE(ResolveQueueCheckpoints(again, storage)[0].kind == ActionKind::StartNew);

        // A row that continued a finished segment has no earlier point to train from.
        ForgeSettings stuck = edited;
        stuck.stages[0].requestedSetup->bootstrap = stuck.stages[0].bootstrap;
        stuck.stages[0].requestedSetup->versionIncrement = VersionIncrement::None;
        ASSERT_EQ(answer(stuck, "Train Again").size(), 2);
        ASSERT_FALSE(proceeds);
        ASSERT_EQ(stuck.stages[0].createdSegmentId, std::string("v1.00"));

        // So does one that would branch a new segment from a start already past its target.
        stuck = edited;
        stuck.stages[0].requestedSetup->bootstrap = stuck.stages[0].bootstrap;
        stuck.stages[0].requestedSetup->versionIncrement = VersionIncrement::Minor;
        ASSERT_EQ(answer(stuck, "Train Again").size(), 2);
        ASSERT_FALSE(proceeds);

        std::cout << "Finished row prompt checks passed.\n";
    }

    static void EditedPartialRowCanStartANewSegment(const QString& output) {
        PresetFixture fixture("PartialRow");
        ForgeSettings edited = SaveTrainedRow(fixture, {}, 3, OneMillion);
        edited.stages[0].parameterOverrides = {EnvironmentOverride("Team Sizes", "1v1")};
        bool proceeds = false;

        const auto answer = [&](ForgeSettings& settings, const QString& button) {
            return AnswerPrompts(
                [&] { proceeds = ForgeGUI::ConfirmContinueSegmentMetadataOverwrite(nullptr, settings); },
                {button},
                {},
                output,
                "setup-changed"
            );
        };

        ForgeSettings branched = edited;
        ASSERT_EQ(answer(branched, "Start New Segment").size(), 1);
        ASSERT_TRUE(proceeds);
        ASSERT_FALSE(branched.stages[0].allowSegmentSetupMismatch);
        ASSERT_TRUE(branched.stages[0].setupChangesConfirmed);

        ForgeSettings overwritten = edited;
        answer(overwritten, "Overwrite");
        ASSERT_TRUE(proceeds);
        ASSERT_TRUE(overwritten.stages[0].allowSegmentSetupMismatch);
        ASSERT_TRUE(overwritten.stages[0].setupChangesConfirmed);

        ForgeSettings cancelled = edited;
        answer(cancelled, "Cancel");
        ASSERT_FALSE(proceeds);
        ASSERT_FALSE(cancelled.stages[0].setupChangesConfirmed);

        std::cout << "Partly trained row prompt checks passed.\n";
    }

    static void DeliberateOverridesSkipTheAgentSetupPrompt() {
        PresetFixture fixture("ModeOverride");
        const std::vector<StageParameterOverride> hoops = {EnvironmentOverride("Game Mode", "Hoops")};

        // Counts "Agent Setup Changed" dialogs, cancelling each.
        const auto promptsFor = [](ForgeSettings& settings, bool expectProceed) {
            int prompts = 0;
            QTimer responder;
            QObject::connect(&responder, &QTimer::timeout, [&] {
                if (auto* dialog = qobject_cast<QDialog*>(QApplication::activeModalWidget())) {
                    ++prompts;
                    dialog->reject();
                }
            });
            responder.start();
            const bool proceeds = ForgeGUI::ResolveAgentSetupOverridesForContinuation(nullptr, settings);
            responder.stop();
            ASSERT_EQ(proceeds, expectProceed);
            return prompts;
        };

        ForgeSettings toHoops = SaveTrainedRow(fixture, {}, 3, OneMillion);
        toHoops.stages[0].parameterOverrides = hoops;
        ASSERT_EQ(promptsFor(toHoops, true), 0);
        const auto stage = CreateTrainingStage(toHoops.agentName, toHoops.stages[0].stageName, toHoops.globals, toHoops.stages[0]);
        ASSERT_TRUE(stage->agent->gameMode == RocketSim::GameMode::HOOPS);

        // Going back to the stage default is as deliberate as picking the mode was.
        ForgeSettings fromHoops = SaveTrainedRow(fixture, hoops, 3, OneMillion);
        fromHoops.stages[0].parameterOverrides.clear();
        ASSERT_EQ(promptsFor(fromHoops, true), 0);

        // A difference no override explains still asks.
        const BuildStorage storage(fs::path(fixture.directory.path().toStdString()) / fixture.agentA / "Models", "Main");
        const auto segment = storage.LoadSegmentById("v1.00");
        ASSERT_TRUE(segment.has_value());
        const fs::path setupPath = storage.SegmentRoot(segment->folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME;
        auto saved = RocketForge::LoadTrainingSetupSnapshot(setupPath);
        ASSERT_TRUE(saved && saved->agentSetup);
        ++saved->agentSetup->actionDelay;
        std::string error;
        ASSERT_TRUE(RocketForge::JsonSaveToFile(*saved, setupPath, &error));
        toHoops.stages[0].agentSetupOverride.reset();
        ASSERT_EQ(promptsFor(toHoops, false), 1);

        std::cout << "Deliberate override prompt checks passed.\n";
    }

    static void QueueStaticOpponentsBoxFollowsTheStage() {
        class StaticOnStage : public RocketForge::TrainingStage {
        public:
            explicit StaticOnStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {
                learnerConfig.opponents.trainAgainstStaticOpponents = true;
                learnerConfig.training.warmStart.iterations = 5;
            }
        };

        const PresetFixture fixture("StaticOpponents");
        const std::string onStage = "dashboard-static-on";
        const std::string offStage = "dashboard-static-off";
        RocketForge::StageRegistry::RegisterOrReplace(
            onStage,
            [](std::unique_ptr<Agent> agent) { return RocketForge::TrainingStage::Create<StaticOnStage>(std::move(agent)); },
            RocketForge::StageCompatInfo{}
        );
        RocketForge::StageRegistry::RegisterOrReplace(
            offStage,
            [](std::unique_ptr<Agent> agent) { return RocketForge::TrainingStage::Create<RocketForge::TrainingStage>(std::move(agent)); },
            RocketForge::StageCompatInfo{}
        );

        StageSettings saved;
        saved.stageName = onStage;
        saved.staticOpponentsEnabled = false;
        StageSettings unset;
        unset.stageName = onStage;

        TrainingQueueWidget queue;
        queue.SetAgentName(QString::fromStdString(fixture.agentA));
        queue.SetStages({saved, unset});
        ASSERT_FALSE(queue.m_rows[0]->m_staticOpponentsCheck->isChecked());
        ASSERT_TRUE(queue.m_rows[1]->m_staticOpponentsCheck->isChecked());
        ASSERT_TRUE(queue.Stages()[0].staticOpponentsEnabled == std::optional<bool>(false));
        ASSERT_FALSE(queue.Stages()[1].staticOpponentsEnabled.has_value());

        // A new row starts from the stage it opens on, and follows later stage changes until set by hand.
        queue.OnAddStageClicked();
        TrainingStageRowWidget* added = queue.m_rows.last();
        added->m_stageNameCombo->setCurrentText(QString::fromStdString(onStage));
        ASSERT_TRUE(added->m_staticOpponentsCheck->isChecked());
        added->m_stageNameCombo->setCurrentText(QString::fromStdString(offStage));
        ASSERT_FALSE(added->m_staticOpponentsCheck->isChecked());
        added->m_stageNameCombo->setCurrentText(QString::fromStdString(onStage));
        ASSERT_TRUE(added->m_staticOpponentsCheck->isChecked());

        added->m_staticOpponentsCheck->click();
        ASSERT_FALSE(added->m_staticOpponentsCheck->isChecked());
        ASSERT_TRUE(added->ToStageSettings().staticOpponentsEnabled == std::optional<bool>(false));
        added->m_stageNameCombo->setCurrentText(QString::fromStdString(offStage));
        ASSERT_FALSE(added->m_staticOpponentsCheck->isChecked());
        added->m_staticOpponentsCheck->click();
        added->m_stageNameCombo->setCurrentText(QString::fromStdString(onStage));
        ASSERT_TRUE(added->m_staticOpponentsCheck->isChecked());

        // The warm start follows the stage the same way.
        ASSERT_TRUE(added->m_warmStartIterSpin->value() == 5);
        ASSERT_FALSE(added->ToStageSettings().warmStartIterations.has_value());
        added->m_warmStartIterSpin->setValue(9);
        added->m_stageNameCombo->setCurrentText(QString::fromStdString(offStage));
        ASSERT_FALSE(added->ToStageSettings().warmStartPolicy.has_value());
        ASSERT_TRUE(added->ToStageSettings().warmStartIterations == std::optional<int>(9));
        added->m_warmStartCheck->click();
        ASSERT_TRUE(added->ToStageSettings().warmStartPolicy == std::optional<bool>(false));

        // 0 iterations is a valid setting, so the row must not raise it.
        StageSettings noWarmStart;
        noWarmStart.stageName = onStage;
        noWarmStart.warmStartIterations = 0;
        added->FromStageSettings(noWarmStart);
        ASSERT_TRUE(added->ToStageSettings().warmStartIterations == std::optional<int>(0));

        StageSettings unknown;
        unknown.stageName = "dashboard-no-such-stage";
        TrainingStageRowWidget row;
        row.SetAgentName(QString::fromStdString(fixture.agentA));
        row.FromStageSettings(unknown);
        ASSERT_FALSE(row.m_staticOpponentsCheck->isChecked());

        std::cout << "Static opponents box checks passed.\n";
    }

    static void QueueFirstRowHasNoStartFresh() {
        std::vector<StageSettings> stages = PresetFixture::MakeQueue("", {1, 2}).stages;
        stages[0].startsNewChain = true;

        TrainingQueueWidget queue;
        queue.SetStages(stages);
        ASSERT_FALSE(queue.Stages()[0].startsNewChain);
        ASSERT_TRUE(queue.m_rows[0]->m_startsNewChainCheck->isHidden());
        ASSERT_FALSE(queue.m_rows[0]->m_bootstrapLatestRadio->isHidden());
        ASSERT_FALSE(queue.m_rows[1]->m_startsNewChainCheck->isHidden());

        std::cout << "First-row start-fresh checks passed.\n";
    }

    static void QueueAddTransferInsertsInSlotOne() {
        std::vector<StageSettings> stages = PresetFixture::MakeQueue("", {100, 200}).stages;

        TrainingQueueWidget queue;
        queue.SetAgentName("example-agent");
        queue.SetStages(stages);
        ASSERT_FALSE(queue.m_addTransferButton->isHidden());
        ASSERT_EQ(queue.m_addTransferButton->text(), QString("+ Add Transfer Segment"));
        queue.m_addTransferButton->click();

        const std::vector<StageSettings> saved = queue.Stages();
        ASSERT_EQ(saved.size(), size_t(3));
        ASSERT_TRUE(queue.m_rows[0]->IsTransfer());
        ASSERT_EQ(saved[0].targetTotalTimesteps, ForgeGUI::DefaultTransferTarget());
        ASSERT_EQ(saved[0].stageName, stages[0].stageName);
        ASSERT_EQ(saved[0].transfer->teacherAgent, std::string("example-agent"));
        ASSERT_FALSE(queue.m_rows[1]->IsTransfer());
        ASSERT_EQ(saved[1].targetTotalTimesteps, stages[0].targetTotalTimesteps);
        ASSERT_EQ(saved[2].targetTotalTimesteps, stages[1].targetTotalTimesteps);
        ASSERT_FALSE(saved[1].startsNewChain);
        ASSERT_TRUE(queue.m_addTransferButton->isHidden());

        std::cout << "Add-transfer checks passed.\n";
    }

    static void QueueTransferRowCannotMove() {
        TrainingQueueWidget queue;
        queue.SetStages(PresetFixture::MakeQueue("", {100, 200}).stages);
        queue.m_addTransferButton->click();
        const std::vector<StageSettings> before = queue.Stages();

        ASSERT_TRUE(queue.m_rows[0]->m_upButton->isHidden());
        ASSERT_TRUE(queue.m_rows[0]->m_downButton->isHidden());

        emit queue.m_rows[1]->moveUpRequested();
        emit queue.m_rows[0]->moveDownRequested();

        const std::vector<StageSettings> after = queue.Stages();
        ASSERT_EQ(after.size(), before.size());
        ASSERT_TRUE(queue.m_rows[0]->IsTransfer());
        for (size_t i = 0; i < before.size(); ++i)
            ASSERT_EQ(after[i].targetTotalTimesteps, before[i].targetTotalTimesteps);

        std::cout << "Transfer row move checks passed.\n";
    }

    static void QueueDeletingTransferRowRestoresFirstRow() {
        TrainingQueueWidget queue;
        queue.SetStages(PresetFixture::MakeQueue("", {100, 200}).stages);
        queue.m_addTransferButton->click();
        ASSERT_TRUE(queue.m_addTransferButton->isHidden());

        emit queue.m_rows[0]->deleteRequested();

        ASSERT_EQ(queue.m_rows.size(), 2);
        ASSERT_FALSE(queue.m_addTransferButton->isHidden());
        ASSERT_FALSE(queue.m_rows[0]->IsTransfer());
        ASSERT_EQ(queue.Stages()[0].targetTotalTimesteps, uint64_t(100) * OneMillion);
        ASSERT_TRUE(queue.m_rows[0]->IsChainStart());
        ASSERT_FALSE(queue.m_rows[0]->m_bootstrapGroup->isHidden());

        std::cout << "Transfer row delete checks passed.\n";
    }

    static void QueueAddTransferNeedsNoRecordedProgress() {
        std::vector<StageSettings> stages = PresetFixture::MakeQueue("", {100}).stages;
        stages[0].createdSegmentId = "recorded";

        TrainingQueueWidget queue;
        queue.SetStages(stages);
        ASSERT_FALSE(queue.m_addTransferButton->isEnabled());
        ASSERT_EQ(queue.m_addTransferButton->toolTip(), QString("Reset progress before adding a transfer segment."));

        queue.ClearCreatedIds();
        ASSERT_TRUE(queue.m_addTransferButton->isEnabled());

        std::cout << "Add-transfer progress checks passed.\n";
    }

    static void QueueReadOnlyHidesAddTransfer() {
        TrainingQueueWidget queue;
        queue.SetStages(PresetFixture::MakeQueue("", {100}).stages);
        queue.SetReadOnly(true);
        ASSERT_FALSE(queue.m_addTransferButton->isEnabled());
        queue.SetReadOnly(false);
        ASSERT_TRUE(queue.m_addTransferButton->isEnabled());

        std::vector<StageSettings> stages = PresetFixture::MakeQueue("", {100, 200}).stages;
        stages[0].transfer = TransferSettings{};
        queue.SetStages(stages);
        ASSERT_TRUE(queue.m_addTransferButton->isHidden());
        ASSERT_TRUE(queue.m_rows[0]->IsTransfer());

        auto expectLocked = [&](bool locked) {
            const TrainingStageRowWidget* transfer = queue.m_rows[0];
            ASSERT_EQ(transfer->m_targetSpin->isEnabled(), !locked);
            ASSERT_EQ(transfer->m_stageNameCombo->isEnabled(), !locked);
            ASSERT_EQ(transfer->m_teacherForm->isEnabled(), !locked);
            ASSERT_EQ(transfer->m_bootstrapNewRadio->isEnabled(), !locked);
            ASSERT_EQ(transfer->m_bootstrapLatestRadio->isEnabled(), !locked);
        };

        expectLocked(false);
        queue.SetReadOnly(true);
        expectLocked(true);

        queue.SetReadOnly(false);
        queue.SetReadOnly(true);
        queue.SetStages(stages);
        expectLocked(true);
        ASSERT_TRUE(queue.m_addTransferButton->isHidden());

        std::cout << "Read-only add-transfer checks passed.\n";
    }

    static void TransferTargetHintTable() {
        struct Case {
            const char* label;
            quint64 target;
            QString expected;
        };

        const Case cases[] = {
            {"no limit shows nothing", 0, QString()},
            {"default target", 1'250'000'000, QString(u"1.25\u00D7 fade \u00B7 full student control at 1B, then 250M student-only")},
            {"exactly the fade",
             1'000'000'000,
             QString(u"1\u00D7 fade \u00B7 full student control at 1B, then %1 student-only").arg(ForgeGUI::FormatTimesteps(0))},
            {"short of the fade", 300'000'000, QString(u"0.3\u00D7 fade \u00B7 student plays ~30% of episodes by the end")},
        };
        for (const Case& testCase : cases) {
            ASSERT_EQ(
                QString(testCase.label) + ": " + ForgeGUI::TransferTargetHint(testCase.target),
                QString(testCase.label) + ": " + testCase.expected
            );
        }
        ASSERT_EQ(ForgeGUI::DefaultTransferTarget(), quint64(1'250'000'000));

        std::cout << "Transfer target hint checks passed.\n";
    }

    static void TransferRowShowsOnlyTransferSettings() {
        StageSettings settings;
        settings.stageName = "example-basic-score";
        settings.targetTotalTimesteps = ForgeGUI::DefaultTransferTarget();
        settings.transfer = TransferSettings{};
        settings.transfer->teacherAgent = "example-agent";
        settings.transfer->teacherCheckpoint = "teacher/checkpoint/1";

        TrainingStageRowWidget row;
        row.FromStageSettings(settings);
        row.m_expandButton->setChecked(true);
        row.OnExpandToggled();
        row.show();
        QApplication::processEvents();

        ASSERT_TRUE(row.IsTransfer());
        ASSERT_TRUE(row.m_upButton->isHidden());
        ASSERT_TRUE(row.m_downButton->isHidden());
        ASSERT_TRUE(row.findChild<QGroupBox*>("stageWarmStartGroup")->isHidden());
        ASSERT_TRUE(row.findChild<QGroupBox*>("stageRunOptionsGroup")->isHidden());
        ASSERT_TRUE(row.m_startsNewChainCheck->isHidden());
        ASSERT_TRUE(row.m_bootstrapLoadRadio->isHidden());
        ASSERT_FALSE(row.m_bootstrapNewRadio->isHidden());
        ASSERT_FALSE(row.m_bootstrapLatestRadio->isHidden());
        ASSERT_FALSE(row.m_teacherForm->isHidden());
        ASSERT_FALSE(row.findChild<QLabel*>("transferBadge")->isHidden());
        ASSERT_EQ(row.findChild<QLabel*>("transferTargetHint")->text(), ForgeGUI::TransferTargetHint(ForgeGUI::DefaultTransferTarget()));
        ASSERT_TRUE(row.findChild<QLabel*>("transferTargetHint")->text().contains("1.25"));

        const StageSettings saved = row.ToStageSettings();
        ASSERT_TRUE(saved.transfer.has_value());
        ASSERT_EQ(saved.transfer->teacherCheckpoint, std::string("teacher/checkpoint/1"));
        ASSERT_EQ(saved.targetTotalTimesteps, ForgeGUI::DefaultTransferTarget());

        std::cout << "Transfer row visibility checks passed.\n";
    }

    /** The entry a queue run saves once it has created a transfer segment. */
    static StageSettings StoppedTransferStage() {
        StageSettings settings;
        settings.stageName = "example-basic-score";
        settings.targetTotalTimesteps = ForgeGUI::DefaultTransferTarget();
        settings.transfer = TransferSettings{};
        settings.transfer->teacherAgent = "example-agent";
        settings.transfer->teacherCheckpoint = "teacher/checkpoint/1";
        FlipBootstrapToContinueExisting(settings, "v5.55");
        settings.branchName = "student";

        return settings;
    }

    static void StoppedTransferContinuesItsSegment() {
        TrainingQueueWidget queue;
        queue.SetStages({StoppedTransferStage()});

        const TrainingStageRowWidget* row = queue.m_rows[0];
        ASSERT_TRUE(row->m_bootstrapContinueRadio->isChecked());
        ASSERT_FALSE(row->m_bootstrapContinueRadio->isHidden());
        ASSERT_TRUE(row->m_bootstrapContinueRadio->text().contains("v5.55"));

        ForgeSettings saved;
        saved.stages = queue.Stages();
        ASSERT_EQ(saved.stages[0].createdSegmentId, std::string("v5.55"));
        ASSERT_EQ(saved.stages[0].branchName, std::string("student"));

        const SegmentInspector inspect = [](const std::string&, const std::string&, const std::string&) {
            CheckpointInfo info;
            info.segmentExists = true;
            info.hasCheckpoints = true;
            info.latestTimesteps = OneMillion;
            return info;
        };
        StageAction action = DecideAction(saved, 0, inspect);
        ASSERT_TRUE(action.kind == ActionKind::Continue);
        ASSERT_EQ(action.continueSegmentId, std::string("v5.55"));

        // New still starts over, and the stopped segment stays on offer after the choice is saved and reloaded.
        row->m_bootstrapNewRadio->setChecked(true);
        saved.stages = queue.Stages();
        action = DecideAction(saved, 0, inspect);
        ASSERT_TRUE(action.kind == ActionKind::StartNew);
        queue.SetStages(saved.stages);
        row = queue.m_rows[0];
        ASSERT_TRUE(row->m_bootstrapNewRadio->isChecked());
        ASSERT_FALSE(row->m_bootstrapContinueRadio->isHidden());

        row->m_bootstrapContinueRadio->setChecked(true);
        saved.stages = queue.Stages();
        action = DecideAction(saved, 0, inspect);
        ASSERT_TRUE(action.kind == ActionKind::Continue);

        queue.ClearCreatedIds();
        ASSERT_TRUE(row->m_bootstrapNewRadio->isChecked());
        ASSERT_TRUE(row->m_bootstrapContinueRadio->isHidden());

        std::cout << "Stopped transfer resume checks passed.\n";
    }

    static void TransferStartChoiceSetsTheRevision() {
        StageSettings settings = StoppedTransferStage();
        settings.bootstrap = {};
        settings.createdSegmentId.clear();

        TrainingStageRowWidget row;
        row.SetIsFirstStage(true);
        row.FromStageSettings(settings);
        ASSERT_TRUE(row.m_bootstrapContinueRadio->isHidden());
        ASSERT_TRUE(row.ToStageSettings().versionIncrement == VersionIncrement::Minor);

        // A new revision would branch from the latest segment and restart the fade.
        row.m_bootstrapLatestRadio->setChecked(true);
        ASSERT_TRUE(row.ToStageSettings().versionIncrement == VersionIncrement::None);

        row.m_bootstrapNewRadio->setChecked(true);
        ASSERT_TRUE(row.ToStageSettings().versionIncrement == VersionIncrement::Minor);

        std::cout << "Transfer start choice checks passed.\n";
    }

    static void NormalRowHasNoTransferControls() {
        TrainingStageRowWidget row;
        row.m_expandButton->setChecked(true);
        row.OnExpandToggled();
        row.show();
        QApplication::processEvents();

        ASSERT_FALSE(row.IsTransfer());
        ASSERT_TRUE(row.findChild<QLabel*>("transferBadge")->isHidden());
        ASSERT_TRUE(row.findChild<QLabel*>("transferTargetHint")->isHidden());
        ASSERT_TRUE(row.m_teacherForm->isHidden());
        for (const QCheckBox* check : row.findChildren<QCheckBox*>())
            ASSERT_TRUE(check->text() != "Transfer Learn");

        std::cout << "Normal row has no transfer controls.\n";
    }

    /** A card's title and every label's text, so a check finds text wherever the card shows it. */
    static QString CardText(const QGroupBox* card) {
        QStringList texts = {card->title()};
        for (const QLabel* label : card->findChildren<QLabel*>())
            texts << label->text();

        return texts.join('\n');
    }

    /** One evaluation of a mode as one report, with the lines the trainer prints: no Goal Share when every game was a draw. */
    static void FeedEvaluation(TransferDashboardCards& cards, const QString& mode, int wins, int draws, int losses) {
        const QString prefix = "Transfer/Matches/" + mode + "/";
        cards.BeginReport();
        cards.HandleMetric(prefix + "Games", QString::number(wins + draws + losses));
        cards.HandleMetric(prefix + "Wins", QString::number(wins));
        cards.HandleMetric(prefix + "Draws", QString::number(draws));
        cards.HandleMetric(prefix + "Losses", QString::number(losses));
        if (wins + losses > 0)
            cards.HandleMetric(prefix + "Goal Share", QString::number(double(wins) / (wins + losses)));
        cards.FinishReport();
    }

    /** Transfer cards outside a window, with stand-ins for the Collect and Timing grids they add rows to. */
    struct StandaloneTransferCards {
        QWidget parent;
        QWidget collectCard;
        QWidget timingCard;
        QGridLayout* collectGrid = new QGridLayout(&collectCard);
        QGridLayout* timingGrid = new QGridLayout(&timingCard);
        TransferDashboardCards cards{&parent, collectGrid, timingGrid};
    };

    /** The dashboard reads its transfer cards from the printed report, so every key they read must be one a transfer iteration prints. */
    static void TransferCardsReadOnlyPrintedKeys() {
        const std::vector<std::string> printed = RocketForge::TransferConsoleMetricKeys();
        const QStringList read = TransferDashboardCards::ReadKeys();
        QStringList missing;

        for (const QString& key : read) {
            if (std::find(printed.begin(), printed.end(), key.toStdString()) == printed.end())
                missing << key;
        }

        if (!missing.isEmpty())
            std::cerr << "The transfer cards read these metrics, which a transfer iteration doesn't print: "
                      << missing.join(", ").toStdString() << '\n';

        ASSERT_TRUE(missing.isEmpty());
        ASSERT_TRUE(read.size() >= 10);

        std::cout << "Transfer card metric checks passed.\n";
    }

    static void TransferMatchHistoryShowsChange() {
        StandaloneTransferCards standalone;
        FeedEvaluation(standalone.cards, "1v1", 3, 4, 1);
        FeedEvaluation(standalone.cards, "1v1", 5, 2, 1);

        const QString text = CardText(standalone.cards.MatchesCard());
        ASSERT_TRUE(text.contains("goal share 83%"));
        ASSERT_TRUE(text.contains(QString::fromUtf8("▲ +8")));
        ASSERT_TRUE(text.contains(QString::fromUtf8("75% → 83%")));
        ASSERT_TRUE(text.contains("5 W / 2 D / 1 L"));
        ASSERT_FALSE(text.contains("3 W / 4 D / 1 L"));

        std::cout << "Transfer match history checks passed.\n";
    }

    static void TransferMatchHistoryDrawsShowDash() {
        StandaloneTransferCards standalone;
        FeedEvaluation(standalone.cards, "1v1", 3, 4, 1);
        FeedEvaluation(standalone.cards, "1v1", 0, 5, 0);

        const QString text = CardText(standalone.cards.MatchesCard());
        ASSERT_TRUE(text.contains(QString::fromUtf8("goal share —")));
        ASSERT_TRUE(text.contains(QString::fromUtf8("75% → —")));
        ASSERT_TRUE(text.contains("0 W / 5 D / 0 L"));
        ASSERT_FALSE(text.contains(QString::fromUtf8("▲")));
        ASSERT_FALSE(text.contains(QString::fromUtf8("▼")));

        std::cout << "Transfer all-draw evaluation checks passed.\n";
    }

    /** A resumed transfer reports its saved step count, which the cards show rather than counting from 0. */
    static void TransferCardsUseResumedStepCount() {
        StandaloneTransferCards standalone;
        standalone.cards.BeginReport();
        ASSERT_TRUE(standalone.cards.HandleMetric("Transfer/Timesteps", "600000000"));
        ASSERT_TRUE(standalone.cards.HandleMetric("Transfer/Student Episode Probability", "0.6"));
        standalone.cards.FinishReport();

        const QString text = CardText(standalone.cards.ProgressCard());
        ASSERT_TRUE(text.contains("600M"));
        ASSERT_TRUE(text.contains("60.0% (full at 1B)"));

        std::cout << "Resumed transfer step checks passed.\n";
    }

    static void SkillTestEtaUsesScheduledInterval(const QString& output) {
        PresetFixture fixture("SkillEta");
        auto window = MakePresetWindow(fixture);
        constexpr quint64 TARGET_MILLIONS = 10'000;
        constexpr quint64 TARGET = TARGET_MILLIONS * OneMillion;
        window->m_queueWidget->SetStages(PresetFixture::MakeQueue(fixture.agentA, {TARGET_MILLIONS}).stages);
        window->BeginActiveStage(0, QString(), "example-basic-score", "v1.01");

        auto line = [&](const QString& text) { window->m_parser->ProcessLine(text); };
        line("Skill test completed in 80.00s (physics 1.00s)");
        line("Next skill test scheduled at 203.9M (in 40.0M timesteps)");

        // The report refines the rounded schedule and repeats the same deadline on every iteration.
        for (const char* current : {"201,646,816", "203,810,000", "203,919,999"}) {
            line("Progress/Total Timesteps: " + QString(current));
            line("Skill/Next Run Timestep: 203,920,000");
            line("Progress/Steps Per Second: 300,000");

            constexpr int TESTS_LEFT = 245;
            ASSERT_EQ(window->EstimateRemainingSkillTestSeconds(TARGET, window->m_lastTotalTimesteps), TESTS_LEFT * 80.0);
            ASSERT_TRUE(window->m_progressEtaValueLabel->text().startsWith("~14h "));
            ASSERT_EQ(window->m_queueWidget->m_rows.front()->m_etaLabel->text(), "ETA: " + window->m_progressEtaValueLabel->text());
            ASSERT_EQ(window->BuildTrainingMonitorSnapshot().eta, window->m_progressEtaValueLabel->text());
        }

        ASSERT_EQ(window->m_skillRatings->m_valueLabels["Next Test"]->text(), QString("203.9M (in 1)"));

        if (!output.isEmpty()) {
            QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
            QDir().mkpath(output);
            window->show();

            for (const QSize size : {window->minimumSize(), QSize(1800, 1000)}) {
                window->resize(size);
                QApplication::processEvents();
                ASSERT_EQ(window->size(), size);
                ASSERT_TRUE(window->grab().save(output + QString("/skill-eta-%1x%2.png").arg(window->width()).arg(window->height())));
            }
        }

        line("Running skill test at 203.9M (Modes=1v1, 2v2, 3v3)");
        ASSERT_TRUE(window->m_progressEtaValueLabel->text().startsWith("~14h "));
        line("Skill test completed in 80.00s");
        ASSERT_TRUE(window->m_progressEtaValueLabel->text().startsWith("~14h "));
        line("Next skill test scheduled at 253.9M (in 50.0M timesteps)");
        line("Skill/Next Run Timestep: 253,920,000");

        // The next test is outside a shorter stage, and exactly two fit through 303.92M.
        const quint64 current = window->m_lastTotalTimesteps;
        ASSERT_EQ(window->EstimateRemainingSkillTestSeconds(250 * OneMillion, current), 0.0);
        ASSERT_EQ(window->EstimateRemainingSkillTestSeconds(303'920'000, current), 160.0);

        // A resumed stage may report a deadline before we see a full interval. Count just the known test.
        window->BeginActiveStage(0, QString(), "example-basic-score", "v1.02");
        line("Progress/Total Timesteps: 253,900,000");
        line("Skill/Next Run Timestep: 253,920,000");
        ASSERT_EQ(window->EstimateRemainingSkillTestSeconds(TARGET, window->m_lastTotalTimesteps), 80.0);
    }

    static void TransferEtaIncludesEvaluations() {
        StandaloneTransferCards standalone;
        TransferDashboardCards& cards = standalone.cards;
        const quint64 remaining = 110 * OneMillion;

        cards.BeginReport();
        cards.HandleMetric("Transfer/Timesteps", "40000000");
        cards.HandleMetric("Transfer/Next Evaluation", "50000000");
        cards.HandleMetric("Transfer/Evaluation Time", "60");
        cards.FinishReport();
        ASSERT_EQ(cards.RemainingEvaluationSeconds(remaining), 0.0);

        cards.BeginReport();
        cards.HandleMetric("Transfer/Timesteps", "90000000");
        cards.HandleMetric("Transfer/Next Evaluation", "100000000");
        cards.FinishReport();

        // 10M to the next evaluation, then two more 50M intervals fit in the 110M left.
        const int evaluationsLeft = 3;
        ASSERT_TRUE(std::abs(cards.RemainingEvaluationSeconds(remaining) - 60.0 * evaluationsLeft) < 1e-9);
        ASSERT_EQ(cards.RemainingEvaluationSeconds(5 * OneMillion), 0.0);

        std::cout << "Transfer ETA checks passed.\n";
    }

    /** The teacher segment's checkpoint folder in agentB's "Main" build, for a transfer stage to point at. */
    static fs::path MakeTeacherCheckpoint(const PresetFixture& fixture) {
        BuildStorage teachers(fs::path(fixture.directory.path().toStdString()) / fixture.agentB / "Models", "Main");
        teachers.EnsureBuildExists();
        TrainingSegmentMetadata teacher;
        teacher.segmentId = "v1.00";
        teacher.stageName = "example-basic-score";
        teacher.folderName = "v1.00_example-basic-score";
        teacher.buildName = "Main";
        teachers.SaveSegment(teacher);

        const fs::path checkpoint = teachers.SegmentCheckpointsRoot(teacher.folderName) / "50000000";
        RocketForgeTests::MakeCheckpointFolder(checkpoint);

        return checkpoint;
    }

    static void TransferCardsRestorePpoCardsAtNextStage() {
        PresetFixture fixture("TransferStages");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);

        StageSettings transferStage;
        transferStage.stageName = "example-basic-score";
        transferStage.targetTotalTimesteps = ForgeGUI::DefaultTransferTarget();
        transferStage.transfer = TransferSettings{};
        transferStage.transfer->teacherAgent = fixture.agentB;
        transferStage.transfer->teacherCheckpoint = MakeTeacherCheckpoint(fixture).string();
        std::vector<StageSettings> stages = PresetFixture::MakeQueue(fixture.agentA, {2000}).stages;
        stages.insert(stages.begin(), transferStage);
        window->m_queueWidget->SetStages(stages);

        const QString noBuild;
        window->BeginActiveStage(0, noBuild, "example-basic-score", "v1.01");
        ASSERT_FALSE(window->m_runInfoTeacherValueLabel->isHidden());
        ASSERT_TRUE(window->m_runInfoTeacherValueLabel->text().contains(QString::fromStdString(fixture.agentB)));
        ASSERT_TRUE(window->m_runInfoTeacherValueLabel->text().contains("v1.00_example-basic-score"));

        for (const char* text :
             {"[Training metrics]",
              "Transfer/Learn Accuracy: 0.7",
              "Transfer/Matches/1v1/Games: 8",
              "Transfer/Matches/1v1/Wins: 3",
              "Transfer/Matches/1v1/Draws: 4",
              "Transfer/Matches/1v1/Losses: 1",
              "Transfer/Matches/1v1/Goal Share: 0.75",
              "Timing/Collection Time: 2.5",
              "[Training metrics end]"})
            window->m_parser->ProcessLine(text);

        const QList<QGroupBox*> ppoCards =
            {window->ui->skillRatingsGroup, window->ui->gaeMetricsGroup, window->ui->lossMetricsGroup, window->ui->updateMetricsGroup};
        const QList<QGroupBox*> transferCards =
            {window->m_transferCards->MatchesCard(), window->m_transferCards->ImitationCard(), window->m_transferCards->ProgressCard()};
        for (const QGroupBox* card : ppoCards)
            ASSERT_TRUE(card->isHidden());
        for (const QGroupBox* card : transferCards)
            ASSERT_FALSE(card->isHidden());
        ASSERT_FALSE(window->m_transferCards->m_modes.isEmpty());
        ASSERT_TRUE(window->ui->timingInferenceValueLabel->isHidden());
        ASSERT_TRUE(CardText(window->ui->timingMetricsGroup).contains("Training:"));
        ASSERT_FALSE(CardText(window->ui->timingMetricsGroup).contains("Consumption:"));

        window->BeginActiveStage(1, noBuild, "example-basic-score", "v1.02");
        for (const QGroupBox* card : ppoCards)
            ASSERT_FALSE(card->isHidden());
        for (const QGroupBox* card : transferCards)
            ASSERT_TRUE(card->isHidden());
        ASSERT_TRUE(window->m_transferCards->m_modes.isEmpty());
        ASSERT_TRUE(window->m_runInfoTeacherValueLabel->isHidden());
        ASSERT_FALSE(window->ui->timingInferenceValueLabel->isHidden());
        ASSERT_TRUE(CardText(window->ui->timingMetricsGroup).contains("Consumption:"));

        std::cout << "Transfer stage switch checks passed.\n";
    }

    static void QueueResetClearsRecordedProgress() {
        PresetFixture fixture("Reset");
        ForgeSettings recorded = PresetFixture::MakeQueue(fixture.agentA, {1, 2});
        recorded.stages[0].createdSegmentId = "v1.00";
        recorded.stages[1].createdSegmentId = "v1.01";

        RequestedStageSetup requested;
        requested.targetTotalTimesteps = recorded.stages[1].targetTotalTimesteps + 1'000'000;
        requested.versionIncrement = recorded.stages[1].versionIncrement;
        recorded.stages[1].requestedSetup = requested;
        PresetFixture::Save(fixture.agentA, MAIN_PRESET_NAME, recorded);

        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        QPushButton* resetButton = window->m_queueWidget->m_resetProgressButton;
        ASSERT_TRUE(resetButton->isEnabled());

        window->SetTrainingActive(true);
        ASSERT_FALSE(resetButton->isEnabled());
        window->SetTrainingActive(false);
        ASSERT_TRUE(resetButton->isEnabled());

        QString error;
        ASSERT_TRUE(window->ResetQueueProgressNow(&error));
        for (const StageSettings& stage : window->m_queueWidget->Stages())
            ASSERT_TRUE(stage.createdSegmentId.empty());
        ASSERT_EQ(window->m_queueWidget->Stages()[1].targetTotalTimesteps, requested.targetTotalTimesteps);

        const ForgeSettingsLoadResult saved = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME));
        ASSERT_TRUE(saved.ok);
        ASSERT_EQ(saved.value.stages.size(), size_t(2));
        for (const StageSettings& stage : saved.value.stages) {
            ASSERT_TRUE(stage.createdSegmentId.empty());
            ASSERT_FALSE(stage.requestedSetup.has_value());
        }
        ASSERT_EQ(saved.value.stages[1].targetTotalTimesteps, requested.targetTotalTimesteps);

        ASSERT_FALSE(resetButton->isEnabled());

        std::cout << "Reset-progress checks passed.\n";
    }

    static void QueueResetKeepsTheQueueWhenTheSaveIsRefused() {
        PresetFixture fixture("ResetLocked");
        fixture.AddBuild(fixture.agentA, "Learning");
        ForgeSettings recorded = PresetFixture::MakeQueue(fixture.agentA, {1, 2});
        recorded.buildName = "Learning";
        recorded.stages[0].createdSegmentId = "v1.00";
        recorded.stages[1].createdSegmentId = "v1.01";
        PresetFixture::Save(fixture.agentA, MAIN_PRESET_NAME, recorded);
        const fs::path presetPath = GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME);
        const std::string presetBytes = ReadBytes(presetPath);

        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        ASSERT_EQ(window->CurrentBuildName(), QString("Learning"));

        {
            const TrainingBuildLock otherTrainer(ForgeGUI::TrainingBuildRoot(window->BuildForgeSettingsFromUI()));
            QString error;
            ASSERT_FALSE(window->ResetQueueProgressNow(&error));
            ASSERT_FALSE(error.isEmpty());
        }

        const std::vector<StageSettings> stages = window->m_queueWidget->Stages();
        ASSERT_EQ(stages[0].createdSegmentId, std::string("v1.00"));
        ASSERT_EQ(stages[1].createdSegmentId, std::string("v1.01"));
        ASSERT_TRUE(ReadBytes(presetPath) == presetBytes);
        ASSERT_TRUE(window->m_queueWidget->m_resetProgressButton->isEnabled());

        std::cout << "Refused reset checks passed.\n";
    }

    static void QueueLabelsShowEachPlannedSegment() {
        PresetFixture fixture("Plan");
        fixture.AddBuild(fixture.agentA, "Learning");
        std::vector<StageSettings> stages = PresetFixture::MakeQueue(fixture.agentA, {1, 2, 3}).stages;
        stages[2].startsNewChain = true;

        TrainingQueueWidget queue;
        queue.SetAgentName(QString::fromStdString(fixture.agentA));
        queue.SetBuildName("Learning");
        queue.SetStages(stages);

        // The chain start at row 3 gets an id of its own after the ids planned for the first chain.
        for (int row = 0; row < 3; ++row) {
            const QString expected = QString("Will create: %1").arg(QString::fromStdString(RocketForge::MakeSegmentVersionId(1, row)));
            ASSERT_EQ(queue.m_rows[row]->m_versionLabel->text(), expected);
        }

        std::cout << "Planned label checks passed.\n";
    }

    /** A Param Testing tab showing presetName of the fixture's first agent, its benchmark setup kept inside the fixture. */
    static std::unique_ptr<ParamTestingWidget> MakeParamTestingWidget(const PresetFixture& fixture, const QString& presetName) {
        std::unique_ptr<ParamTestingWidget> widget = std::make_unique<ParamTestingWidget>();
        widget->m_benchmarkSettingsPath = fs::path(fixture.directory.path().toStdString()) / "forge_model_benchmark_settings.json";
        widget->SetPreset(QString::fromStdString(fixture.agentA), presetName);
        return widget;
    }

    static void ParamTestEditorBuildsTheSettings() {
        PresetFixture fixture("ParamEditor");
        const fs::path mainPath = GetPresetSettingsPath(fixture.agentA, MAIN_PRESET_NAME);
        const fs::path queuePresetPath = GetPresetSettingsPath(fixture.agentA, "p");
        const std::string mainBytes = ReadBytes(mainPath);
        const std::string queuePresetBytes = ReadBytes(queuePresetPath);
        std::unique_ptr<ParamTestingWidget> widget = MakeParamTestingWidget(fixture, "sweep");

        QString error;
        ASSERT_TRUE(widget->CreateParamTestPreset("grid", &error));
        ASSERT_EQ(widget->m_presetName, QString("grid"));
        ASSERT_EQ(widget->m_armRows.size(), size_t(1));
        ASSERT_EQ(widget->m_armRows[0].nameEdit->text(), QString("baseline"));

        widget->m_startSegmentRadio->setChecked(true);
        ASSERT_TRUE(widget->CurrentSettings().paramTest->start.mode == ParamTestStart::Mode::Segment);
        widget->m_startFreshRadio->setChecked(true);

        widget->m_addChainButton->click();
        widget->m_addChainButton->click();
        ASSERT_EQ(widget->m_chainRows.size(), size_t(2));
        widget->m_chainRows[0].stageCombo->setCurrentText("example-basic-score");
        widget->m_chainRows[0].targetSpin->setValue(2.0);
        widget->m_chainRows[1].stageCombo->setCurrentText("example-basic-score");
        widget->m_chainRows[1].targetSpin->setValue(4.0);

        widget->m_addArmButton->click();
        ASSERT_EQ(widget->m_armRows.size(), size_t(2));
        widget->m_armRows[1].nameEdit->setText("wide");
        widget->m_armRows[1].notesEdit->setText("wider policy");

        const ForgeSettings settings = widget->CurrentSettings();
        ASSERT_TRUE(settings.paramTest.has_value());
        const ParamTestSettings& paramTest = *settings.paramTest;
        ASSERT_TRUE(paramTest.start.mode == ParamTestStart::Mode::New);
        ASSERT_EQ(paramTest.chain.size(), size_t(2));
        ASSERT_EQ(paramTest.chain[0].stageName, std::string("example-basic-score"));
        ASSERT_EQ(paramTest.chain[0].targetTotalTimesteps, 2 * OneMillion);
        ASSERT_EQ(paramTest.chain[1].stageName, std::string("example-basic-score"));
        ASSERT_EQ(paramTest.chain[1].targetTotalTimesteps, 4 * OneMillion);
        ASSERT_EQ(paramTest.arms.size(), size_t(2));
        ASSERT_EQ(paramTest.arms[0].name, std::string("baseline"));
        ASSERT_EQ(paramTest.arms[1].name, std::string("wide"));
        ASSERT_EQ(paramTest.arms[1].notes, std::string("wider policy"));
        ASSERT_EQ(settings.stages.size(), size_t(4));
        ASSERT_TRUE(settings.stages[3].paramTestOrigin.has_value());
        ASSERT_TRUE(widget->m_runButton->isEnabled());

        ASSERT_TRUE(widget->FlushPendingSave(&error));
        const ForgeSettingsLoadResult saved = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, "grid"));
        ASSERT_TRUE(saved.ok);
        ASSERT_TRUE(saved.value.paramTest.has_value());
        ASSERT_EQ(saved.value.paramTest->chain.size(), size_t(2));
        ASSERT_EQ(saved.value.paramTest->arms[1].name, std::string("wide"));
        ASSERT_TRUE(ReadBytes(mainPath) == mainBytes);
        ASSERT_TRUE(ReadBytes(queuePresetPath) == queuePresetBytes);

        std::cout << "Param-test editor checks passed.\n";
    }

    static void ParamTestOverrideChoicesAreTheSharedTable() {
        const std::vector<OverrideChoice> choices = BuildOverrideChoices("example-agent", {"example-basic-score"});
        std::vector<std::pair<QString, QString>> offered;
        for (const OverrideChoice& choice : choices) {
            if (choice.kind == StageParameterOverrideKind::Hyperparameter)
                offered.emplace_back(choice.group, choice.name);
        }

        std::vector<std::pair<QString, QString>> table;
        for (const RocketForge::HyperparameterOverrideSpec& spec : RocketForge::TrainingStage::HyperparameterOverrides())
            table.emplace_back(QString::fromStdString(spec.group), QString::fromStdString(spec.name));

        ASSERT_TRUE(offered == table);

        const auto optimizer = std::find_if(choices.begin(), choices.end(), [](const OverrideChoice& choice) {
            return choice.group == "Training" && choice.name == "Optimizer Type";
        });
        ASSERT_TRUE(optimizer != choices.end());
        ASSERT_FALSE(optimizer->allowedValues.isEmpty());

        std::cout << "Override choice checks passed.\n";
    }

    /** A stage's own add-on and optimizer bring the settings they list, after RocketForge's, and no other stage shows them. */
    static void ParamTestOverrideChoicesListTheStagesCustomSettings(const QString& output) {
        RocketForge::StageRegistry::RegisterOrReplace(
            "dashboard-add-on-stage",
            [](std::unique_ptr<Agent> agent) { return RocketForge::TrainingStage::Create<AddOnStage>(std::move(agent)); },
            RocketForge::StageCompatInfo{}
        );
        const std::vector<OverrideChoice> plain = BuildOverrideChoices("example-agent", {"example-basic-score"});
        const std::vector<OverrideChoice> choices = BuildOverrideChoices("example-agent", {"dashboard-add-on-stage"});
        const auto isCustom = [](const OverrideChoice& choice) { return choice.group == "Add-Ons" || choice.group == "Custom Optimizers"; };

        ASSERT_TRUE(std::none_of(plain.begin(), plain.end(), isCustom));
        ASSERT_EQ(std::count_if(choices.begin(), choices.end(), isCustom), 3);
        const auto custom = choices.end() - 3;
        ASSERT_EQ(custom[0].DisplayName(), QString("Add-Ons / DashboardAddOn/strength (current 0.25)"));
        ASSERT_EQ(custom[1].DisplayName(), QString("Add-Ons / DashboardAddOn/shape (current ramp)"));
        ASSERT_EQ(custom[1].allowedValues, QStringList({"flat", "ramp"}));
        ASSERT_EQ(custom[2].DisplayName(), QString("Custom Optimizers / Policy/DashboardOptimizer/decay (current 0.9)"));

        if (output.isEmpty())
            return;

        // The theme gives dialogs their background, which a widget on its own doesn't have.
        QDialog dialog;
        QVBoxLayout layout(&dialog);
        ParamTestOverrideEditor editor(choices, {{StageParameterOverrideKind::Hyperparameter, "Add-Ons", "DashboardAddOn/shape", "flat"}});
        layout.addWidget(&editor);
        editor.m_kindCombo->setCurrentIndex(editor.m_kindCombo->findData(static_cast<int>(StageParameterOverrideKind::Hyperparameter)));
        ASSERT_TRUE(editor.SelectChoice("Add-Ons", "DashboardAddOn/strength"));
        const QSize dialogSize(860, 280);
        dialog.resize(dialogSize);
        ASSERT_TRUE(dialog.grab().save(output + "/param-test-add-on-settings.png"));

        ASSERT_TRUE(editor.SelectChoice("Custom Optimizers", "Policy/DashboardOptimizer/decay"));
        ASSERT_TRUE(dialog.grab().save(output + "/param-test-optimizer-settings.png"));
    }

    /** A whole checkpoint of a stage without a critic isn't described as missing its critic's files. */
    static void ImportDialogDescribesAModelTrainedWithoutACritic(const QString& output) {
        QTemporaryDir source;
        const fs::path folder(source.path().toStdWString());
        std::ofstream(folder / "POLICY.lt") << "fixture policy";
        std::ofstream(folder / "POLICY_OPTIM.lt") << "fixture optimizer";
        std::ofstream(folder / "RUNNING_STATS.json") << R"({"critic_networks":0,"total_timesteps":1000})";
        RocketForge::WriteSaveFormatMarker(folder);

        // Without an agent the dialog doesn't try to load the stand-in model.
        const int noAgent = -1;
        ImportModelDialog dialog("");
        dialog.findChild<QComboBox*>()->setCurrentIndex(noAgent);

        QLineEdit* const sourceEdit = dialog.findChild<QLineEdit*>();
        sourceEdit->setText(source.path());
        ASSERT_TRUE(QMetaObject::invokeMethod(sourceEdit, "editingFinished"));

        const QList<QLabel*> labels = dialog.findChildren<QLabel*>();
        ASSERT_TRUE(std::any_of(labels.begin(), labels.end(), [](const QLabel* label) {
            return label->text().contains("trained without a critic") && !label->text().contains("missing");
        }));

        if (output.isEmpty())
            return;

        dialog.show();
        QApplication::processEvents();
        ASSERT_TRUE(dialog.grab().save(output + "/import-model-without-critic.png"));
    }

    /** The machine settings dialog offers only execution settings, and OK writes the list to its file. */
    static void MachineSettingsDialogOffersOnlyExecutionSettings() {
        PresetFixture fixture("Machine");
        const fs::path path = fs::path(fixture.directory.path().toStdString()) / "forge_machine_settings.json";
        MachineSettingsDialog dialog(QString::fromStdString(fixture.agentA), {"example-basic-score"}, path, nullptr);
        ASSERT_TRUE(dialog.LoadErrors().isEmpty());

        ParamTestOverrideEditor* editor = dialog.m_editor;
        ASSERT_TRUE(editor->m_kindCombo->isHidden());

        QStringList offered;
        for (int i = 0; i < editor->m_parameterCombo->count(); i++)
            offered << editor->m_choices[editor->m_parameterCombo->itemData(i).toInt()].name;

        const QStringList expected = {
            "Games",
            "Micro Batch Size",
            "Fisher Rows Per Chunk",
            "Training CUDA Graphs",
            "Fit Micro Batch To Memory",
            "Performance Cores Only",
            "Collection Threads",
            "Idle Spin Microseconds",
        };
        ASSERT_EQ(offered.size(), expected.size());
        for (const QString& name : expected)
            ASSERT_TRUE(offered.contains(name));

        ASSERT_TRUE(editor->SelectChoice("Environment", "Performance Cores Only"));
        ASSERT_EQ(editor->m_parameterCombo->currentText(), QString("Environment / Performance Cores Only (current false)"));
        ASSERT_TRUE(editor->SelectChoice("Environment", "Collection Threads"));
        ASSERT_EQ(editor->m_parameterCombo->currentText(), QString("Environment / Collection Threads (current 0)"));
        ASSERT_TRUE(editor->SelectChoice("Environment", "Idle Spin Microseconds"));
        ASSERT_EQ(editor->m_parameterCombo->currentText(), QString("Environment / Idle Spin Microseconds (current 0)"));

        ASSERT_TRUE(editor->SelectChoice("Training", "Micro Batch Size"));
        editor->m_valueEdit->setText("4096");
        editor->m_addButton->click();
        dialog.accept();

        const MachineSettingsLoadResult saved = LoadMachineSettings(path);
        ASSERT_TRUE(saved.ok);
        ASSERT_EQ(saved.value.executionOverrides.size(), size_t(1));
        ASSERT_EQ(saved.value.executionOverrides[0].name, std::string("Micro Batch Size"));
        ASSERT_EQ(saved.value.executionOverrides[0].value, std::string("4096"));

        std::cout << "Machine settings dialog checks passed.\n";
    }

    /** An invalid machine file opens the dialog empty, with the file's errors to show, and leaves the file alone. */
    static void MachineSettingsDialogReportsAnInvalidFile() {
        PresetFixture fixture("MachineInvalid");
        const fs::path path = fs::path(fixture.directory.path().toStdString()) / "forge_machine_settings.json";
        MachineSettings invalid;
        invalid.executionOverrides = {{StageParameterOverrideKind::Hyperparameter, "Training", "Batch Size", "1"}};
        ASSERT_TRUE(SaveMachineSettings(path, invalid, nullptr));

        MachineSettingsDialog dialog(QString::fromStdString(fixture.agentA), {}, path, nullptr);

        ASSERT_TRUE(dialog.LoadErrors().contains("Batch Size"));
        ASSERT_TRUE(dialog.m_editor->Overrides().empty());
        ASSERT_FALSE(LoadMachineSettings(path).ok);

        std::cout << "Invalid machine file checks passed.\n";
    }

    /** A run carries this machine's execution settings, and the preset it records progress in never gets them. */
    static void RunsCarryTheMachineSettings() {
        PresetFixture fixture("MachineRun");
        PutParamTestsOnOneBuild(fixture);
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);

        window->m_machineSettingsPath = fs::path(fixture.directory.path().toStdString()) / "forge_machine_settings.json";
        MachineSettings machine;
        machine.executionOverrides = {{StageParameterOverrideKind::Hyperparameter, "Training", "Micro Batch Size", "4096"}};
        ASSERT_TRUE(SaveMachineSettings(window->m_machineSettingsPath, machine, nullptr));

        std::optional<ForgeSettings> dispatchedSettings;
        window->m_dispatchRun = [&](const ForgeSettings& settings, const QString&) {
            dispatchedSettings = settings;
            return true;
        };

        emit window->m_paramTestingWidget->RunRequested(QString::fromStdString(fixture.agentA), "sweep");

        ASSERT_TRUE(dispatchedSettings.has_value());
        const std::vector<StageParameterOverride>& carried = dispatchedSettings->globals.executionOverrides;
        ASSERT_EQ(carried.size(), size_t(1));
        ASSERT_EQ(carried[0].name, std::string("Micro Batch Size"));
        ASSERT_EQ(carried[0].value, std::string("4096"));

        const ForgeSettingsLoadResult preset = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, "sweep"));
        ASSERT_TRUE(preset.ok);
        ASSERT_TRUE(preset.value.globals.executionOverrides.empty());

        std::cout << "Machine settings run checks passed.\n";
    }

    /** An unusable machine file stops the start with the file named, before anything is dispatched. */
    static void InvalidMachineSettingsBlockTheStart() {
        PresetFixture fixture("MachineBlock");
        const fs::path path = fs::path(fixture.directory.path().toStdString()) / "forge_machine_settings.json";
        MachineSettings invalid;
        invalid.executionOverrides = {{StageParameterOverrideKind::Hyperparameter, "Training", "Batch Size", "1"}};
        ASSERT_TRUE(SaveMachineSettings(path, invalid, nullptr));

        ForgeSettings settings;
        const QString error = ForgeGUI::ApplyMachineSettings(settings, path);

        ASSERT_TRUE(error.contains(QString::fromStdString(path.string())));
        ASSERT_TRUE(error.contains("Batch Size"));
        ASSERT_TRUE(settings.globals.executionOverrides.empty());

        std::cout << "Invalid machine settings start checks passed.\n";
    }

    static void ParamTestInvalidOverrideDisablesRun() {
        PresetFixture fixture("ParamInvalid");
        std::unique_ptr<ParamTestingWidget> widget = MakeParamTestingWidget(fixture, "sweep");
        ASSERT_TRUE(widget->m_validationErrors.isEmpty());
        ASSERT_TRUE(widget->m_runButton->isEnabled());

        widget->m_armRows[1].detailsButton->click();
        ParamTestOverrideEditor* editor = widget->m_armRows[1].overridesEditor;
        ASSERT_TRUE(editor != nullptr);

        editor->m_kindCombo->setCurrentIndex(editor->m_kindCombo->findData(static_cast<int>(StageParameterOverrideKind::Hyperparameter)));
        ASSERT_TRUE(editor->SelectChoice("Training", "Epochs"));
        editor->m_valueEdit->setText("many");
        editor->m_addButton->click();

        ASSERT_EQ(widget->CurrentSettings().paramTest->arms[1].parameterOverrides.size(), size_t(1));
        ASSERT_FALSE(widget->m_validationErrors.isEmpty());
        ASSERT_FALSE(widget->m_runButton->isEnabled());
        ASSERT_TRUE(widget->m_validationLabel->text().contains("Epochs"));

        // Another setting is added beside the override selected in the table, and the same setting is replaced.
        editor->m_table->selectRow(0);
        ASSERT_TRUE(editor->SelectChoice("Training", "Batch Size"));

        for (const char* batchSize : {"40000", "50000"}) {
            editor->m_valueEdit->setText(batchSize);
            editor->m_addButton->click();
            const std::vector<StageParameterOverride> overrides = widget->CurrentSettings().paramTest->arms[1].parameterOverrides;
            ASSERT_EQ(overrides.size(), size_t(2));
            ASSERT_EQ(overrides[0].name, std::string("Epochs"));
            ASSERT_EQ(overrides[1].value, std::string(batchSize));
            ASSERT_TRUE(editor->SelectChoice("Training", "Batch Size"));
        }

        std::cout << "Invalid-override checks passed.\n";
    }

    static void ParamTestResetClearsOnlyThatArm() {
        PresetFixture fixture("ParamReset");
        ForgeSettings recorded = PresetFixture::MakeParamTest(fixture.agentA);
        recorded.paramTest->arms[0].segmentIds = {"v1.00", "v1.01"};
        recorded.paramTest->arms[1].segmentIds = {"v2.00", ""};
        recorded.paramTest->arms[1].skipped = true;
        PresetFixture::Save(fixture.agentA, "sweep", recorded);

        std::unique_ptr<ParamTestingWidget> widget = MakeParamTestingWidget(fixture, "sweep");
        QString error;
        ASSERT_TRUE(widget->ResetProgressNow("wide", &error));

        const ForgeSettingsLoadResult saved = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, "sweep"));
        ASSERT_TRUE(saved.ok);
        const std::vector<ParamTestArm>& arms = saved.value.paramTest->arms;
        const std::vector<std::string> baselineIds = {"v1.00", "v1.01"};
        ASSERT_TRUE(arms[0].segmentIds == baselineIds);
        ASSERT_FALSE(arms[1].skipped);
        for (const std::string& segmentId : arms[1].segmentIds)
            ASSERT_TRUE(segmentId.empty());

        ASSERT_FALSE(widget->ResetProgressNow("missing", &error));

        std::cout << "Param-test reset checks passed.\n";
    }

    static void ParamTestChoiceOverrideUsesItsCombo() {
        PresetFixture fixture("ParamChoice");
        std::unique_ptr<ParamTestingWidget> widget = MakeParamTestingWidget(fixture, "sweep");

        widget->m_armRows[1].detailsButton->click();
        ParamTestOverrideEditor* editor = widget->m_armRows[1].overridesEditor;
        ASSERT_TRUE(editor != nullptr);

        editor->m_kindCombo->setCurrentIndex(editor->m_kindCombo->findData(static_cast<int>(StageParameterOverrideKind::Hyperparameter)));
        ASSERT_TRUE(editor->SelectChoice("Training", "Optimizer Type"));
        ASSERT_TRUE(editor->m_valueEdit->isHidden());
        ASSERT_FALSE(editor->m_valueChoiceCombo->isHidden());

        const QString chosen = editor->m_valueChoiceCombo->itemText(editor->m_valueChoiceCombo->count() - 1);
        editor->m_valueChoiceCombo->setCurrentText(chosen);
        editor->m_addButton->click();

        const std::vector<StageParameterOverride> overrides = widget->CurrentSettings().paramTest->arms[1].parameterOverrides;
        ASSERT_EQ(overrides.size(), size_t(1));
        ASSERT_EQ(overrides[0].group, std::string("Training"));
        ASSERT_EQ(overrides[0].name, std::string("Optimizer Type"));
        ASSERT_EQ(QString::fromStdString(overrides[0].value), chosen);
        ASSERT_TRUE(widget->m_validationErrors.isEmpty());

        std::cout << "Choice-override checks passed.\n";
    }

    /** Rewrites the sweep preset's arm bookkeeping on disk, as a run or a remote-sync merge would behind the widget. */
    static void RecordSweepProgressBehindTheWidget(const PresetFixture& fixture) {
        ForgeSettingsLoadResult onDisk = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, "sweep"));
        ASSERT_TRUE(onDisk.ok);
        onDisk.value.paramTest->arms[0].segmentIds = {"v1.00", "v1.01"};
        onDisk.value.paramTest->arms[1].segmentIds = {"v2.00", ""};
        onDisk.value.paramTest->arms[1].skipped = true;
        PresetFixture::Save(fixture.agentA, "sweep", onDisk.value);
    }

    static void ParamTestSaveKeepsProgressRecordedOnDisk() {
        PresetFixture fixture("ParamKeep");
        std::unique_ptr<ParamTestingWidget> widget = MakeParamTestingWidget(fixture, "sweep");
        RecordSweepProgressBehindTheWidget(fixture);

        widget->m_armRows[0].notesEdit->setText("edited note");
        QString error;
        ASSERT_TRUE(widget->FlushPendingSave(&error));

        const ForgeSettingsLoadResult saved = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, "sweep"));
        ASSERT_TRUE(saved.ok);
        const std::vector<ParamTestArm>& arms = saved.value.paramTest->arms;
        const std::vector<std::string> baselineIds = {"v1.00", "v1.01"};
        const std::vector<std::string> wideIds = {"v2.00", ""};
        ASSERT_EQ(arms[0].notes, std::string("edited note"));
        ASSERT_TRUE(arms[0].segmentIds == baselineIds);
        ASSERT_TRUE(arms[1].segmentIds == wideIds);
        ASSERT_TRUE(arms[1].skipped);
        ASSERT_TRUE(widget->CurrentSettings().paramTest->arms[0].segmentIds == baselineIds);

        std::cout << "Recorded-progress save checks passed.\n";
    }

    static void ParamTestArmResetKeepsOtherArmsFromDisk() {
        PresetFixture fixture("ParamResetDisk");
        std::unique_ptr<ParamTestingWidget> widget = MakeParamTestingWidget(fixture, "sweep");
        RecordSweepProgressBehindTheWidget(fixture);

        QString error;
        ASSERT_TRUE(widget->ResetProgressNow("wide", &error));

        const ForgeSettingsLoadResult saved = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, "sweep"));
        ASSERT_TRUE(saved.ok);
        const std::vector<ParamTestArm>& arms = saved.value.paramTest->arms;
        const std::vector<std::string> baselineIds = {"v1.00", "v1.01"};
        ASSERT_TRUE(arms[0].segmentIds == baselineIds);
        ASSERT_FALSE(arms[1].skipped);
        for (const std::string& segmentId : arms[1].segmentIds)
            ASSERT_TRUE(segmentId.empty());

        std::cout << "Arm reset against recorded progress checks passed.\n";
    }

    /** Gives the fixture's sweep preset build B1 and a param-test preset "grid" on the same build. */
    static void PutParamTestsOnOneBuild(const PresetFixture& fixture) {
        fixture.AddBuild(fixture.agentA, "B1");

        for (const std::string& presetName : {"sweep", "grid"}) {
            ForgeSettings paramTest = PresetFixture::MakeParamTest(fixture.agentA);
            paramTest.buildName = "B1";
            PresetFixture::Save(fixture.agentA, presetName, paramTest);
        }
    }

    static void ParamTestRunRequestStartsTheTrainingRun() {
        PresetFixture fixture("ParamRun");
        PutParamTestsOnOneBuild(fixture);
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);

        std::optional<ForgeSettings> dispatchedSettings;
        QString dispatchedPath;
        window->m_dispatchRun = [&](const ForgeSettings& settings, const QString& settingsPath) {
            dispatchedSettings = settings;
            dispatchedPath = settingsPath;
            return true;
        };

        emit window->m_paramTestingWidget->RunRequested(QString::fromStdString(fixture.agentA), "sweep");

        ASSERT_EQ(window->CurrentPresetName(), QString("sweep"));
        ASSERT_TRUE(dispatchedSettings.has_value());
        ASSERT_TRUE(fs::path(dispatchedPath.toStdString()) == GetPresetSettingsPath(fixture.agentA, "sweep"));
        ASSERT_TRUE(dispatchedSettings->paramTest.has_value());
        ASSERT_EQ(dispatchedSettings->stages.size(), size_t(4));
        ASSERT_TRUE(dispatchedSettings->stages[3].paramTestOrigin.has_value());
        ASSERT_TRUE(window->m_trainingActive);
        ASSERT_TRUE(window->m_queueWidget->IsReadOnly());
        ASSERT_EQ(window->m_paramTestingWidget->m_runningPreset, QString("sweep"));
        ASSERT_TRUE(window->ui->saveAndSkipButton->toolTip().contains("abandons"));

        ASSERT_TRUE(window->m_paramTestingWidget->m_runningBuildRoot.empty());
        ASSERT_EQ(window->ParamTestStageText(0), QString("Arm baseline — stage 1 of 2"));
        window->OnStageStarted(3, "example-basic-score", "v2.01");
        ASSERT_EQ(window->m_progressMetricsGroup->title(), QString("Progress: Arm wide — stage 2 of 2"));
        ASSERT_FALSE(window->m_paramTestingWidget->m_runningBuildRoot.empty());

        // A skip of an entry already at its target abandons nothing.
        window->OnStageSkipped(0, "Already at target.");
        ASSERT_TRUE(window->m_queueWidget->m_rows[1]->m_etaLabel->text().isEmpty());

        ForgeSettingsLoadResult abandoned = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, "sweep"));
        ASSERT_TRUE(abandoned.ok);
        abandoned.value.paramTest->arms[1].skipped = true;
        PresetFixture::Save(fixture.agentA, "sweep", abandoned.value);

        window->OnStageSkipped(3, "Arm 'wide' abandoned.");
        ASSERT_EQ(window->m_progressMetricsGroup->title(), QString("Progress"));
        ASSERT_EQ(window->m_queueWidget->m_rows[2]->m_etaLabel->text(), QString("Abandoned"));
        ASSERT_EQ(window->m_queueWidget->m_rows[3]->m_etaLabel->text(), QString("Abandoned"));
        ASSERT_TRUE(window->m_queueWidget->m_rows[1]->m_etaLabel->text().isEmpty());

        const bool benchmarkSetupWritten = false;
        window->OnRunCompleted(benchmarkSetupWritten, "no arm finished");
        window->OnTrainingFinished();
        ASSERT_FALSE(window->m_trainingActive);
        ASSERT_TRUE(window->m_paramTestingWidget->m_runningPreset.isEmpty());
        ASSERT_TRUE(window->ParamTestStageText(0).isEmpty());
        ASSERT_TRUE(window->m_paramTestingWidget->m_statusLabel->text().contains("no arm finished"));

        std::cout << "Param-test run request checks passed.\n";
    }

    static void ParamTestRunCompletionSetsUpTheBenchmark() {
        PresetFixture fixture("ParamDone");
        std::unique_ptr<ParamTestingWidget> widget = MakeParamTestingWidget(fixture, "sweep");

        std::string error;
        ASSERT_TRUE(RocketForge::JsonSaveToFile(ModelBenchmarkSettings{}, widget->m_benchmarkSettingsPath, &error));

        int setupReadyCount = 0;
        int benchmarkRequestCount = 0;
        QObject::connect(widget.get(), &ParamTestingWidget::BenchmarkSetupReady, [&] { ++setupReadyCount; });
        QObject::connect(widget.get(), &ParamTestingWidget::BenchmarkRunRequested, [&] { ++benchmarkRequestCount; });

        widget->m_runBenchmarkCheck->setChecked(true);
        widget->m_benchmarkGamesSpin->setValue(7);
        const bool benchmarkSetupWritten = true;
        widget->RunCompleted(benchmarkSetupWritten, {});

        ASSERT_EQ(setupReadyCount, 1);
        ASSERT_EQ(benchmarkRequestCount, 1);
        const ModelBenchmarkSettingsLoadResult saved = LoadModelBenchmarkSettings(widget->m_benchmarkSettingsPath);
        ASSERT_TRUE(saved.ok);
        ASSERT_EQ(saved.value.maxGamesPerMode, 7);

        widget->m_runBenchmarkCheck->setChecked(false);
        widget->RunCompleted(benchmarkSetupWritten, {});
        ASSERT_EQ(setupReadyCount, 2);
        ASSERT_EQ(benchmarkRequestCount, 1);

        const bool benchmarkRunning = true;
        widget->SetBenchmarkRunning(benchmarkRunning);
        ASSERT_FALSE(widget->m_setupBenchmarkButton->isEnabled());
        widget->SetBenchmarkRunning(!benchmarkRunning);
        ASSERT_TRUE(widget->m_setupBenchmarkButton->isEnabled());

        std::cout << "Param-test completion checks passed.\n";
    }

    static void ParamTestEditsOtherPresetsOfTheRunningBuild() {
        PresetFixture fixture("ParamLock");
        PutParamTestsOnOneBuild(fixture);
        std::unique_ptr<ParamTestingWidget> widget = MakeParamTestingWidget(fixture, "grid");

        ForgeSettings grid = widget->CurrentSettings();
        TrainingBuildLock runLock(ForgeGUI::TrainingBuildRoot(grid));
        widget->SetRunningPreset(QString::fromStdString(fixture.agentA), "sweep");

        // Until the run reports that it holds the lock, a held lock may be another trainer's.
        QString error;
        widget->m_armRows[0].notesEdit->setText("refused before the run starts");
        ASSERT_FALSE(widget->FlushPendingSave(&error));

        widget->SetRunHoldsBuildLock();
        widget->m_armRows[0].notesEdit->setText("edited during the run");
        ASSERT_TRUE(widget->FlushPendingSave(&error));
        const ForgeSettingsLoadResult saved = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, "grid"));
        ASSERT_TRUE(saved.ok);
        ASSERT_EQ(saved.value.paramTest->arms[0].notes, std::string("edited during the run"));

        // With no run of its own, a held lock belongs to another trainer, so the save is refused.
        widget->SetRunningPreset({}, {});
        widget->m_armRows[0].notesEdit->setText("refused edit");
        ASSERT_FALSE(widget->FlushPendingSave(&error));

        std::cout << "Running-build lock checks passed.\n";
    }

    static void ParamTestSaveRefusesADeletedPreset() {
        PresetFixture fixture("ParamGone");
        const fs::path sweepPath = GetPresetSettingsPath(fixture.agentA, "sweep");
        std::unique_ptr<ParamTestingWidget> widget = MakeParamTestingWidget(fixture, "sweep");
        fs::remove(sweepPath);

        widget->m_armRows[0].notesEdit->setText("edit of a deleted preset");
        QString error;
        ASSERT_FALSE(widget->FlushPendingSave(&error));
        ASSERT_TRUE(error.contains("renamed or deleted"));
        ASSERT_FALSE(fs::exists(sweepPath));

        std::cout << "Deleted-preset save checks passed.\n";
    }

    static void TrainingTabDeleteDropsTheParamTestingEdit() {
        PresetFixture fixture("ParamDelete");
        const fs::path sweepPath = GetPresetSettingsPath(fixture.agentA, "sweep");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        ParamTestingWidget& paramTesting = *window->m_paramTestingWidget;
        paramTesting.SetPreset(QString::fromStdString(fixture.agentA), "sweep");
        SelectPresetInPicker(*window, "sweep");

        paramTesting.m_armRows[0].notesEdit->setText("pending when the preset is deleted");
        ASSERT_TRUE(paramTesting.m_saveDebounceTimer->isActive());

        QString error;
        ASSERT_TRUE(window->DeleteCurrentPresetNow(&error));
        ASSERT_EQ(window->CurrentPresetName(), QString("main"));
        ASSERT_FALSE(paramTesting.m_saveDebounceTimer->isActive());
        ASSERT_TRUE(paramTesting.m_presetName.isEmpty());
        ASSERT_EQ(paramTesting.m_presetCombo->findData(QString("sweep")), -1);

        ASSERT_TRUE(paramTesting.FlushPendingSave(&error));
        ASSERT_FALSE(fs::exists(sweepPath));

        std::cout << "Training-tab delete checks passed.\n";
    }

    static void PullReloadsTheParamTestingPreset() {
        PresetFixture fixture("ParamPull");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        ParamTestingWidget& paramTesting = *window->m_paramTestingWidget;
        paramTesting.SetPreset(QString::fromStdString(fixture.agentA), "sweep");
        const QString notStarted = paramTesting.m_armRows[0].stateLabel->text();

        paramTesting.m_armRows[1].notesEdit->setText("pending during the pull");
        RecordSweepProgressBehindTheWidget(fixture);
        window->OnRemoteSyncFinished(ForgeGUI::RemoteSyncKind::Pull, ForgeGUI::RemoteSyncOutcome::Succeeded, 0);

        const std::vector<std::string> baselineIds = {"v1.00", "v1.01"};
        const ForgeSettings shown = paramTesting.CurrentSettings();
        ASSERT_FALSE(paramTesting.m_saveDebounceTimer->isActive());
        ASSERT_TRUE(shown.paramTest->arms[0].segmentIds == baselineIds);
        ASSERT_TRUE(shown.paramTest->arms[1].skipped);
        ASSERT_EQ(shown.paramTest->arms[1].notes, std::string("pending during the pull"));
        ASSERT_TRUE(paramTesting.m_armRows[0].stateLabel->text() != notStarted);

        std::cout << "Pull reload checks passed.\n";
    }

    static void TrainingTabRenameKeepsTheParamTestingPreset() {
        PresetFixture fixture("ParamRename");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        ParamTestingWidget& paramTesting = *window->m_paramTestingWidget;
        paramTesting.SetPreset(QString::fromStdString(fixture.agentA), "sweep");
        SelectPresetInPicker(*window, "sweep");

        paramTesting.m_armRows[0].notesEdit->setText("pending when the preset is renamed");
        ASSERT_TRUE(paramTesting.m_saveDebounceTimer->isActive());

        QString error;
        ASSERT_TRUE(window->RenameCurrentPresetNow("grid", &error));
        ASSERT_EQ(window->CurrentPresetName(), QString("grid"));
        ASSERT_EQ(paramTesting.m_presetName, QString("grid"));
        ASSERT_EQ(paramTesting.m_presetCombo->currentData().toString(), QString("grid"));
        ASSERT_EQ(paramTesting.m_presetCombo->findData(QString("sweep")), -1);
        ASSERT_EQ(paramTesting.m_armRows[0].notesEdit->text(), QString("pending when the preset is renamed"));
        ASSERT_FALSE(fs::exists(GetPresetSettingsPath(fixture.agentA, "sweep")));

        std::cout << "Training-tab rename checks passed.\n";
    }

    static void ParamTestSaveUpdatesTheTrainingTab() {
        PresetFixture fixture("ParamShown");
        PutParamTestsOnOneBuild(fixture);
        fixture.AddBuild(fixture.agentA, "B2");
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        ParamTestingWidget& paramTesting = *window->m_paramTestingWidget;
        paramTesting.SetPreset(QString::fromStdString(fixture.agentA), "sweep");
        SelectPresetInPicker(*window, "sweep");
        ASSERT_EQ(window->CurrentBuildName(), QString("B1"));

        const auto pickBuild = [&paramTesting](const QString& buildName) {
            if (paramTesting.m_buildCombo->findText(buildName) < 0)
                paramTesting.m_buildCombo->addItem(buildName);

            paramTesting.m_buildCombo->setCurrentIndex(paramTesting.m_buildCombo->findText(buildName));
        };

        pickBuild("B2");
        QString error;
        ASSERT_TRUE(paramTesting.FlushPendingSave(&error));
        ASSERT_EQ(window->CurrentBuildName(), QString("B2"));

        // Remote sync flushes both tabs before it reads the preset's file.
        pickBuild("B1");
        ASSERT_TRUE(paramTesting.m_saveDebounceTimer->isActive());
        ASSERT_TRUE(window->m_remoteSyncPanel->FlushSettings());
        ASSERT_FALSE(paramTesting.m_saveDebounceTimer->isActive());
        ASSERT_EQ(window->CurrentBuildName(), QString("B1"));

        const ForgeSettingsLoadResult saved = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, "sweep"));
        ASSERT_TRUE(saved.ok);
        ASSERT_EQ(saved.value.buildName, std::string("B1"));

        std::cout << "Param-test save reaches the Training tab checks passed.\n";
    }

    /**
     * Ticking a skill reference fills its blank MMR cells with the source's own rating, and never replaces a typed value.
     * Given an output folder, also saves a PNG of the picker with the filled row in view.
     */
    static void SkillReferencePickerFillsDefaultMmrOnTick(const QString& output) {
        QTemporaryDir directory;
        ASSERT_TRUE(directory.isValid());
        const fs::path root(directory.path().toStdString());
        const std::string agentName = "ReferenceDefaultsFixture";
        AgentRegistry::RegisterOrReplace(agentName, [agentName, root] {
            std::unique_ptr<Agent> agent = std::make_unique<Agent>();
            agent->agentName = agentName;
            agent->modelPath = root;
            return agent;
        });
        BuildStorage(root, "Main").EnsureBuildExists();

        // A segment whose skill tests have measured 1v1 only.
        BuildStorage trained(root, "Trained");
        trained.EnsureBuildExists();
        TrainingSegmentMetadata segment;
        segment.segmentId = "v1.00";
        segment.stageName = "Stage";
        segment.buildName = "Trained";
        segment.folderName = trained.MakeSegmentFolderName(segment.segmentId, segment.stageName);
        trained.SaveSegment(segment);
        const fs::path checkpoint = trained.SegmentCheckpointsRoot(segment.folderName) / "1000";
        fs::create_directories(checkpoint);
        std::ofstream(checkpoint / "POLICY.lt") << "fixture policy";
        std::ofstream(checkpoint / "RUNNING_STATS.json") << nlohmann::json{
            {RocketForge::MMR_SCALE_KEY, RocketForge::MMR_SCALE_VERSION},
            {"skill_ratings", {{"1v1", {{"mu", 1512.3}, {"sigma", 30.0}}}}},
        };

        const fs::path importedRoot = root / BuildStorage::IMPORTED_MODELS_FOLDER_NAME / "Pack";
        fs::create_directories(importedRoot);
        std::ofstream(importedRoot / "POLICY.lt") << "fixture policy";
        ImportedModelMetadata metadata;
        metadata.folderName = "Pack";
        metadata.defaultReferenceMmr = {{"1v1", 827.f}, {"2v2", 1331.f}};
        SaveImportedModelMetadata(importedRoot, metadata);

        const QString targetAgent = QString::fromStdString(agentName);
        const bool trainingActive = false;
        StaticOpponentSelectionDialog dialog(targetAgent, "Main", trainingActive, nullptr, SelectionPurpose::SkillReferences);
        QTreeWidget* tree = dialog.findChild<QTreeWidget*>();
        ASSERT_TRUE(tree != nullptr);

        // The agent's row with this name, or null; other agents in the checkout can have rows with the same name.
        const auto findRow = [&](const QString& name) -> QTreeWidgetItem* {
            const QList<QTreeWidgetItem*> rows = tree->findItems(name, Qt::MatchExactly | Qt::MatchRecursive);

            for (QTreeWidgetItem* found : rows) {
                const QTreeWidgetItem* top = found;
                while (top->parent())
                    top = top->parent();

                if (top->text(0) == targetAgent)
                    return found;
            }

            return nullptr;
        };

        QTreeWidgetItem* row = findRow("Pack");
        QTreeWidgetItem* trainedRow = findRow("v1.00");
        ASSERT_TRUE(row != nullptr);
        ASSERT_TRUE(trainedRow != nullptr);

        const int skillRatingColumn = 2;
        const int mmr1v1Column = 3;
        const int mmr2v2Column = 4;
        const int mmr3v3Column = 5;
        ASSERT_EQ(row->text(mmr1v1Column), QString());

        row->setCheckState(0, Qt::Checked);
        ASSERT_EQ(row->text(mmr1v1Column), QString("827.0"));
        ASSERT_EQ(row->text(mmr2v2Column), QString("1331.0"));
        ASSERT_EQ(row->text(mmr3v3Column), QString());

        row->setText(mmr1v1Column, "900.0");
        row->setCheckState(0, Qt::Unchecked);
        row->setCheckState(0, Qt::Checked);
        ASSERT_EQ(row->text(mmr1v1Column), QString("900.0"));

        ASSERT_EQ(trainedRow->text(skillRatingColumn), QString("1512.3"));
        ASSERT_EQ(trainedRow->text(mmr1v1Column), QString());
        trainedRow->setCheckState(0, Qt::Checked);
        ASSERT_EQ(trainedRow->text(mmr1v1Column), QString("1512.3"));
        ASSERT_EQ(trainedRow->text(mmr2v2Column), QString());

        // Clearing a cell asks for calibration, so ticking the row again must not fill it back in.
        trainedRow->setText(mmr1v1Column, QString());
        trainedRow->setCheckState(0, Qt::Unchecked);
        trainedRow->setCheckState(0, Qt::Checked);
        ASSERT_EQ(trainedRow->text(mmr1v1Column), QString());

        // A saved reference awaiting calibration is pinned to the checkpoint it was added with,
        // so it isn't offered the latest one's rating.
        const nlohmann::json pending = {
            {"source_agent", agentName},
            {"source_build", "Trained"},
            {"source_stage", "Stage"},
            {"source_version_id", "v1.00"},
            {"skill_ratings", nlohmann::json::object()},
        };
        std::ofstream(BuildStorage(root, "Main").SkillReferencesPath())
            << nlohmann::json{{"schema_version", 1}, {"skill_references", nlohmann::json::array({pending})}};

        const QList<QPushButton*> buttons = dialog.findChildren<QPushButton*>();
        const auto refresh = std::find_if(buttons.begin(), buttons.end(), [](const QPushButton* button) {
            return button->text() == "Refresh";
        });
        ASSERT_TRUE(refresh != buttons.end());
        (*refresh)->click();

        row = findRow("Pack");
        trainedRow = findRow("v1.00");
        ASSERT_TRUE(row != nullptr);
        ASSERT_TRUE(trainedRow != nullptr);
        ASSERT_EQ(trainedRow->checkState(0), Qt::Checked);
        trainedRow->setCheckState(0, Qt::Unchecked);
        trainedRow->setCheckState(0, Qt::Checked);
        ASSERT_EQ(trainedRow->text(mmr1v1Column), QString());
        row->setCheckState(0, Qt::Checked);

        if (!output.isEmpty()) {
            QDir().mkpath(output);
            dialog.show();
            tree->scrollToItem(row, QAbstractItemView::PositionAtCenter);
            QApplication::processEvents();
            ASSERT_TRUE(dialog.grab().save(output + "/skill-references-picker.png"));
        }

        std::cout << "Skill reference default MMR checks passed.\n";
    }

    static void RemoteSyncIsDisabledWhereThereIsNoPowerShell() {
        // On Windows the panel's enabled state follows the selected target and is covered through the main window.
        if (ForgeGUI::RemoteSyncPanel::IsSupported())
            return;

        ForgeGUI::RemoteSyncPanel panel(QDir::currentPath());
        panel.SetTarget("Agent", "Build", "main");
        panel.SetAvailability(true, true);

        // Every control must be disabled, not only the ones that start a sync.
        const auto buttons = panel.findChildren<QPushButton*>();
        ASSERT_FALSE(buttons.isEmpty());
        for (QPushButton* button : buttons) {
            // Cancel stays hidden until a sync runs, so it never offers an action.
            if (!button->isHidden())
                ASSERT_FALSE(button->isEnabled());
        }

        const auto boxes = panel.findChildren<QCheckBox*>();
        ASSERT_FALSE(boxes.isEmpty());
        for (QCheckBox* box : boxes)
            ASSERT_FALSE(box->isEnabled());

        bool reasonShown = false;
        for (QLabel* label : panel.findChildren<QLabel*>())
            reasonShown = reasonShown || label->text().contains("Windows PowerShell");

        ASSERT_TRUE(reasonShown);
        std::cout << "Remote Sync availability checks passed.\n";
    }

    static void RemoteSyncDoesNotStartWithUnsavedEdits() {
        if (!ForgeGUI::RemoteSyncPanel::IsSupported())
            return;

        ForgeGUI::RemoteSyncPanel panel(QDir::currentPath());
        panel.SetTarget("Agent", "Build", "main");
        panel.SetAvailability(true, true);
        panel.SetFlushSettings([] { return false; });

        bool started = false;
        QObject::connect(&panel, &ForgeGUI::RemoteSyncPanel::RunningChanged, &panel, [&] { started = true; });

        int clicked = 0;

        for (QPushButton* button : panel.findChildren<QPushButton*>()) {
            if (button->isHidden())
                continue;

            ASSERT_TRUE(button->isEnabled());
            button->click();
            ++clicked;
        }

        // Pull, push and push image.
        ASSERT_TRUE(clicked == 3);
        ASSERT_FALSE(started);

        bool reasonShown = false;

        for (QLabel* label : panel.findChildren<QLabel*>())
            reasonShown = reasonShown || label->text().contains("could not be saved");

        ASSERT_TRUE(reasonShown);
        std::cout << "Remote Sync unsaved edits checks passed.\n";
    }

    static void ACopiedBuildIsListedUnderItsFoldersName() {
        QTemporaryDir directory;
        ASSERT_TRUE(directory.isValid());
        const fs::path root(directory.path().toStdString());
        const QString agentName = "CopiedBuildFixture";
        AgentRegistry::RegisterOrReplace(agentName.toStdString(), [root] {
            std::unique_ptr<Agent> agent = std::make_unique<Agent>();
            agent->modelPath = root;
            return agent;
        });

        const BuildStorage storage(root, "Main");
        storage.EnsureBuildExists();

        TrainingSegmentMetadata segment;
        segment.segmentId = "v1.00";
        segment.folderName = "v1.00_starter";
        segment.buildName = "Main";
        segment.stageName = "starter";
        storage.SaveSegment(segment);
        fs::copy(root / "Main", root / "Main - Copy", fs::copy_options::recursive);

        ModelCatalog& catalog = ModelCatalog::Instance();
        const qint64 timeoutMs = 10000;
        QElapsedTimer timer;
        timer.start();

        while (catalog.Get(agentName)->storage.builds.size() < 2 && timer.elapsed() < timeoutMs) {
            QApplication::processEvents();
            QThread::msleep(10);
        }

        // Under the original's name, deleting the copy's segment would delete the original's.
        const std::shared_ptr<const ModelCatalogSnapshot> snapshot = catalog.Get(agentName);
        ASSERT_EQ(snapshot->Versions("Main").size(), size_t(1));
        ASSERT_EQ(snapshot->Versions("Main - Copy").size(), size_t(1));

        std::cout << "Copied build checks passed.\n";
    }

    static void CatalogReuse() {
        QTemporaryDir directory;
        ASSERT_TRUE(directory.isValid());
        const fs::path root(directory.path().toStdString());
        const QString agentName = "StorageCatalogFixture";
        AgentRegistry::RegisterOrReplace(agentName.toStdString(), [root] {
            std::unique_ptr<Agent> agent = std::make_unique<Agent>();
            agent->modelPath = root;
            return agent;
        });

        BuildStorage storage(root, "Learning");
        storage.EnsureBuildExists();

        TrainingSegmentMetadata segment;
        segment.segmentId = "v1.00";
        segment.folderName = "v1.00_starter";
        segment.buildName = "Learning";
        segment.stageName = "starter";
        segment.skillStartRatings = {{"1v1", 1234}};
        storage.SaveSegment(segment);
        RocketForgeTests::MakeCheckpointFolder(storage.SegmentCheckpointsRoot(segment.folderName) / "100");
        (void)storage.ListSegments();

        TrainingSegmentMetadata inactive = segment;
        inactive.segmentId = "v2.00";
        inactive.folderName = "v2.00_other";
        inactive.stageName = "other";
        inactive.status = "inactive";
        storage.SaveSegment(inactive);

        ModelCatalog& catalog = ModelCatalog::Instance();
        const auto waitUntil = [&](auto condition) {
            const qint64 timeoutMs = 10000;
            QElapsedTimer timer;
            timer.start();
            while (!condition() && timer.elapsed() < timeoutMs) {
                QApplication::processEvents();
                QThread::msleep(10);
            }

            ASSERT_TRUE(condition());
        };

        // Start cold: the requested Build must survive the asynchronous first scan.
        const bool trainingActive = false;
        VersionManagementDialog versionDialog(agentName, "Learning", {}, trainingActive, {}, {}, {}, {});
        ParamTestingWidget paramTesting;
        paramTesting.FollowTrainingAgent(agentName);
        waitUntil([&] { return versionDialog.m_versions.size() == 2 && paramTesting.m_startSegmentCombo->count() == 1; });
        ASSERT_EQ(versionDialog.CurrentBuildName(), QString("Learning"));
        ASSERT_EQ(paramTesting.CurrentStartSegmentId(), QString("v1.00"));
        ASSERT_TRUE(versionDialog.m_catalog == paramTesting.m_catalog);
        ASSERT_EQ(versionDialog.m_catalog->Versions("Learning").size(), size_t(1));
        ASSERT_EQ(versionDialog.m_catalog->TrainingStages("Learning"), std::vector<std::string>{"starter"});
        ASSERT_EQ(versionDialog.m_catalog->storage.segmentsByBuild.at("Learning").front().skillStartRatings.at("1v1"), 1234);
        waitUntil([&] { return !catalog.IsRefreshing(agentName); });

        int jsonReads = -1;
        int directoryReads = -1;
        const QMetaObject::Connection connection = QObject::connect(&catalog, &ModelCatalog::RefreshCompleted, &versionDialog,
            [&](const QString& agent, int jsonCount, int directoryCount, qint64) {
                if (agent == agentName) {
                    jsonReads = jsonCount;
                    directoryReads = directoryCount;
                }
            });
        catalog.Refresh(agentName);
        waitUntil([&] { return jsonReads >= 0 && !catalog.IsRefreshing(agentName); });
        ASSERT_EQ(jsonReads, 0);
        ASSERT_EQ(directoryReads, 0);

        versionDialog.m_table->setColumnWidth(0, 180);
        const auto snapshot = versionDialog.m_catalog;
        versionDialog.m_stageCombo->setCurrentText("starter");
        ASSERT_EQ(versionDialog.m_versions.size(), size_t(1));
        ASSERT_TRUE(versionDialog.m_catalog == snapshot);
        versionDialog.m_table->selectRow(0);
        const std::string selected = versionDialog.SelectedVersionId();

        // File changes are validated in the worker and both screens receive one snapshot.
        const fs::path autosave = storage.SegmentTempCheckpointsRoot(segment.folderName) / "200";
        RocketForgeTests::MakeCheckpointFolder(autosave);
        ASSERT_TRUE(storage.RecordSavedCheckpoint(segment.segmentId, segment.folderName, 200, autosave));
        catalog.Refresh(agentName);
        waitUntil([&] { return versionDialog.m_versions.front().latestTimesteps == 200; });
        ASSERT_TRUE(versionDialog.m_versions.front().latestIsAutosave);
        ASSERT_EQ(versionDialog.SelectedVersionId(), selected);
        ASSERT_EQ(versionDialog.m_table->columnWidth(0), 180);
        ASSERT_TRUE(versionDialog.m_catalog == paramTesting.m_catalog);
        ASSERT_TRUE(paramTesting.m_startSegmentCombo->currentText().contains("200"));
        ASSERT_EQ(paramTesting.CurrentStartSegmentId(), selected.c_str());

        // A confirmation dialog must not have its selected row replaced under it.
        QDialog modal;
        modal.setModal(true);
        modal.show();
        TrainingSegmentMetadata updated = storage.LoadSegmentByFolderName(segment.folderName).value();
        updated.notes = "new note";
        storage.SaveSegment(updated);
        catalog.Refresh(agentName);
        waitUntil([&] { return catalog.Get(agentName)->Versions("Learning").front().notes == "new note"; });
        ASSERT_TRUE(versionDialog.m_versions.front().notes != "new note");
        modal.close();
        waitUntil([&] { return versionDialog.m_versions.front().notes == "new note"; });
        QObject::disconnect(connection);

        TrainingStageRowWidget teacherRow;
        StageSettings transferSettings;
        transferSettings.stageName = "Learning";
        transferSettings.targetTotalTimesteps = ForgeGUI::DefaultTransferTarget();
        transferSettings.transfer = TransferSettings{};
        transferSettings.transfer->teacherAgent = agentName.toStdString();
        teacherRow.FromStageSettings(transferSettings);
        const auto pinned = teacherRow.ToStageSettings();
        ASSERT_TRUE(fs::equivalent(pinned.transfer->teacherCheckpoint,
            storage.SegmentCheckpointsRoot(segment.folderName) / "100"));
        const auto newer = storage.SegmentCheckpointsRoot(segment.folderName) / "300";
        RocketForgeTests::MakeCheckpointFolder(newer);
        teacherRow.FromStageSettings(pinned);
        ASSERT_EQ(teacherRow.ToStageSettings().transfer->teacherCheckpoint, pinned.transfer->teacherCheckpoint);
        ASSERT_EQ(teacherRow.m_teacherBuild->currentText(), QString("Learning"));
        std::cout << "Shared catalog, cold selection, warm zero-read refresh, live autosaves, and modal selection checks passed.\n";
    }

    static void CatalogSkipsDamagedFiles(const QString& output) {
        QTemporaryDir directory;
        ASSERT_TRUE(directory.isValid());
        const fs::path root(directory.path().toStdString());
        const QString agentName = "DamagedCatalogFixture";
        AgentRegistry::RegisterOrReplace(agentName.toStdString(), [root] {
            std::unique_ptr<Agent> agent = std::make_unique<Agent>();
            agent->modelPath = root;
            return agent;
        });

        BuildStorage storage(root, "Learning");
        storage.EnsureBuildExists();

        for (const char* id : {"v1.00", "v1.01", "v1.02", "v1.03"}) {
            TrainingSegmentMetadata segment;
            segment.segmentId = id;
            segment.folderName = std::string(id) + "_starter";
            segment.buildName = "Learning";
            segment.stageName = "starter";
            storage.SaveSegment(segment);
            RocketForgeTests::MakeCheckpointFolder(storage.SegmentCheckpointsRoot(segment.folderName) / "100");
        }

        // One segment's own file is cut short, another's saved setup is, and a newer checkpoint folder is empty.
        const fs::path damagedSegment = storage.SegmentRoot("v1.01_starter") / "segment.json";
        const std::string wholeSegment = ReadBytes(damagedSegment);
        std::ofstream(damagedSegment) << R"({"segment_id": "v1.01")";
        std::ofstream(storage.SegmentRoot("v1.02_starter") / "training_setup.json") << "[]";

        // This setup is valid JSON whose two simulators contradict each other, which throws while it loads.
        const Agent agent;
        nlohmann::json contradictory;
        contradictory["agent_setup"] = RocketForge::AgentSetupSnapshotToJson(RocketForge::CaptureAgentSetupSnapshot(agent));
        contradictory["agent_setup"]["training_engine_version"] = 2;
        contradictory["engine_version"] = 3;
        std::ofstream(storage.SegmentRoot("v1.03_starter") / "training_setup.json") << contradictory;

        fs::create_directories(storage.SegmentCheckpointsRoot("v1.00_starter") / "200");

        const bool trainingActive = false;
        VersionManagementDialog dialog(agentName, "Learning", {}, trainingActive, {}, {}, {}, {});
        const auto waitUntil = [](auto condition) {
            const qint64 timeoutMs = 10000;
            QElapsedTimer timer;
            timer.start();

            while (!condition() && timer.elapsed() < timeoutMs) {
                QApplication::processEvents();
                QThread::msleep(10);
            }

            ASSERT_TRUE(condition());
        };

        waitUntil([&] { return dialog.m_versions.size() == 3; });
        ASSERT_EQ(dialog.m_catalog->problems.size(), size_t(3));
        ASSERT_TRUE(dialog.m_catalog->ProblemText().contains("v1.01_starter/segment.json"));
        ASSERT_TRUE(dialog.m_catalog->ProblemText().contains("v1.02_starter/training_setup.json"));
        ASSERT_TRUE(dialog.m_catalog->ProblemText().contains("v1.03_starter/training_setup.json"));

        for (const CatalogModel& model : dialog.m_catalog->models)
            ASSERT_EQ(model.setupUnreadable, model.version.id != "v1.00");

        ASSERT_FALSE(dialog.m_unreadableFilesLabel->isHidden());

        for (const RocketForge::SegmentVersionSummary& version : dialog.m_versions)
            ASSERT_EQ(version.latestTimesteps, uint64_t(100));

        if (!output.isEmpty()) {
            ASSERT_TRUE(QDir().mkpath(output));
            ASSERT_TRUE(dialog.grab().save(output + "/file-management-unreadable.png"));
        }

        // The unchanged damaged files still count on a later scan, which doesn't read them again.
        ModelCatalog& catalog = ModelCatalog::Instance();
        waitUntil([&] { return !catalog.IsRefreshing(agentName); });
        catalog.Refresh(agentName);
        waitUntil([&] { return !catalog.IsRefreshing(agentName); });
        ASSERT_EQ(catalog.Get(agentName)->problems.size(), size_t(3));

        // The segment comes back once its file is whole again.
        std::ofstream(damagedSegment) << wholeSegment;
        catalog.Refresh(agentName);
        waitUntil([&] { return dialog.m_versions.size() == 4; });
        ASSERT_EQ(dialog.m_catalog->problems.size(), size_t(2));

        std::cout << "Damaged file checks passed.\n";
    }

    static void ASegmentOfARemovedStageSaysSo() {
        PresetFixture fixture("RemovedStage");
        const fs::path models = fs::path(fixture.directory.path().toStdString()) / fixture.agentA / "Models";
        BuildStorage storage(models, "Learning");
        storage.EnsureBuildExists();

        for (const char* id : {"v1.00", "v1.01"}) {
            TrainingSegmentMetadata segment;
            segment.segmentId = id;
            segment.folderName = std::string(id) + "_gone";
            segment.buildName = "Learning";
            segment.stageName = "stage-removed-from-the-code";
            storage.SaveSegment(segment);
        }

        const bool trainingActive = false;
        VersionManagementDialog dialog(QString::fromStdString(fixture.agentA), "Learning", {}, trainingActive, {}, {}, {}, {});
        const qint64 timeoutMs = 10000;
        QElapsedTimer timer;
        timer.start();

        while (dialog.m_versions.size() < 2 && timer.elapsed() < timeoutMs) {
            QApplication::processEvents();
            QThread::msleep(10);
        }

        ASSERT_EQ(dialog.m_versions.size(), size_t(2));
        dialog.m_table->selectAll();
        ASSERT_EQ(dialog.SelectedRows().size(), size_t(2));

        // One message covers every selected row, and nothing is deleted.
        const QStringList prompts = AnswerPrompts([&] { dialog.DeleteVersion(); }, {"OK"}, {}, {}, {});
        ASSERT_EQ(prompts.size(), 1);
        ASSERT_TRUE(prompts[0].contains("stage-removed-from-the-code"));
        ASSERT_TRUE(fs::exists(storage.SegmentRoot("v1.00_gone")));
        ASSERT_TRUE(fs::exists(storage.SegmentRoot("v1.01_gone")));

        std::cout << "Removed stage checks passed.\n";
    }

    static void RewardTableOpensOnTheQueuesStage(const QString& output) {
        PresetFixture fixture("RewardTable");
        const fs::path models = fs::path(fixture.directory.path().toStdString()) / fixture.agentA / "Models";
        BuildStorage storage(models, "Learning");
        storage.EnsureBuildExists();

        const StageSettings entry = PresetFixture::MakeQueue(fixture.agentA, {1}).stages.front();
        const auto stage = CreateTrainingStage(fixture.agentA, entry.stageName, GlobalSettings{}, entry);
        ASSERT_TRUE(stage != nullptr);

        for (const auto& [id, timesteps] : std::map<std::string, std::string>{{"v1.00", "100"}, {"v1.01", "200"}}) {
            TrainingSegmentMetadata segment;
            segment.segmentId = id;
            segment.folderName = id + "_saved";
            segment.buildName = "Learning";
            segment.stageName = "stage-removed-from-the-code";
            storage.SaveSegment(segment);
            RocketForgeTests::MakeCheckpointFolder(storage.SegmentCheckpointsRoot(segment.folderName) / timesteps);

            RocketForge::TrainingSetupSnapshot saved = RocketForge::MakeTrainingSetupSnapshot(stage.get(), id);
            saved.stageName = segment.stageName;
            const fs::path setupPath = storage.SegmentRoot(segment.folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME;
            ASSERT_TRUE(RocketForge::JsonSaveToFile(saved, setupPath));
        }

        const std::string unsavedVersion;
        const RocketForge::TrainingSetupSnapshot queueSetup = RocketForge::MakeTrainingSetupSnapshot(stage.get(), unsavedVersion);
        TrainingSetupWindow window(queueSetup, {}, "--", "--", "Learning");
        ASSERT_EQ(window.m_snapshot.stageName, entry.stageName);
        ASSERT_EQ(window.m_segmentCombo->count(), 3);
        ASSERT_TRUE(window.m_segmentCombo->currentText().contains(QString::fromStdString(entry.stageName)));

        if (!output.isEmpty())
            ASSERT_TRUE(window.grab().save(output + "/reward-table-queue.png"));

        // A saved segment opens even though its stage is gone, and the queue's stage can be picked again.
        window.m_segmentCombo->setCurrentIndex(window.m_segmentCombo->findData("v1.01"));
        ASSERT_EQ(window.m_versionId, QString("v1.01"));
        ASSERT_EQ(window.m_snapshot.stageName, std::string("stage-removed-from-the-code"));
        window.m_segmentCombo->setCurrentIndex(0);
        ASSERT_EQ(window.m_snapshot.stageName, entry.stageName);

        // A build without saved setups shows none, instead of keeping the last one on screen.
        BuildStorage(models, "Untrained").EnsureBuildExists();
        const auto saved =
            RocketForge::LoadTrainingSetupSnapshot(storage.SegmentRoot("v1.01_saved") / RocketForge::TrainingSetupSnapshot::FILE_NAME);
        ASSERT_TRUE(saved.has_value());
        TrainingSetupWindow savedWindow(*saved, "v1.01", "--", "--", "Learning");
        ASSERT_FALSE(savedWindow.m_snapshot.rewards.empty());
        savedWindow.m_buildCombo->setCurrentText("Untrained");
        ASSERT_TRUE(savedWindow.m_snapshot.rewards.empty());
        ASSERT_TRUE(savedWindow.m_titleLabel->text().contains("no saved setup"));

        std::cout << "Reward table checks passed.\n";
    }

    static void PickingABenchmarkAgentLeavesTheTrainingAgent() {
        PresetFixture fixture("BenchmarkAgent");
        const std::string appState = ReadBytes(GetAppStatePath());
        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        ModelBenchmarkWidget& benchmark = *window->m_modelBenchmarkWidget;
        const int other = benchmark.m_agentCombo->findText(QString::fromStdString(fixture.agentB));
        ASSERT_TRUE(other >= 0);
        benchmark.m_agentCombo->setCurrentIndex(other);
        benchmark.SavePersistedSetup();

        ASSERT_EQ(benchmark.CurrentAgentName(), QString::fromStdString(fixture.agentB));
        ASSERT_EQ(window->m_currentAgent, QString::fromStdString(fixture.agentA));
        ASSERT_EQ(LoadLastSelectedAgent(fixture.appStatePath), fixture.agentA);
        ASSERT_EQ(ReadBytes(GetAppStatePath()), appState);

        benchmark.m_stochasticKickoffCheck->setChecked(false);
        ASSERT_TRUE(benchmark.m_setupSummaryLabel->text().contains("Deterministic kickoff"));
        benchmark.m_stochasticKickoffCheck->setChecked(true);
        ASSERT_TRUE(benchmark.m_setupSummaryLabel->text().contains("Stochastic kickoff (0.70)"));

        std::cout << "Benchmark agent checks passed.\n";
    }

    static void MultiModeExportWidgetsValidateAndBuildSpecs() {
        const std::vector<ExportSegmentChoice> segments = {
            {"Soccar1v1",
             "v1.00",
             "example-basic-score",
             150'000'000,
             RocketSim::GameMode::SOCCAR,
             1,
             "Soccar1v1 / v1.00 - example-basic-score (150.0M, Soccar <=1v1)"},
            {"Soccar2v2",
             "v2.00",
             "example-basic-score",
             320'000'000,
             RocketSim::GameMode::SOCCAR,
             2,
             "Soccar2v2 / v2.00 - example-basic-score (320.0M, Soccar <=2v2)"},
            {"AllModes",
             "v3.00",
             "example-basic-score",
             600'000'000,
             RocketSim::GameMode::SOCCAR,
             3,
             "AllModes / v3.00 - example-basic-score (600.0M, Soccar <=3v3)"},
            {"Hoops2v2",
             "v1.00",
             "example-basic-score",
             210'000'000,
             RocketSim::GameMode::HOOPS,
             2,
             "Hoops2v2 / v1.00 - example-basic-score (210.0M, Hoops <=2v2)"},
        };

        // Single selection starts with one default route row and stays single-mode in SubmittalExportDialog by default.
        RocketForgeTraining::SubmittalBotMetadata defaults = {};
        defaults.name = "Example MultiBot";
        defaults.agentId = "RocketForge/ExampleMultiBot";
        defaults.developer = "RocketForge";

        const bool startSingleMode = false;
        SubmittalExportDialog singleDialog(defaults, segments, {{"Soccar1v1", "v1.00"}}, startSingleMode);
        ASSERT_TRUE(!singleDialog.IsMultiModeEnabled());
        ASSERT_EQ(singleDialog.RoutingWidget()->RouteRowCount(), 1);

        // Toggling multi-mode on exposes routing; multiple pre-selected segments seed one row each and pick largest maxTeamSize as fallback.
        const bool startMultiMode = true;
        SubmittalExportDialog
            multiDialog(defaults, segments, {{"Soccar1v1", "v1.00"}, {"Soccar2v2", "v2.00"}, {"AllModes", "v3.00"}}, startMultiMode);
        ASSERT_TRUE(multiDialog.IsMultiModeEnabled());
        ASSERT_EQ(multiDialog.RoutingWidget()->RouteRowCount(), 3);

        QString validationError;
        ASSERT_TRUE(multiDialog.RoutingWidget()->Validate(validationError));
        const RocketForgeTraining::MultiModeExportSpec spec = multiDialog.RoutingSpec();
        ASSERT_EQ(spec.defaultSegment.buildName, std::string("AllModes"));
        ASSERT_EQ(spec.routes.size(), size_t(3));
        ASSERT_EQ(spec.routes[0].ownTeamSize, 1);
        ASSERT_EQ(spec.routes[1].ownTeamSize, 2);
        ASSERT_EQ(spec.routes[2].ownTeamSize, 3);

        // Duplicate routes are rejected by validation.
        multiDialog.RoutingWidget()->AddRouteRow(RocketSim::GameMode::SOCCAR, "1v1", {"Soccar1v1", "v1.00"});
        ASSERT_TRUE(!multiDialog.RoutingWidget()->Validate(validationError));
        ASSERT_TRUE(validationError.contains("duplicates"));

        // Adding a 3v3 route on a maxTeamSize=1 segment is caught by validation.
        SubmittalExportDialog badTeamSizeDialog(defaults, segments, {{"Soccar1v1", "v1.00"}}, startMultiMode);
        badTeamSizeDialog.RoutingWidget()->AddRouteRow(RocketSim::GameMode::SOCCAR, "3v3", {"Soccar1v1", "v1.00"});
        ASSERT_TRUE(!badTeamSizeDialog.RoutingWidget()->Validate(validationError));
        ASSERT_TRUE(validationError.contains("max team size"));

        // Switching Existing back to "New Multi-Mode Export" restores the initial name and routes.
        RocketForgeTraining::LocalMultiModeRLBotExportInfo existing = {};
        existing.exportName = "SavedCombo";
        existing.spec.defaultSegment = {"Hoops2v2", "v1.00"};
        existing.spec.routes = {{RocketSim::GameMode::HOOPS, 2, 2, {"Hoops2v2", "v1.00"}}};

        RLBotMultiModeExportDialog localDialog("example-agent", segments, {{"Soccar1v1", "v1.00"}}, {existing}, nullptr);
        ASSERT_TRUE(localDialog.ExistingExportCombo() != nullptr);
        ASSERT_EQ(localDialog.ExportName(), QString("example-agent Multi-Mode"));
        localDialog.ExistingExportCombo()->setCurrentIndex(1);
        ASSERT_EQ(localDialog.ExportName(), QString("SavedCombo"));
        ASSERT_EQ(localDialog.ExportSpec().defaultSegment.buildName, std::string("Hoops2v2"));
        localDialog.ExistingExportCombo()->setCurrentIndex(0);
        ASSERT_EQ(localDialog.ExportName(), QString("example-agent Multi-Mode"));
        ASSERT_EQ(localDialog.ExportSpec().defaultSegment.buildName, std::string("Soccar1v1"));

        // Loading a spec referencing a deleted segment surfaces an inline warning instead of failing silently.
        RocketForgeTraining::MultiModeExportSpec staleSpec = {};
        staleSpec.defaultSegment = {"DeletedBuild", "v9.99"};
        staleSpec.routes = {{RocketSim::GameMode::SOCCAR, 1, 1, {"DeletedBuild", "v9.99"}}};
        const QStringList missing = localDialog.RoutingWidget()->LoadSpec(staleSpec);
        ASSERT_EQ(missing.size(), 2);
        ASSERT_TRUE(localDialog.RoutingWidget()->MissingSegmentsWarning().contains("DeletedBuild/v9.99"));

        // VersionManagementDialog split button adapts cleanly to 0, 1, 2+, and active training rows.
        PresetFixture versionFixture("VersionSplitBtn");
        const fs::path agentModelsRoot = fs::path(versionFixture.directory.path().toStdString()) / versionFixture.agentA / "Models";
        auto addSegment = [&](const std::string& buildName, const std::string& segmentId, uint64_t steps) {
            BuildStorage storage(agentModelsRoot, buildName);
            storage.EnsureBuildExists();
            TrainingSegmentMetadata seg = {};
            seg.segmentId = segmentId;
            seg.stageName = "example-basic-score";
            seg.folderName = storage.MakeSegmentFolderName(segmentId, seg.stageName);
            seg.buildName = buildName;
            seg.branchName = "main";
            seg.status = "active";
            storage.SaveSegment(seg);
            const fs::path cpDir = storage.SegmentCheckpointsRoot(seg.folderName) / std::to_string(steps);
            RocketForgeTests::MakeCheckpointFolder(cpDir);
            storage.RecordSavedCheckpoint(seg.segmentId, seg.folderName, steps, cpDir);
        };
        addSegment("Soccar1v1", "v1.00", 150'000'000);
        addSegment("Soccar2v2", "v1.00", 320'000'000);

        const bool trainingInactive = false;
        VersionManagementDialog vmDialog(
            QString::fromStdString(versionFixture.agentA),
            QString(),
            QString(),
            trainingInactive,
            QString(),
            QString(),
            QString(),
            QString(),
            nullptr
        );
        {
            const qint64 timeoutMs = 10000;
            QElapsedTimer timer;
            timer.start();
            while (vmDialog.m_table->rowCount() < 2 && timer.elapsed() < timeoutMs) {
                QApplication::processEvents();
                QThread::msleep(10);
            }
        }
        ASSERT_EQ(vmDialog.m_table->rowCount(), 2);

        // Single row selected -> unchanged single-model button text.
        vmDialog.m_table->clearSelection();
        vmDialog.m_table->selectRow(0);
        ASSERT_TRUE(vmDialog.m_rlbotBtn->isEnabled());
        ASSERT_EQ(vmDialog.m_rlbotBtn->text(), QString("Export to RLBot"));
        ASSERT_TRUE(vmDialog.m_rlbotMultiModeAction->isEnabled());
        ASSERT_TRUE(vmDialog.m_rlbotBatchSeparateAction->isEnabled());
        ASSERT_EQ(vmDialog.m_rlbotBatchSeparateAction->text(), QString("Export Selected Separately"));

        // Two rows selected -> Multi-Mode RLBot... button text.
        vmDialog.m_table->selectAll();
        ASSERT_TRUE(vmDialog.m_rlbotBtn->isEnabled());
        ASSERT_EQ(vmDialog.m_rlbotBtn->text(), QString("Multi-Mode RLBot..."));
        ASSERT_TRUE(vmDialog.m_rlbotBatchSeparateAction->isEnabled());

        // Active training row selected -> read-only multi-mode remains accessible while segment mutations lock out.
        vmDialog.m_table->clearSelection();
        vmDialog.m_table->selectRow(0);
        const bool trainingRunning = true;
        vmDialog.SetTrainingContext(
            trainingRunning,
            QString::fromStdString(versionFixture.agentA),
            QString::fromStdString(vmDialog.m_versionBuildNames[0]),
            QString::fromStdString(vmDialog.m_versionStageNames[0]),
            QString::fromStdString(vmDialog.m_versions[0].id)
        );
        ASSERT_TRUE(vmDialog.m_rlbotBtn->isEnabled());
        ASSERT_EQ(vmDialog.m_rlbotBtn->text(), QString("Multi-Mode RLBot..."));
        ASSERT_TRUE(vmDialog.m_rlbotMultiModeAction->isEnabled());
        ASSERT_FALSE(vmDialog.m_rlbotBatchSeparateAction->isEnabled());

        // Clearing selection still keeps multi-mode export accessible.
        vmDialog.m_table->clearSelection();
        ASSERT_TRUE(vmDialog.m_rlbotBtn->isEnabled());
        ASSERT_EQ(vmDialog.m_rlbotBtn->text(), QString("Multi-Mode RLBot..."));

        std::cout << "Multi-mode export widget validation checks passed.\n";
    }

    /** Pictures rows with overrides: a queue with their tags, a row on the stage defaults, and one with everything overridden. */
    static void SaveOverrideRowPictures(const PresetFixture& fixture, const QString& output, int rowWidth) {
        const auto save = [&](QWidget& widget, const QString& name) {
            QApplication::processEvents();
            widget.resize(rowWidth, widget.sizeHint().height());
            QApplication::processEvents();
            ASSERT_TRUE(widget.grab().save(output + QString("/%1-%2.png").arg(name).arg(rowWidth)));
            ASSERT_EQ(widget.width(), rowWidth);
        };

        std::vector<StageSettings> stages = PresetFixture::MakeQueue(fixture.agentA, {1500, 2000, 3000, 4000}).stages;
        stages[1].parameterOverrides = {EnvironmentOverride("Team Sizes", "1v1")};
        stages[2].parameterOverrides = {
            EnvironmentOverride("Team Sizes", "1v1 x1, 2v2 x0.5"),
            EnvironmentOverride("Game Mode", "Hoops"),
            MakeOverride(StageParameterOverrideKind::Hyperparameter, "Training", "Epochs", "4"),
            MakeOverride(StageParameterOverrideKind::Hyperparameter, "Training", "Batch Size", "100000"),
        };

        StageSettings transferStage = stages[2];
        transferStage.targetTotalTimesteps = 250 * OneMillion;
        transferStage.transfer = TransferSettings{};
        transferStage.transfer->teacherAgent = fixture.agentB;
        stages.insert(stages.begin(), transferStage);
        const StageSettings& defaultStage = stages[1];
        const StageSettings& customStage = stages[3];

        TrainingQueueWidget queue;
        queue.SetAgentName(QString::fromStdString(fixture.agentA));
        queue.SetBuildName("Main");
        queue.SetStages(stages);
        for (TrainingStageRowWidget* row : queue.m_rows) {
            row->UpdateLiveTotalTimesteps(1'234 * OneMillion);
            row->UpdateEtaText("ETA: ~99m 59s");
        }

        queue.show();
        save(queue, "queue-overrides");

        for (const auto& [name, stage] : {std::pair{"train-on-default", defaultStage}, std::pair{"train-on-custom", customStage}}) {
            TrainingStageRowWidget row;
            row.SetAgentName(QString::fromStdString(fixture.agentA));
            row.FromStageSettings(stage);
            row.m_expandButton->setChecked(true);
            row.OnExpandToggled();
            row.show();
            save(row, name);

            if (stage.parameterOverrides.empty())
                continue;

            row.m_trainOnGroup->m_otherOverridesButton->setChecked(true);
            row.m_trainOnGroup->m_customTeamSizesEdit->setText("4v4");
            save(row, "train-on-more");
        }
    }

    /** Pictures the Training tab with a row expanded and an option of every section set, so the order of their colors shows. */
    static void SaveSectionColorPicture(MainWindow& window, const PresetFixture& fixture, const QString& output) {
        const std::vector<StageSettings> stagesBefore = window.m_queueWidget->Stages();
        const QSize sizeBefore = window.size();

        std::vector<StageSettings> stages = PresetFixture::MakeQueue(fixture.agentA, {1500}).stages;
        stages[0].parameterOverrides = {EnvironmentOverride("Team Sizes", "2v2"), EnvironmentOverride("Game Mode", "Hoops")};
        stages[0].warmStartPolicy = true;
        stages[0].keepRunId = true;
        window.m_queueWidget->SetStages(stages);

        TrainingStageRowWidget* row = window.m_queueWidget->m_rows[0];
        row->m_expandButton->setChecked(true);
        row->OnExpandToggled();

        // Tall enough for the whole row without scrolling.
        window.resize(1800, 1300);
        QApplication::processEvents();
        QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete); // The rows shown before.
        ASSERT_TRUE(window.grab().save(output + "/training-section-colors.png"));

        window.m_queueWidget->SetStages(stagesBefore);
        window.resize(sizeBefore);
        QApplication::processEvents();
        QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete); // The expanded row, which would show in the next picture.
    }

    /**
     * Saves PNGs of the Training and Param Testing tabs at a narrow and a wide window size, for checking layout by eye.
     * Runs only when the exe is given an output folder; it checks nothing itself.
     */
    static void Snapshots(const QString& output) {
        PresetFixture fixture("Snapshot");
        const fs::path checkpoint = MakeTeacherCheckpoint(fixture);

        // Seed two saved segments on agentA so the File Management tab renders enabled controls and multi-select states.
        {
            const fs::path agentAModels = fs::path(fixture.directory.path().toStdString()) / fixture.agentA / "Models";
            for (const auto& [buildName, steps] : std::vector<std::pair<std::string, uint64_t>>{
                     {"Soccar1v1", 150'000'000},
                     {"Soccar2v2", 320'000'000},
                 }) {
                BuildStorage storage(agentAModels, buildName);
                storage.EnsureBuildExists();
                TrainingSegmentMetadata seg = {};
                seg.segmentId = "v1.00";
                seg.stageName = "example-basic-score";
                seg.folderName = storage.MakeSegmentFolderName(seg.segmentId, seg.stageName);
                seg.buildName = buildName;
                seg.branchName = "main";
                seg.status = "active";
                storage.SaveSegment(seg);
                const fs::path cpDir = storage.SegmentCheckpointsRoot(seg.folderName) / std::to_string(steps);
                RocketForgeTests::MakeCheckpointFolder(cpDir);
                storage.RecordSavedCheckpoint(seg.segmentId, seg.folderName, steps, cpDir);
            }
        }

        ForgeSettings snapshotTest = PresetFixture::MakeParamTest(fixture.agentA);
        snapshotTest.paramTest->chain = {
            {"example-basic-score", 250 * OneMillion},
            {"example-basic-score", 500 * OneMillion},
            {"example-basic-score", 1500 * OneMillion}
        };
        snapshotTest.paramTest->arms[1].notes = "wider policy";
        PresetFixture::Save(fixture.agentA, "snapshot", snapshotTest);

        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        window->m_paramTestingWidget->SetPreset(QString::fromStdString(fixture.agentA), "snapshot");
        window->show();
        QDir().mkpath(output);

        const fs::path machineSettingsPath = fs::path(fixture.directory.path().toStdString()) / "forge_machine_settings.json";
        MachineSettingsDialog machineDialog(QString::fromStdString(fixture.agentA), {"example-basic-score"}, machineSettingsPath, nullptr);
        ASSERT_TRUE(machineDialog.m_editor->SelectChoice("Training", "Micro Batch Size"));
        machineDialog.m_editor->m_valueEdit->setText("50000");
        machineDialog.m_editor->m_addButton->click();
        machineDialog.show();
        QApplication::processEvents();
        ASSERT_TRUE(machineDialog.grab().save(output + "/machine-settings.png"));
        ASSERT_TRUE(machineDialog.m_editor->SelectChoice("Environment", "Performance Cores Only"));
        ASSERT_TRUE(machineDialog.grab().save(output + "/machine-settings-performance-cores.png"));
        ASSERT_TRUE(machineDialog.m_editor->SelectChoice("Environment", "Collection Threads"));
        ASSERT_TRUE(machineDialog.grab().save(output + "/machine-settings-collection-threads.png"));
        machineDialog.hide();

        // The window can't shrink below its minimum size, so each render checks that it got the size it names.
        auto save = [&](const QString& name, const QSize& size) {
            QApplication::processEvents();
            ASSERT_EQ(window->size(), size);
            ASSERT_TRUE(window->grab().save(output + QString("/%1-%2x%3.png").arg(name).arg(size.width()).arg(size.height())));
        };

        // The queue's width in the main window at its minimum size, and with the window's divider dragged wide.
        for (const int rowWidth : {930, 1600})
            SaveOverrideRowPictures(fixture, output, rowWidth);

        const int trainingTab = 0;
        const int paramTestingTab = 3;
        window->m_modeSelector->setCurrentIndex(trainingTab);
        SaveSectionColorPicture(*window, fixture, output);

        for (const QSize size : {window->minimumSize(), QSize(1800, 1000)}) {
            window->resize(size);

            window->m_modeSelector->setCurrentIndex(trainingTab);
            save("training", size);

            StageSettings transferStage;
            transferStage.stageName = "example-basic-score";
            transferStage.targetTotalTimesteps = 250 * OneMillion;
            transferStage.transfer = TransferSettings{};
            transferStage.transfer->teacherAgent = fixture.agentB;
            transferStage.transfer->teacherCheckpoint = checkpoint.string();

            TrainingStageRowWidget row;
            row.resize(size.width() - 80, 100);
            row.FromStageSettings(transferStage);
            ASSERT_TRUE(row.IsTransfer());
            ASSERT_TRUE(row.m_teacherForm->isHidden() == false);
            ASSERT_EQ(row.m_teacherBuild->currentText(), QString("Main"));
            ASSERT_TRUE(row.m_teacherSegment->currentText().contains("v1.00"));
            ASSERT_TRUE(fs::equivalent(row.ToStageSettings().transfer->teacherCheckpoint, checkpoint));
            row.show();
            QApplication::processEvents();
            row.resize(size.width() - 80, row.sizeHint().height());
            QApplication::processEvents();
            ASSERT_TRUE(row.ToStageSettings().transfer.has_value());
            ASSERT_TRUE(row.m_targetSpin->isVisible() && row.m_targetSpin->isEnabled());
            ASSERT_TRUE(row.ToStageSettings().targetTotalTimesteps == 250'000'000);
            ASSERT_TRUE(row.grab().save(output + QString("/transfer-row-collapsed-%1.png").arg(size.width())));

            row.m_expandButton->setChecked(true);
            row.OnExpandToggled();
            QApplication::processEvents();
            row.resize(size.width() - 80, row.sizeHint().height());
            QApplication::processEvents();
            auto* teacherGroup = row.findChild<QGroupBox*>("stageTeacherGroup");
            ASSERT_TRUE(teacherGroup && teacherGroup->isAncestorOf(row.m_teacherForm));
            ASSERT_TRUE(row.m_teacherForm->isVisible());
            auto* hintLabel = row.findChild<QLabel*>("transferTargetHint");
            ASSERT_TRUE(hintLabel->mapTo(&row, QPoint(0, 0)).x() == row.m_targetSpin->mapTo(&row, QPoint(0, 0)).x());
            ASSERT_TRUE(teacherGroup->y() < row.m_bootstrapGroup->y());
            ASSERT_TRUE(row.grab().save(output + QString("/transfer-row-expanded-%1.png").arg(size.width())));

            // A transfer stopped partway offers to continue its own segment.
            StageSettings stoppedStage = transferStage;
            FlipBootstrapToContinueExisting(stoppedStage, "v5.55");
            row.FromStageSettings(stoppedStage);
            ASSERT_TRUE(row.m_bootstrapContinueRadio->isVisible() && row.m_bootstrapContinueRadio->isChecked());
            QApplication::processEvents();
            row.resize(size.width() - 80, row.sizeHint().height());
            QApplication::processEvents();
            ASSERT_TRUE(row.grab().save(output + QString("/transfer-row-stopped-%1.png").arg(size.width())));

            // A target short of the fade shows how much of the episodes the student plays.
            transferStage.targetTotalTimesteps = 300 * OneMillion;
            row.FromStageSettings(transferStage);
            ASSERT_TRUE(row.m_targetSpin->text() == "300.00M");
            QApplication::processEvents();
            row.resize(size.width() - 80, row.sizeHint().height());
            QApplication::processEvents();
            ASSERT_TRUE(row.grab().save(output + QString("/transfer-row-short-target-%1.png").arg(size.width())));

            auto unlimited = row.ToStageSettings();
            unlimited.targetTotalTimesteps = 0;
            row.FromStageSettings(unlimited);
            ASSERT_TRUE(row.m_targetSpin->text() == "No limit");
            ASSERT_TRUE(row.ToStageSettings().EffectiveTarget() == UINT64_MAX);
            QApplication::processEvents();
            row.resize(size.width() - 80, row.sizeHint().height());
            QApplication::processEvents();
            ASSERT_TRUE(row.grab().save(output + QString("/transfer-row-no-limit-%1.png").arg(size.width())));

            unlimited.targetTotalTimesteps = 350'000'003;
            row.FromStageSettings(unlimited);
            ASSERT_TRUE(row.m_targetSpin->text() == "350.000003M");
            ASSERT_TRUE(row.ToStageSettings().targetTotalTimesteps == 350'000'003);

            TrainingQueueWidget queue;
            queue.SetAgentName(QString::fromStdString(fixture.agentA));
            queue.SetStages(PresetFixture::MakeQueue(fixture.agentA, {1500, 2000, 3000}).stages);
            queue.resize(size.width() - 80, 100);
            queue.show();
            queue.resize(size.width() - 80, 100);
            QApplication::processEvents();
            ASSERT_TRUE(queue.grab().save(output + QString("/queue-no-transfer-%1x%2.png").arg(size.width()).arg(size.height())));

            queue.m_addTransferButton->click();
            QApplication::processEvents();
            queue.resize(size.width() - 80, queue.sizeHint().height());
            QApplication::processEvents();
            ASSERT_TRUE(queue.grab().save(output + QString("/queue-with-transfer-%1x%2.png").arg(size.width()).arg(size.height())));

            queue.SetStages({});
            QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
            QApplication::processEvents();
            queue.resize(size.width() - 80, queue.sizeHint().height());
            QApplication::processEvents();
            ASSERT_TRUE(queue.grab().save(output + QString("/queue-empty-%1x%2.png").arg(size.width()).arg(size.height())));

            TrainingStageRowWidget normalRow;
            normalRow.resize(size.width() - 80, 100);
            normalRow.m_expandButton->setChecked(true);
            normalRow.OnExpandToggled();
            normalRow.show();
            QApplication::processEvents();
            normalRow.resize(size.width() - 80, normalRow.sizeHint().height());
            normalRow.m_staticOpponentsCheck->setChecked(true);
            ASSERT_TRUE(normalRow.grab().save(output + QString("/static-opponents-ticked-%1.png").arg(size.width())));

            window->m_modeSelector->setCurrentIndex(paramTestingTab);
            save("param-testing", size);

            window->m_paramTestingWidget->m_chainRows[0].detailsButton->setChecked(true);
            save("param-testing-expanded", size);
            window->m_paramTestingWidget->m_chainRows[0].detailsButton->setChecked(false);

            const int fileManagementTab = 5;
            window->m_modeSelector->setCurrentIndex(fileManagementTab);
            if (window->m_fileManagementWidget) {
                window->m_fileManagementWidget->m_buildCombo->setCurrentIndex(0);
                const qint64 timeoutMs = 10000;
                QElapsedTimer timer;
                timer.start();
                while (window->m_fileManagementWidget->m_table->rowCount() < 2 && timer.elapsed() < timeoutMs) {
                    QApplication::processEvents();
                    QThread::msleep(10);
                }
            }
            if (window->m_fileManagementWidget && window->m_fileManagementWidget->m_table->rowCount() >= 2) {
                window->m_fileManagementWidget->m_table->clearSelection();
                window->m_fileManagementWidget->m_table->selectRow(0);
            }
            save("file-management", size);

            if (window->m_fileManagementWidget && window->m_fileManagementWidget->m_table->rowCount() >= 2) {
                window->m_fileManagementWidget->m_table->selectAll();
                save("file-management-multi-select", size);
            }
        }

        const std::vector<ExportSegmentChoice> snapshotSegments = {
            {"Soccar1v1",
             "v1.00",
             "example-basic-score",
             150'000'000,
             RocketSim::GameMode::SOCCAR,
             1,
             "Soccar1v1 / v1.00 - example-basic-score (150.0M, Soccar <=1v1)"},
            {"Soccar2v2",
             "v2.00",
             "example-basic-score",
             320'000'000,
             RocketSim::GameMode::SOCCAR,
             2,
             "Soccar2v2 / v2.00 - example-basic-score (320.0M, Soccar <=2v2)"},
            {"AllModes",
             "v3.00",
             "example-basic-score",
             1'500'000'000,
             RocketSim::GameMode::SOCCAR,
             3,
             "AllModes / v3.00 - example-basic-score (1.50B, Soccar <=3v3)"},
            {"Hoops2v2",
             "v1.00",
             "example-basic-score",
             210'000'000,
             RocketSim::GameMode::HOOPS,
             2,
             "Hoops2v2 / v1.00 - example-basic-score (210.0M, Hoops <=2v2)"},
        };

        RocketForgeTraining::LocalMultiModeRLBotExportInfo existingSnapshotExport = {};
        existingSnapshotExport.exportName = "Soccar + Hoops Combo";
        existingSnapshotExport.spec.defaultSegment = {"AllModes", "v3.00"};
        existingSnapshotExport.spec.routes = {
            {RocketSim::GameMode::SOCCAR, 1, 1, {"Soccar1v1", "v1.00"}},
            {RocketSim::GameMode::HOOPS, 2, 2, {"Hoops2v2", "v1.00"}},
        };

        RLBotMultiModeExportDialog localMultiDialog(
            "example-agent",
            snapshotSegments,
            {{"Soccar1v1", "v1.00"}, {"Soccar2v2", "v2.00"}, {"Hoops2v2", "v1.00"}},
            {existingSnapshotExport},
            nullptr
        );
        localMultiDialog.RoutingWidget()->AddRouteRow(RocketSim::GameMode::SOCCAR, "1vX", {"AllModes", "v3.00"});
        localMultiDialog.show();
        QApplication::processEvents();
        ASSERT_TRUE(localMultiDialog.grab().save(output + "/rlbot-multi-mode-export.png"));
        localMultiDialog.hide();

        RocketForgeTraining::SubmittalBotMetadata submittalDefaults = {};
        submittalDefaults.name = "Example Multi-Mode Bot";
        submittalDefaults.agentId = "RocketForge/ExampleMultiModeBot";
        submittalDefaults.developer = "RocketForge";
        submittalDefaults.description = "Selects specialized models per game mode and team size.";
        submittalDefaults.tags = {"1v1", "2v2", "hoops"};

        const bool snapshotStartSingle = false;
        SubmittalExportDialog
            submittalSingleDialog(submittalDefaults, snapshotSegments, {{"AllModes", "v3.00"}}, snapshotStartSingle, nullptr);
        submittalSingleDialog.show();
        QApplication::processEvents();
        ASSERT_TRUE(submittalSingleDialog.grab().save(output + "/submittal-export-single.png"));
        const bool enableMultiMode = true;
        submittalSingleDialog.SetMultiModeEnabled(enableMultiMode);
        submittalSingleDialog.RoutingWidget()->AddRouteRow(RocketSim::GameMode::SOCCAR, "2v2", {"Soccar2v2", "v2.00"});
        submittalSingleDialog.RoutingWidget()->AddRouteRow(RocketSim::GameMode::SOCCAR, "1vX", {"AllModes", "v3.00"});
        submittalSingleDialog.RoutingWidget()->AddRouteRow(RocketSim::GameMode::HOOPS, "2v2", {"Hoops2v2", "v1.00"});
        QApplication::processEvents();
        ASSERT_TRUE(submittalSingleDialog.grab().save(output + "/submittal-export-multi-mode.png"));
        submittalSingleDialog.hide();

        std::cout << "Snapshots saved to " << output.toStdString() << ".\n";
    }

    static void Run(const QString& output) {
        // The benchmark tab persists its setup once the event loop runs, which this test's layout checks do.
        // Declared before the window so the window's destructor still has the directory to save into.
        QTemporaryDir persistence;
        ASSERT_TRUE(persistence.isValid());

        const bool loadSettings = false;
        MainWindow window(nullptr, loadSettings);
        window.m_saveDebounceTimer->stop();

        const fs::path persistenceRoot(persistence.path().toStdString());
        window.m_appStatePath = persistenceRoot / "forge_app_state.json";
        window.m_modelBenchmarkWidget->m_settingsPath = persistenceRoot / "forge_model_benchmark_settings.json";

        const bool savePreference = false;
        window.SetColorsEnabled(true, savePreference);

        auto line = [&](const QString& value) { window.m_parser->ProcessLine(value); };
        auto report = [&](RocketForge::Report values, const std::vector<std::string>& keys) {
            std::ostringstream text;
            std::streambuf* capture = std::cout.rdbuf(text.rdbuf());
            values.Display(keys);
            std::cout.rdbuf(capture);
            ASSERT_TRUE(text.str().find("[Training metrics]") != std::string::npos);

            for (const QString& value : QString::fromStdString(text.str()).split('\n'))
                line(value);
        };

        QTemporaryDir temporary;
        ASSERT_TRUE(temporary.isValid());
        BuildStorage storage(fs::path(temporary.path().toStdString()), "Learning");
        TrainingSegmentMetadata segment;
        segment.segmentId = "v1.01";
        segment.folderName = "v1.01_starter";
        segment.startTimestep = 100;
        segment.sourceCheckpointPath = "removed/100";
        segment.skillStartRatings = {{"1v1", 2100}, {"2v2", 2500}};
        storage.SaveSegment(segment);

        const fs::path saved = storage.SegmentTempCheckpointsRoot(segment.folderName) / "500";
        fs::create_directories(saved);
        std::ofstream(saved / "RUNNING_STATS.json") << R"({"mmr_scale_version":2,"skill_ratings":{"1v1":{"mu":2250},"2v2":{"mu":2520}}})";

        const std::optional<TrainingSegmentMetadata> loaded = storage.LoadSegmentById(segment.segmentId);
        ASSERT_TRUE(loaded.has_value());
        window.m_skillRatings->SeedFromSegment(storage, *loaded);
        ASSERT_EQ(window.m_skillRatings->m_valueLabels["1v1"]->text().toStdString(), "2250 (+150)");
        line("Skill/Rating 1v1: 2,300.5");
        ASSERT_EQ(window.m_skillRatings->m_valueLabels["1v1"]->text().toStdString(), "2300.5 (+200.5)");
        window.ResetSkillRatings();
        window.m_skillRatings->SeedFromSegment(storage, *loaded);
        ASSERT_EQ(window.m_skillRatings->m_valueLabels["1v1"]->text().toStdString(), "2250 (+150)");

        RocketForge::Report first;
        first["Rewards/Average Step Reward"] = 0.1234567;
        first["Policy/Loss"] = 0.0000002;
        first["Progress/Steps Per Second"] = 12345.678;
        first["Timing/Iteration Time"] = 2.4;
        report(first, {"Rewards/Average Step Reward", "Policy/Loss", "Progress/Steps Per Second", "Timing/Iteration Time"});
        ASSERT_EQ(window.ui->collectAvgRewardValueLabel->text().toStdString(), "0.1235");
        ASSERT_TRUE(window.ui->lossPolicyValueLabel->text().contains("e-07"));
        ASSERT_EQ(window.ui->throughputOverallValueLabel->text().toStdString(), "12,345.7");

        RocketForge::Report second;
        second["Progress/Collected Timesteps"] = 1000;
        report(second, {"Progress/Collected Timesteps"});
        ASSERT_EQ(window.ui->lossPolicyValueLabel->text().toStdString(), "N/A");
        ASSERT_EQ(window.ui->timingIterationValueLabel->text().toStdString(), "N/A");
        ASSERT_EQ(window.m_skillRatings->m_valueLabels["1v1"]->text().toStdString(), "2250 (+150)");

        // A tailed log can split a report anywhere; the unread remainder must keep its previous values.
        report(first, {"Rewards/Average Step Reward", "Policy/Loss", "Progress/Steps Per Second", "Timing/Iteration Time"});
        const QString firstIterationTime = window.ui->timingIterationValueLabel->text();
        RocketForge::Report third;
        third["Rewards/Average Step Reward"] = 0.5;
        third["Timing/Iteration Time"] = 3.1;
        std::ostringstream split;
        auto* splitCapture = std::cout.rdbuf(split.rdbuf());
        third.Display({"Rewards/Average Step Reward", "Timing/Iteration Time"});
        std::cout.rdbuf(splitCapture);
        const QStringList splitLines = QString::fromStdString(split.str()).split('\n');
        const qsizetype iterationLine = splitLines.indexOf(QRegularExpression("^Timing/Iteration Time:.*"));
        ASSERT_TRUE(iterationLine > 0);
        for (qsizetype i = 0; i < iterationLine; ++i) line(splitLines[i]);
        ASSERT_TRUE(window.ui->collectAvgRewardValueLabel->text().startsWith("0.5"));
        ASSERT_EQ(window.ui->timingIterationValueLabel->text(), firstIterationTime);
        ASSERT_TRUE(window.ui->lossPolicyValueLabel->text().contains("e-07"));
        for (qsizetype i = iterationLine; i < splitLines.size(); ++i) line(splitLines[i]);
        ASSERT_TRUE(window.ui->timingIterationValueLabel->text() != firstIterationTime);
        ASSERT_EQ(window.ui->lossPolicyValueLabel->text().toStdString(), "N/A");
        ASSERT_EQ(window.ui->throughputOverallValueLabel->text().toStdString(), "N/A");

        line("Policy/Loss: nan");
        ASSERT_EQ(window.ui->lossPolicyValueLabel->text().toStdString(), "N/A");

        line("Progress/Total Timesteps: 9,007,199,254,740,993");
        ASSERT_EQ(window.ui->totalTimestepsLabel->text().toStdString(), "9007.20T");
        ASSERT_EQ(window.ui->totalTimestepsLabel->toolTip().toStdString(), "9,007,199,254,740,993");

        struct TotalCase {
            const char* value;
            const char* text;
            const char* toolTip;
        };

        for (const TotalCase& total : {
                 TotalCase{"99,999.4", "99,999.4", ""},
                 TotalCase{"105,555.5556", "105.56K", "105,555.6"},
                 TotalCase{"1,851,851.8519", "1.85M", "1,851,851.9"},
             }) {
            line(QString("Progress/Game Hours: ") + total.value);
            ASSERT_EQ(window.ui->gameHoursLabel->text().toStdString(), total.text);
            ASSERT_EQ(window.ui->gameHoursLabel->toolTip().toStdString(), total.toolTip);
        }

        line("Progress/Total Iterations: 1,250,000");
        ASSERT_EQ(window.ui->totalIterationsLabel->text().toStdString(), "1.25M");
        line("Progress/Total Iterations: 999,999");
        ASSERT_EQ(window.ui->totalIterationsLabel->text().toStdString(), "1.00M");

        // The console has to print large totals in full for the tooltip to be exact.
        RocketForge::Report largeTotal;
        largeTotal["Progress/Total Timesteps"] = 437'512'345'678.0;
        report(largeTotal, {"Progress/Total Timesteps"});
        ASSERT_EQ(window.ui->totalTimestepsLabel->text().toStdString(), "437.51B");
        ASSERT_EQ(window.ui->totalTimestepsLabel->toolTip().toStdString(), "437,512,345,678");

        // A current rating must not fabricate a historical baseline, including overall skill.
        window.ResetSkillRatings();
        window.m_skillRatings->m_startRatings = {{"1v1", 2100}};
        line("Skill/Rating 1v1: 2300");
        line("Skill/Rating 2v2: 2500");
        ASSERT_EQ(window.m_skillRatings->m_startRatings.size(), 1);
        ASSERT_TRUE(window.m_skillRatings->m_valueLabels["2v2"]->text().contains(QString::fromUtf8("—")));
        ASSERT_TRUE(window.m_skillRatings->m_valueLabels["Overall"]->text().startsWith("2400"));
        ASSERT_TRUE(window.m_skillRatings->m_valueLabels["Overall"]->text().contains(QString::fromUtf8("—")));

        window.m_currentAgent.clear();
        window.OnStageStarted(0, "starter", "v1.02");
        ASSERT_TRUE(window.m_skillRatings->m_startRatings.isEmpty());
        ASSERT_TRUE(window.m_skillRatings->m_currentRatings.isEmpty());
        ASSERT_EQ(window.ui->totalIterationsLabel->text().toStdString(), "N/A");
        ASSERT_EQ(window.ui->gameHoursLabel->text().toStdString(), "N/A");
        ASSERT_TRUE(window.ui->gameHoursLabel->toolTip().isEmpty());
        window.m_trainingDurationRefreshTimer->stop();

        // Populate public metrics for a real layout check and optional screenshot.
        window.m_skillRatings->m_startRatings = {{"1v1", 2100}, {"2v2", 2500}, {"3v3", 2300}};
        line("Skill/Rating 1v1: 2240.5");
        line("Skill/Rating 2v2: 2520");
        line("Skill/Rating 3v3: 2290");
        line("Progress/Total Timesteps: 125000000");
        line("Progress/Total Iterations: 500");
        line("Progress/Game Hours: 2,314.8148");
        ASSERT_EQ(window.ui->gameHoursLabel->text().toStdString(), "2,314.8");
        line("Progress/Collected Timesteps: 250000");
        for (const char* text :
             {"Progress/Steps Per Second: 12345.6",
              "Rewards/Average Step Reward: 0.0251",
              "Policy/Entropy: 0.38",
              "Policy/Loss: 0.0000002",
              "Critic/Loss: 0.052",
              "Timing/Iteration Time: 20.1",
              "Timing/Collection Time: 15.7",
              "Timing/Consumption Time: 4.4",
              "Policy/Update Magnitude: 0.0028"})
            line(text);

        const QString path = QString::fromStdString(saved.string());
        line("\tCheckpoint Save/Load Dir: \"" + path + "\"");
        ASSERT_EQ(window.ui->checkpointValueLabel->toolTip(), "\"" + path + "\"");

        window.show();
        for (const QSize size : {QSize(1800, 1000), QSize(1744, 840)}) {
            window.resize(size);
            QApplication::processEvents();

            const QList<QGroupBox*> cards = {window.ui->trainingStatsGroup, window.m_progressMetricsGroup,
                window.ui->skillRatingsGroup, window.ui->collectMetricsGroup, window.ui->gaeMetricsGroup,
                window.ui->lossMetricsGroup, window.ui->timingMetricsGroup, window.ui->throughputMetricsGroup,
                window.ui->updateMetricsGroup};
            for (int i = 0; i < cards.size(); ++i) {
                const QRect card(cards[i]->mapTo(&window, QPoint()), cards[i]->size());
                const QRect container(window.ui->metricsRowsWidget->mapTo(&window, QPoint()), window.ui->metricsRowsWidget->size());
                ASSERT_TRUE(container.contains(card));

                const QRect console(window.ui->consoleGroup->mapTo(&window, QPoint()), window.ui->consoleGroup->size());
                ASSERT_FALSE(card.intersects(console));

                for (int j = i + 1; j < cards.size(); ++j) {
                    const QRect otherCard(cards[j]->mapTo(&window, QPoint()), cards[j]->size());
                    ASSERT_FALSE(card.intersects(otherCard));
                }
            }

            if (!output.isEmpty()) {
                QDir().mkpath(output);
                ASSERT_TRUE(window.grab().save(output + QString("/dashboard-%1x%2.png").arg(size.width()).arg(size.height())));
            }
        }

        // The run moves on to a transfer entry, whose teacher Run Info names.
        StageSettings transferStage;
        transferStage.stageName = "example-basic-score";
        transferStage.targetTotalTimesteps = ForgeGUI::DefaultTransferTarget();
        transferStage.transfer = TransferSettings{};
        transferStage.transfer->teacherAgent = "example-agent";
        const fs::path teacherSegment = fs::path(temporary.path().toStdString()) / "v1.00_example-basic-score";
        transferStage.transfer->teacherCheckpoint = (teacherSegment / "checkpoints" / "50000000").string();
        window.m_queueWidget->SetStages({transferStage});
        window.BeginActiveStage(0, QString(), "example-basic-score", "v1.01");
        window.m_trainingDurationRefreshTimer->stop();
        ASSERT_EQ(window.m_runInfoTeacherValueLabel->text(), QString("example-agent / v1.00_example-basic-score"));

        // A transfer iteration prints every key the transfer cards read, plus the shared timing and speed keys.
        const std::map<std::string, double> transferValues = {
            {"Transfer/Learn Accuracy", 0.731},
            {"Transfer/Learn Loss", 0.4182},
            {"Transfer/Timesteps", 312'500'000},
            {"Transfer/Student Episode Probability", 0.3125},
            {"Transfer/Student Played Fraction", 0.25},
            {"Transfer/Student Episode Accuracy", 0.684},
            {"Transfer/Student Episode Loss", 0.5127},
            {"Optimizer/Fisher Penalty", 0.0031},
            {"Optimizer/Fisher Grad Share", 0.12},
            {"Transfer/Optimizer Steps", 1220},
            {"Transfer/Supervised Rows", 48'200},
            {"Transfer/Skipped Rows", 1'800},
            {"Transfer/Evaluation Time", 41.3},
            {"Transfer/Next Evaluation", 350'000'000},
            {"Progress/Collection Steps Per Second", 21'350.2},
            {"Progress/Consumption Steps Per Second", 55'120.7},
            {"Progress/Steps Per Second", 15'389.4},
            {"Timing/Collection Time", 2.34},
            {"Timing/Consumption Time", 0.91},
            {"Timing/Iteration Time", 3.25},
            {"Progress/Collected Timesteps", 50'000},
            {"Progress/Total Timesteps", 437'500'000},
            {"Progress/Total Iterations", 6'250},
            {"Progress/Game Hours", 8'101.8519},
        };

        for (const QString& key : TransferDashboardCards::ReadKeys())
            ASSERT_TRUE(transferValues.contains(key.toStdString()));

        // Two evaluations, so each mode shows its change; 3v3's second one is all draws.
        const int evaluations[2][3][3] = {{{21, 6, 23}, {18, 9, 23}, {10, 30, 10}}, {{24, 6, 20}, {17, 12, 21}, {0, 50, 0}}};
        for (const auto& evaluation : evaluations) {
            RocketForge::Report values;
            std::vector<std::string> keys = RocketForge::TransferConsoleMetricKeys();
            for (const auto& [key, value] : transferValues)
                values[key] = value;

            for (int mode = 0; mode < 3; ++mode) {
                const std::string prefix = "Transfer/Matches/" + std::to_string(mode + 1) + "v" + std::to_string(mode + 1) + "/";
                const auto [wins, draws, losses] = evaluation[mode];
                values[prefix + "Games"] = wins + draws + losses;
                values[prefix + "Wins"] = wins;
                values[prefix + "Draws"] = draws;
                values[prefix + "Losses"] = losses;
                if (wins + losses > 0)
                    values[prefix + "Goal Share"] = double(wins) / (wins + losses);

                for (const char* field : {"Games", "Wins", "Draws", "Losses", "Goal Share"})
                    keys.push_back(prefix + field);
            }

            report(values, keys);
        }

        const QString matchesText = CardText(window.m_transferCards->MatchesCard());
        ASSERT_TRUE(matchesText.contains("next at 350M"));
        ASSERT_TRUE(matchesText.contains("24 W / 6 D / 20 L"));
        ASSERT_TRUE(matchesText.contains(QString::fromUtf8("goal share —")));

        // A report without an evaluation keeps the match results and the evaluation time.
        RocketForge::Report withoutEvaluation;
        for (const auto& [key, value] : transferValues) {
            if (key != "Transfer/Evaluation Time")
                withoutEvaluation[key] = value;
        }

        report(withoutEvaluation, RocketForge::TransferConsoleMetricKeys());
        ASSERT_EQ(CardText(window.m_transferCards->MatchesCard()), matchesText);
        ASSERT_TRUE(CardText(window.ui->timingMetricsGroup).contains("41.3"));
        ASSERT_TRUE(CardText(window.ui->throughputMetricsGroup).contains("15,389.4"));

        for (const QSize size : {window.minimumSize(), QSize(1800, 1000)}) {
            window.resize(size);
            QApplication::processEvents();
            window.resize(size);
            QApplication::processEvents();
            ASSERT_EQ(window.size(), size);

            const QList<QGroupBox*> transferCards = {
                window.ui->trainingStatsGroup,
                window.m_progressMetricsGroup,
                window.m_transferCards->MatchesCard(),
                window.ui->collectMetricsGroup,
                window.m_transferCards->ImitationCard(),
                window.ui->timingMetricsGroup,
                window.ui->throughputMetricsGroup,
                window.m_transferCards->ProgressCard()
            };
            for (int i = 0; i < transferCards.size(); ++i) {
                ASSERT_TRUE(transferCards[i]->isVisible());
                const QRect card(transferCards[i]->mapTo(&window, QPoint()), transferCards[i]->size());
                const QRect container(window.ui->metricsRowsWidget->mapTo(&window, QPoint()), window.ui->metricsRowsWidget->size());
                const QRect console(window.ui->consoleGroup->mapTo(&window, QPoint()), window.ui->consoleGroup->size());
                ASSERT_TRUE(container.contains(card));
                ASSERT_FALSE(card.intersects(console));

                for (int j = i + 1; j < transferCards.size(); ++j) {
                    const QRect otherCard(transferCards[j]->mapTo(&window, QPoint()), transferCards[j]->size());
                    ASSERT_FALSE(card.intersects(otherCard));
                }

                // Training stats' session clock isn't running in this test; every other row has a value.
                if (transferCards[i] == window.ui->trainingStatsGroup)
                    continue;

                for (const QLabel* label : transferCards[i]->findChildren<QLabel*>()) {
                    if (label->isVisible() && label->text() == "N/A")
                        FAIL("A transfer card row shows N/A: " + transferCards[i]->title().toStdString());
                }
            }

            for (const QGroupBox* card :
                 {window.ui->skillRatingsGroup, window.ui->gaeMetricsGroup, window.ui->lossMetricsGroup, window.ui->updateMetricsGroup})
                ASSERT_FALSE(card->isVisible());

            // At the minimum window size the transfer row keeps its live progress readable.
            if (size.width() <= window.minimumWidth()) {
                const TrainingStageRowWidget* transferRow = window.m_queueWidget->m_rows[0];
                ASSERT_TRUE(transferRow->IsTransfer());
                for (const QLabel* label : {transferRow->m_currentTimestepsLabel, transferRow->m_etaLabel}) {
                    ASSERT_TRUE(label->isVisible());
                    ASSERT_TRUE(label->width() >= label->sizeHint().width());
                    ASSERT_TRUE(transferRow->rect().contains(QRect(label->mapTo(transferRow, QPoint()), label->size())));
                }
            }

            if (!output.isEmpty())
                ASSERT_TRUE(window.grab().save(output + QString("/transfer-dashboard-%1x%2.png").arg(size.width()).arg(size.height())));
        }

        const TrainingMonitorSnapshot monitor = window.BuildTrainingMonitorSnapshot();
        ASSERT_EQ(monitor.eta, window.m_progressEtaValueLabel->text());
        ASSERT_EQ(monitor.segmentTime, window.m_progressSegmentTimeValueLabel->text());
    }
};

int main(int argc, char** argv) {
#ifdef Q_OS_WIN
    if (qEnvironmentVariable("QT_QPA_PLATFORM") == "offscreen" && qEnvironmentVariableIsEmpty("QT_QPA_FONTDIR"))
        qputenv("QT_QPA_FONTDIR", qgetenv("WINDIR") + "/Fonts");
#endif
    QApplication app(argc, argv);
    QTemporaryDir settings;
    if (!settings.isValid())
        return 1;

    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, settings.path());
    QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope, settings.path());
    QDir::setCurrent(settings.path());

    std::streambuf* original = std::cout.rdbuf();
    try {
        const QString output = app.arguments().size() > 1 ? app.arguments().at(1) : QString();
        TrainingDashboardTests::CatalogReuse();
        TrainingDashboardTests::ACopiedBuildIsListedUnderItsFoldersName();
        TrainingDashboardTests::CatalogSkipsDamagedFiles(output);
        TrainingDashboardTests::ASegmentOfARemovedStageSaysSo();
        TrainingDashboardTests::RewardTableOpensOnTheQueuesStage(output);
        TrainingDashboardTests::PickingABenchmarkAgentLeavesTheTrainingAgent();
        TrainingDashboardTests::MultiModeExportWidgetsValidateAndBuildSpecs();
        TrainingDashboardTests::RemoteSyncIsDisabledWhereThereIsNoPowerShell();
        TrainingDashboardTests::RemoteSyncDoesNotStartWithUnsavedEdits();
        TrainingDashboardTests::DashboardReadsNoPeriodicMetric();
        TrainingDashboardTests::PresetSelectionLoadsItsStages();
        TrainingDashboardTests::PresetSelectionSurvivesAgentSwitch();
        TrainingDashboardTests::PresetSaveWritesOnlyThatPreset();
        TrainingDashboardTests::SavingKeepsSettingsWithoutAControl();
        TrainingDashboardTests::AnUnreadableSettingsFileIsNeverReplaced(output);
        TrainingDashboardTests::SavingTakesOverProgressRecordedElsewhere(output);
        TrainingDashboardTests::APresetInUseIsNotSaved();
        TrainingDashboardTests::EditsThatCannotBeSavedAreNotDroppedUnasked(output);
        TrainingDashboardTests::SwitchingBuildsAsksBeforeForgettingProgress(output);
        TrainingDashboardTests::RenamingABuildKeepsTheQueuesProgress();
        TrainingDashboardTests::AMissingBuildIsNotSwappedForAnother(output);
        TrainingDashboardTests::ASegmentWhoseCheckpointsAreElsewhereSaysSo();
        TrainingDashboardTests::GoingBackAsksAboutFilesFromLaterTraining(output);
        TrainingDashboardTests::FileManagementLeavesABuildInUseAlone();
        TrainingDashboardTests::FileManagementKeepsItsAgentWhileADialogIsOpen();
        TrainingDashboardTests::RowsKeepMissingSegmentsAndUnknownStages(output);
        TrainingDashboardTests::ClosingDuringABenchmarkWaitsForItsGames(output);
        TrainingDashboardTests::PresetSwitchSavesThePendingEdit();
        TrainingDashboardTests::ClosingSavesTheLastEdits();
        TrainingDashboardTests::SwitchingDebugAgentsSavesTheLastEdit();
        TrainingDashboardTests::QueueKeepsSmallTargets();
        TrainingDashboardTests::QueueLabelsWaitForTypingToPause();
        TrainingDashboardTests::ACancelledAnalysisNeverStarts();
        TrainingDashboardTests::AnAnalysisWaitsForOtherRuns(output);
        TrainingDashboardTests::AStoppedDebugRenderNeverStarts();
        TrainingDashboardTests::LinesOfTwoThreadsStayApart();
        TrainingDashboardTests::ComparisonBarsFollowTheWeightsSign(output);
        TrainingDashboardTests::TheRewardSelectionSurvivesANewWindow();
        TrainingDashboardTests::ParamTestPresetIsReadOnly();
        TrainingDashboardTests::OldSavesAreConvertedOnRequest(output);
        TrainingDashboardTests::ShowingAnAgentOffersTheConversionOnce();
        TrainingDashboardTests::ANewAgentIsNotAskedAboutOldSaves();
        TrainingDashboardTests::StartingTrainingAsksAboutOldSavesFirst();
        TrainingDashboardTests::SavesFromANewerBuildAreRefused();
        TrainingDashboardTests::NewBuildReportsWhyItFailed();
        TrainingDashboardTests::QueueStartFreshRoundTripsThroughStages();
        TrainingDashboardTests::QueueSetupFollowsTheCheckpointThatWillRun(output);
        TrainingDashboardTests::QueueOverridesSurviveTheEditor();
        TrainingDashboardTests::TrainOnPickersWriteOnlyWhatIsPicked();
        TrainingDashboardTests::TrainOnEditorKeepsThePickersApart();
        TrainingDashboardTests::EditedFinishedRowAsksBeforeSkipping(output);
        TrainingDashboardTests::EditedPartialRowCanStartANewSegment(output);
        TrainingDashboardTests::DeliberateOverridesSkipTheAgentSetupPrompt();
        TrainingDashboardTests::QueueStaticOpponentsBoxFollowsTheStage();
        TrainingDashboardTests::QueueFirstRowHasNoStartFresh();
        TrainingDashboardTests::QueueAddTransferInsertsInSlotOne();
        TrainingDashboardTests::QueueTransferRowCannotMove();
        TrainingDashboardTests::QueueDeletingTransferRowRestoresFirstRow();
        TrainingDashboardTests::QueueAddTransferNeedsNoRecordedProgress();
        TrainingDashboardTests::QueueReadOnlyHidesAddTransfer();
        TrainingDashboardTests::TransferTargetHintTable();
        TrainingDashboardTests::TransferRowShowsOnlyTransferSettings();
        TrainingDashboardTests::StoppedTransferContinuesItsSegment();
        TrainingDashboardTests::TransferStartChoiceSetsTheRevision();
        TrainingDashboardTests::NormalRowHasNoTransferControls();
        TrainingDashboardTests::TransferCardsReadOnlyPrintedKeys();
        TrainingDashboardTests::TransferMatchHistoryShowsChange();
        TrainingDashboardTests::TransferMatchHistoryDrawsShowDash();
        TrainingDashboardTests::TransferCardsUseResumedStepCount();
        TrainingDashboardTests::SkillTestEtaUsesScheduledInterval(output);
        TrainingDashboardTests::TransferEtaIncludesEvaluations();
        TrainingDashboardTests::TransferCardsRestorePpoCardsAtNextStage();
        TrainingDashboardTests::QueueResetClearsRecordedProgress();
        TrainingDashboardTests::QueueResetKeepsTheQueueWhenTheSaveIsRefused();
        TrainingDashboardTests::QueueLabelsShowEachPlannedSegment();
        TrainingDashboardTests::ParamTestEditorBuildsTheSettings();
        TrainingDashboardTests::ParamTestOverrideChoicesAreTheSharedTable();
        TrainingDashboardTests::ParamTestOverrideChoicesListTheStagesCustomSettings(output);
        TrainingDashboardTests::MachineSettingsDialogOffersOnlyExecutionSettings();
        TrainingDashboardTests::MachineSettingsDialogReportsAnInvalidFile();
        TrainingDashboardTests::RunsCarryTheMachineSettings();
        TrainingDashboardTests::InvalidMachineSettingsBlockTheStart();
        TrainingDashboardTests::ParamTestInvalidOverrideDisablesRun();
        TrainingDashboardTests::ParamTestResetClearsOnlyThatArm();
        TrainingDashboardTests::ParamTestChoiceOverrideUsesItsCombo();
        TrainingDashboardTests::ParamTestSaveKeepsProgressRecordedOnDisk();
        TrainingDashboardTests::ParamTestArmResetKeepsOtherArmsFromDisk();
        TrainingDashboardTests::ParamTestRunRequestStartsTheTrainingRun();
        TrainingDashboardTests::ParamTestRunCompletionSetsUpTheBenchmark();
        TrainingDashboardTests::ParamTestEditsOtherPresetsOfTheRunningBuild();
        TrainingDashboardTests::ParamTestSaveRefusesADeletedPreset();
        TrainingDashboardTests::TrainingTabDeleteDropsTheParamTestingEdit();
        TrainingDashboardTests::TrainingTabRenameKeepsTheParamTestingPreset();
        TrainingDashboardTests::PullReloadsTheParamTestingPreset();
        TrainingDashboardTests::ParamTestSaveUpdatesTheTrainingTab();
        TrainingDashboardTests::SkillReferencePickerFillsDefaultMmrOnTick(output);
        TrainingDashboardTests::ImportDialogDescribesAModelTrainedWithoutACritic(output);
        TrainingDashboardTests::Run(output);
        if (!output.isEmpty())
            TrainingDashboardTests::Snapshots(output);
        std::cout.rdbuf(original);
        std::cout.clear();
        std::cout << "Training dashboard checks passed.\n";
        return 0;
    } catch (const RocketForgeTests::AssertionFailure& error) {
        std::cerr << error.message << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    }

    std::cout.rdbuf(original);
    std::cout.clear();
    return 1;
}
