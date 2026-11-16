#include "test_runner.h"
#include "MainWindow/mainwindow.h"
#include "MainWindow/SkillRatingsPanel.h"
#include "ModelBenchmark/ModelBenchmarkWidget.h"
#include "VersionManagementDialog.h"
#include "ParamTesting/ParamTestingWidget.h"
#include "ParamTesting/ParamTestOverrideEditor.h"
#include "RemoteSync/RemoteSyncPanel.h"
#include "TimestepSpinBox.h"
#include "TrainingSetup/TrainingQueueWidget.h"
#include "TrainingSetup/TrainingStageRowWidget.h"
#include "Widgets/AgentComboBox.h"
#include <GigaLearnInfer/AgentRegistry.h>
#include <QComboBox>
#include <QDialog>
#include <QElapsedTimer>
#include <QTableWidget>
#include <QThread>
#include "ui_mainwindow.h"
#include "Widgets/TrainingMonitorWindow.h"
#include <Settings/ForgePresets.h>
#include <TrainingStage.h>
#include <TrainingSetup/HyperparameterOverrides.h>
#include <Storage/BuildStorage.h>
#include <Storage/TrainingBuildLock.h>
#include <GigaLearnCPP/SegmentVersioning.h>
#include "MainWindow/TrainingStartPreflight.h"
#include <GigaLearnCPP/Util/Report.h>
#include <QApplication>
#include <QCheckBox>
#include <QDir>
#include <QFile>
#include <QGroupBox>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QRadioButton>
#include <QRegularExpression>
#include <QSettings>
#include <QTemporaryDir>
#include <QTimer>
#include <fstream>
#include <optional>
#include <iostream>
#include <sstream>

using namespace RocketForgeTraining;
namespace fs = std::filesystem;

namespace {
    constexpr uint64_t OneMillion = 1000000;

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
                AgentRegistry::Register(agentName, [agentName, modelsRoot] {
                    std::unique_ptr<Agent> agent = std::make_unique<Agent>();
                    agent->agentName = agentName;
                    agent->modelPath = modelsRoot;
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
                stage.stageName = "example-ball-chase";
                stage.targetTotalTimesteps = target * OneMillion;
                settings.stages.push_back(stage);
            }

            return settings;
        }

        static ForgeSettings MakeParamTest(const std::string& agentName) {
            ParamTestSettings paramTest;
            paramTest.chain = {{"example-ball-chase", 2 * OneMillion}, {"example-basic-score", 4 * OneMillion}};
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
            ASSERT_TRUE(GGL::JsonSaveToFile(settings, GetPresetSettingsPath(agentName, presetName), &error));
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
        window->m_modelBenchmarkWidget->m_appStatePath = fixture.appStatePath;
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
            const QString expected = QString("Will create: %1").arg(QString::fromStdString(GGL::MakeSegmentVersionId(1, row)));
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
        widget->m_chainRows[0].stageCombo->setCurrentText("example-ball-chase");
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
        ASSERT_EQ(paramTest.chain[0].stageName, std::string("example-ball-chase"));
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
        const std::vector<OverrideChoice> choices = BuildOverrideChoices("example-agent", {"example-ball-chase"});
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
        ASSERT_TRUE(GGL::JsonSaveToFile(ModelBenchmarkSettings{}, widget->m_benchmarkSettingsPath, &error));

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
        emit window->m_remoteSyncPanel->FlushSettingsRequested();
        ASSERT_FALSE(paramTesting.m_saveDebounceTimer->isActive());
        ASSERT_EQ(window->CurrentBuildName(), QString("B1"));

        const ForgeSettingsLoadResult saved = LoadForgeSettings(GetPresetSettingsPath(fixture.agentA, "sweep"));
        ASSERT_TRUE(saved.ok);
        ASSERT_EQ(saved.value.buildName, std::string("B1"));

        std::cout << "Param-test save reaches the Training tab checks passed.\n";
    }

    static void CatalogReuse() {
        QTemporaryDir directory;
        ASSERT_TRUE(directory.isValid());
        const fs::path root(directory.path().toStdString());
        const QString agentName = "StorageCatalogFixture";
        AgentRegistry::Register(agentName.toStdString(), [root] {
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
        fs::create_directories(storage.SegmentCheckpointsRoot(segment.folderName) / "100");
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
        fs::create_directories(autosave);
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

        std::cout << "Shared catalog, cold selection, warm zero-read refresh, live autosaves, and modal selection checks passed.\n";
    }

    /**
     * Saves PNGs of the Training and Param Testing tabs at a narrow and a wide window size, for checking layout by eye.
     * Runs only when the exe is given an output folder; it checks nothing itself.
     */
    static void Snapshots(const QString& output) {
        PresetFixture fixture("Snapshot");

        ForgeSettings snapshotTest = PresetFixture::MakeParamTest(fixture.agentA);
        snapshotTest.paramTest->chain = {{"example-ball-chase", 250 * OneMillion}, {"example-basic-score", 500 * OneMillion},
            {"example-ball-chase", 1500 * OneMillion}};
        snapshotTest.paramTest->arms[1].notes = "wider policy";
        PresetFixture::Save(fixture.agentA, "snapshot", snapshotTest);

        std::unique_ptr<MainWindow> window = MakePresetWindow(fixture);
        window->m_paramTestingWidget->SetPreset(QString::fromStdString(fixture.agentA), "snapshot");
        window->show();
        QDir().mkpath(output);

        auto save = [&](const QString& name, const QSize& size) {
            QApplication::processEvents();
            ASSERT_TRUE(window->grab().save(output + QString("/%1-%2x%3.png").arg(name).arg(size.width()).arg(size.height())));
        };

        const int trainingTab = 0;
        const int paramTestingTab = 3;
        for (const QSize size : {QSize(1280, 800), QSize(1800, 1000)}) {
            window->resize(size);

            window->m_modeSelector->setCurrentIndex(trainingTab);
            save("training", size);

            window->m_modeSelector->setCurrentIndex(paramTestingTab);
            save("param-testing", size);

            window->m_paramTestingWidget->m_chainRows[0].detailsButton->setChecked(true);
            save("param-testing-expanded", size);
            window->m_paramTestingWidget->m_chainRows[0].detailsButton->setChecked(false);
        }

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
        window.m_modelBenchmarkWidget->m_appStatePath = persistenceRoot / "forge_app_state.json";
        window.m_modelBenchmarkWidget->m_settingsPath = persistenceRoot / "forge_model_benchmark_settings.json";

        const bool savePreference = false;
        window.SetColorsEnabled(true, savePreference);

        auto line = [&](const QString& value) { window.m_parser->ProcessLine(value); };
        auto report = [&](GGL::Report values, const std::vector<std::string>& keys) {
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
        std::ofstream(saved / "RUNNING_STATS.json") << R"({"skill_ratings":{"1v1":{"mu":2250},"2v2":{"mu":2520}}})";

        const std::optional<TrainingSegmentMetadata> loaded = storage.LoadSegmentById(segment.segmentId);
        ASSERT_TRUE(loaded.has_value());
        window.m_skillRatings->SeedFromSegment(storage, *loaded);
        ASSERT_EQ(window.m_skillRatings->m_valueLabels["1v1"]->text().toStdString(), "2250 (+150)");
        line("SkillTest/Rating/1v1: 2,300.5");
        ASSERT_EQ(window.m_skillRatings->m_valueLabels["1v1"]->text().toStdString(), "2300.5 (+200.5)");
        window.ResetSkillRatings();
        window.m_skillRatings->SeedFromSegment(storage, *loaded);
        ASSERT_EQ(window.m_skillRatings->m_valueLabels["1v1"]->text().toStdString(), "2250 (+150)");

        GGL::Report first;
        first["Average Step Reward"] = 0.1234567;
        first["LossAndEntropy/Policy Loss"] = 0.0000002;
        first["Steps Per Second/Overall"] = 12345.678;
        first["Iteration Time"] = 2.4;
        report(first, {"Average Step Reward", "LossAndEntropy/Policy Loss", "Steps Per Second/Overall", "Iteration Time"});
        ASSERT_EQ(window.ui->collectAvgRewardValueLabel->text().toStdString(), "0.1235");
        ASSERT_TRUE(window.ui->lossPolicyValueLabel->text().contains("e-07"));
        ASSERT_EQ(window.ui->throughputOverallValueLabel->text().toStdString(), "12,345.7");

        GGL::Report second;
        second["Collected Timesteps"] = 1000;
        report(second, {"Collected Timesteps"});
        ASSERT_EQ(window.ui->lossPolicyValueLabel->text().toStdString(), "N/A");
        ASSERT_EQ(window.ui->timingIterationValueLabel->text().toStdString(), "N/A");
        ASSERT_EQ(window.m_skillRatings->m_valueLabels["1v1"]->text().toStdString(), "2250 (+150)");

        // A tailed log can split a report anywhere; the unread remainder must keep its previous values.
        report(first, {"Average Step Reward", "LossAndEntropy/Policy Loss", "Steps Per Second/Overall", "Iteration Time"});
        const QString firstIterationTime = window.ui->timingIterationValueLabel->text();
        GGL::Report third;
        third["Average Step Reward"] = 0.5;
        third["Iteration Time"] = 3.1;
        std::ostringstream split;
        auto* splitCapture = std::cout.rdbuf(split.rdbuf());
        third.Display({"Average Step Reward", "Iteration Time"});
        std::cout.rdbuf(splitCapture);
        const QStringList splitLines = QString::fromStdString(split.str()).split('\n');
        const qsizetype iterationLine = splitLines.indexOf(QRegularExpression("^Iteration Time:.*"));
        ASSERT_TRUE(iterationLine > 0);
        for (qsizetype i = 0; i < iterationLine; ++i) line(splitLines[i]);
        ASSERT_TRUE(window.ui->collectAvgRewardValueLabel->text().startsWith("0.5"));
        ASSERT_EQ(window.ui->timingIterationValueLabel->text(), firstIterationTime);
        ASSERT_TRUE(window.ui->lossPolicyValueLabel->text().contains("e-07"));
        for (qsizetype i = iterationLine; i < splitLines.size(); ++i) line(splitLines[i]);
        ASSERT_TRUE(window.ui->timingIterationValueLabel->text() != firstIterationTime);
        ASSERT_EQ(window.ui->lossPolicyValueLabel->text().toStdString(), "N/A");
        ASSERT_EQ(window.ui->throughputOverallValueLabel->text().toStdString(), "N/A");

        line("LossAndEntropy/Policy Loss: nan");
        ASSERT_EQ(window.ui->lossPolicyValueLabel->text().toStdString(), "N/A");

        line("Total Timesteps: 9,007,199,254,740,993");
        ASSERT_EQ(window.ui->totalTimestepsLabel->text().toStdString(), "9,007,199,254,740,993");

        // A current rating must not fabricate a historical baseline, including overall skill.
        window.ResetSkillRatings();
        window.m_skillRatings->m_startRatings = {{"1v1", 2100}};
        line("SkillTest/Rating/1v1: 2300");
        line("SkillTest/Rating/2v2: 2500");
        ASSERT_EQ(window.m_skillRatings->m_startRatings.size(), 1);
        ASSERT_TRUE(window.m_skillRatings->m_valueLabels["2v2"]->text().contains(QString::fromUtf8("—")));
        ASSERT_TRUE(window.m_skillRatings->m_valueLabels["Overall"]->text().startsWith("2400"));
        ASSERT_TRUE(window.m_skillRatings->m_valueLabels["Overall"]->text().contains(QString::fromUtf8("—")));

        window.m_currentAgent.clear();
        window.OnStageStarted(0, "starter", "v1.02");
        ASSERT_TRUE(window.m_skillRatings->m_startRatings.isEmpty());
        ASSERT_TRUE(window.m_skillRatings->m_currentRatings.isEmpty());
        ASSERT_EQ(window.ui->totalIterationsLabel->text().toStdString(), "N/A");
        window.m_trainingDurationRefreshTimer->stop();

        // Populate public metrics for a real layout check and optional screenshot.
        window.m_skillRatings->m_startRatings = {{"1v1", 2100}, {"2v2", 2500}, {"3v3", 2300}};
        line("SkillTest/Rating/1v1: 2240.5");
        line("SkillTest/Rating/2v2: 2520");
        line("SkillTest/Rating/3v3: 2290");
        line("Total Timesteps: 125000000");
        line("Total Iterations: 500");
        line("Collected Timesteps: 250000");
        for (const char* text : {"Steps Per Second/Overall: 12345.6", "Average Step Reward: 0.0251",
                "LossAndEntropy/Policy Entropy: 0.38", "LossAndEntropy/Policy Loss: 0.0000002",
                "LossAndEntropy/Critic Loss: 0.052", "Iteration Time: 20.1", "Collection Time: 15.7",
                "Consumption Time: 4.4", "LossAndEntropy/Policy Update Magnitude: 0.0028"})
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
        TrainingDashboardTests::PresetSelectionLoadsItsStages();
        TrainingDashboardTests::PresetSelectionSurvivesAgentSwitch();
        TrainingDashboardTests::PresetSaveWritesOnlyThatPreset();
        TrainingDashboardTests::PresetSwitchSavesThePendingEdit();
        TrainingDashboardTests::ParamTestPresetIsReadOnly();
        TrainingDashboardTests::QueueStartFreshRoundTripsThroughStages();
        TrainingDashboardTests::QueueFirstRowHasNoStartFresh();
        TrainingDashboardTests::QueueResetClearsRecordedProgress();
        TrainingDashboardTests::QueueResetKeepsTheQueueWhenTheSaveIsRefused();
        TrainingDashboardTests::QueueLabelsShowEachPlannedSegment();
        TrainingDashboardTests::ParamTestEditorBuildsTheSettings();
        TrainingDashboardTests::ParamTestOverrideChoicesAreTheSharedTable();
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
