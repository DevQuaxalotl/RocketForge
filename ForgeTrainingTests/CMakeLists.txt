add_executable(ForgeTrainingTests
    GTestMain.cpp
    TestSupport.cpp
    TestSupport_tests.cpp
    AdvancedObsPadded_tests.cpp
    CarSlots_tests.cpp
    EntityEncoderModel_tests.cpp
    ModularEncoder_tests.cpp
    CustomEncoder_tests.cpp
    CustomEncoder/GatedRowEncoder.cpp
    CustomSimEngine_tests.cpp
    CustomSimEngine/FlatFieldBackend.cpp
    TrainingAddOn_tests.cpp
    TrainingReplacements_tests.cpp
    CustomUpdate_tests.cpp
    CustomOptimizer_tests.cpp
    CustomOptimizer/PlainAdam.cpp
    TrainingAddOn/AddOnLearner.cpp
    TrainingAddOn/ClippedPolicyLoss.cpp
    TrainingAddOn/CuriosityReward.cpp
    TrainingAddOn/GoalValueCritic.cpp
    TrainingAddOn/OwnPpoUpdate.cpp
    TrainingAddOn/OwnValueCritic.cpp
    TrainingAddOn/PhasedUpdate.cpp
    TrainingAddOn/ReturnProbe.cpp
    BigPadToken_tests.cpp
    FusedEncoderLayers_tests.cpp
    TwiceDifferentiableLayers_tests.cpp
    SwiGLU_tests.cpp
    ModelParameterRoles_tests.cpp
    NetworkSet_tests.cpp
    NetworkSetCheckpoint_tests.cpp
    AgentComponentRegistry_tests.cpp
    NamedRegistry_tests.cpp
    ForgeSettings_tests.cpp
    LearnerConfig_tests.cpp
    ForgePresets_tests.cpp
    AgentSetupSnapshot_tests.cpp
    AgentSimulation_tests.cpp
    InferenceModelSource_tests.cpp
    MultiModeRLBot_tests.cpp
    SubmittalExport_tests.cpp
    BuildStorage_tests.cpp
    BuildRename_tests.cpp
    BotScaffold_tests.cpp
    SetupHashStability_tests.cpp
    EngineRegistry_tests.cpp
    SimConformance_tests.cpp
    GameState_tests.cpp
    DropshotKickoffState_tests.cpp
    GameModeMatches_tests.cpp
    DropshotMetrics_tests.cpp
    ArenaSnapshot_tests.cpp
    GoalReplay_tests.cpp
    SimEngineDifferences_tests.cpp
    ImportedModelStorage_tests.cpp
    StaticOpponentSelectionStorage_tests.cpp
    SkillBenchmarkRegistry_tests.cpp
    DebugSettings_tests.cpp
    StageQueueRunner_tests.cpp
    UnusedPolicies_tests.cpp
    QueueFileChanges_tests.cpp
    ParamTestExpansion_tests.cpp
    ParamTestBenchmarkSetup_tests.cpp
    SyncManifest_tests.cpp
    StageRegistry_tests.cpp
    BallPredBuffer_tests.cpp
    BallPredictionContext_tests.cpp
    ModelBenchmark_tests.cpp
    PolicyMatchGraph_tests.cpp
    PolicyVersionManager_tests.cpp
    TypeName_tests.cpp
    SaveConverter_tests.cpp
    SkillEstimation_tests.cpp
    MetricSink_tests.cpp
    DisplayedMetrics_tests.cpp
    LearnerRunningStats_tests.cpp
    RecentOpponentScheduler_tests.cpp
    RecentOpponentPfsp_tests.cpp
    RecentRowPacking_tests.cpp
    FocusArenas_tests.cpp
    OpponentArenaRoles_tests.cpp
    FixedStepCollection_tests.cpp
    ExperienceBuffer_tests.cpp
    CriticRowPartition_tests.cpp
    RecentPolicyEnsemble_tests.cpp
    ModelManagerCudaGraph_tests.cpp
    ExclusiveCudaStream_tests.cpp
    GroupStepGraph_tests.cpp
    CarMechanics_tests.cpp
    PPG_tests.cpp
    PPOLearner_tests.cpp
    GoldenUpdate_tests.cpp
    RolloutGolden_tests.cpp
    FisherPenalty_tests.cpp
    FisherController_tests.cpp
    Reachability_tests.cpp
    HlGaussRollout_tests.cpp
    TrainableGroup_tests.cpp
    Muon_tests.cpp
    DeviceAdam_tests.cpp
    WienerAdam_tests.cpp
    TransferLearning_tests.cpp
    CriticHeadModel_tests.cpp
    CriticHeadRemap_tests.cpp
    GAE_tests.cpp
    ScheduledValue_tests.cpp
    SimulationBuffer_tests.cpp
    EnvSet_tests.cpp
    EnvSetSeeding_tests.cpp
    CheckpointFolders_tests.cpp
    AgentModelPaths_tests.cpp
    PublicBots_tests.cpp
    ForgeDebugSettings_tests.cpp
    ThreadPool_tests.cpp
    RewardDebugCollector_tests.cpp
    RewardBoxLayout_tests.cpp
    ValueTrendTracker_tests.cpp
    RewardName_tests.cpp
    RewardEvaluation_tests.cpp
    RewardCache_tests.cpp
    TeamRewards_tests.cpp
    DefaultAction_tests.cpp
    MultiPartReward_tests.cpp
    AdaptiveRewardWeight_tests.cpp
    AdaptiveWeightSchedule_tests.cpp
    AdaptiveWeightPersistence_tests.cpp
    PerModeCriticStats_tests.cpp
    PerModeEntropy_tests.cpp
    AdvantageNormalization_tests.cpp
    PopArtStats_tests.cpp
    DecomposedCritic_tests.cpp
    DecomposedGAE_tests.cpp
    PerTeamSize_tests.cpp
    RewardWeight_tests.cpp
    AdaptiveWeightConfig_tests.cpp
    PersistedAdaptiveWeights_tests.cpp
    TrainingStage_tests.cpp
    HyperparameterOverrides_tests.cpp
    MachineSettings_tests.cpp
    MicroBatchFit_tests.cpp
    RewardAnalysis_tests.cpp
    DebugRenderFocus_tests.cpp
    JsonArchive_tests.cpp
    TrainingSetupSnapshot_tests.cpp
    RewardHeadLayout_tests.cpp
    CriticValueMath_tests.cpp
    CriticProbe_tests.cpp
    RewardDisplayRow_tests.cpp
    CriticHeadRows_tests.cpp
    ModelBenchmarkLibrary_tests.cpp
    CheckpointFingerprint_tests.cpp
    ModelBenchmarkExport_tests.cpp
    ModelBenchmarkRoster_tests.cpp
    MatchedEntropy_tests.cpp
    SnapshotEvaluation_tests.cpp
    Sha256_tests.cpp
    RemoteSyncCommand_tests.cpp
    RemoteSyncRunner_tests.cpp
    TrainingWorker_tests.cpp
    ToolWorkers_tests.cpp
    SimulatorUnavailableDialog_tests.cpp
    DebugBridge_tests.cpp
    ArenaDemo_tests.cpp
    SimulationEquivalence_tests.cpp
    SnapshotReplay_tests.cpp
    SimulationAnalysisOptions_tests.cpp
    SteadyStateSps_tests.cpp
    ChildProcess_tests.cpp
    MachineLoad_tests.cpp
    TuneMachineCommand_tests.cpp
    TuningRules_tests.cpp
    TuningSearch_tests.cpp
    ConsoleControl_tests.cpp
    CliArgs_tests.cpp
    CliResolve_tests.cpp
    Confirm_tests.cpp
    CommandTable_tests.cpp
    TrainCommand_tests.cpp
    ListCommands_tests.cpp
    RunLog_tests.cpp
    ModelCommands_tests.cpp
    BenchmarkCommands_tests.cpp
    DebugRenderTarget_tests.cpp
    DebugCommand_tests.cpp
    PlumbingCommands_tests.cpp
    PresetCommands_tests.cpp
    CreateBotCommand_tests.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/SimulationAnalysis/SnapshotReplay.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Cli/ConsoleControl.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Cli/CliArgs.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Cli/ClosestMatches.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Cli/CliResolve.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Cli/Confirm.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Cli/TextTable.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Cli/CommandTable.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Commands/PlumbingCommands.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Commands/PresetCommands.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Commands/CreateBotCommand.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Commands/TrainCommand.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Commands/TuneMachineCommand.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Commands/ListCommands.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Commands/ModelCommands.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Commands/DebugCommand.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Commands/AnalysisCommands.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Commands/BenchmarkCommands.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Commands/CheckGraphsCommand.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/Commands/EvaluationCommands.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/MachineTuning/TuningRules.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/MachineTuning/TuningSearch.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/MachineTuning/TuningTrial.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/SimulationAnalysis/AgentSetup.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/SimulationAnalysis/Inference.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/SimulationAnalysis/Options.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/SimulationAnalysis/SimulationAnalysis.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/SimulationAnalysis/SimulationState.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/SimulationAnalysis/SummaryAnalysis.cpp
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src/SimulationAnalysis/TraceOutput.cpp
)

target_include_directories(ForgeTrainingTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/ForgeTraining/src
    ${CMAKE_SOURCE_DIR}/ForgeTraining/Learner/src/private
    ${CMAKE_SOURCE_DIR}/ForgeTraining/Learner/Inference/src/private
    ${CMAKE_SOURCE_DIR}/ForgeGUI/src
    ${CMAKE_SOURCE_DIR}/ForgeConsoleTrainer/src
)

# The test encoder's own kernel, built as a bot builds its own.
rocketforge_add_cuda_kernels(ForgeTestEncoderKernels CustomEncoder/RowGateKernel.cu)
if(TARGET ForgeTestEncoderKernels)
    target_sources(ForgeTrainingTests PRIVATE $<TARGET_OBJECTS:ForgeTestEncoderKernels>)
endif()

# Agents brings the REGISTER_AGENT factories so AgentModelPaths_tests can resolve
# real agents via AgentRegistry::Create.
target_link_libraries(ForgeTrainingTests PRIVATE ForgeTraining Agents TrainingPlans GTest::gtest)
target_compile_features(ForgeTrainingTests PRIVATE cxx_std_20)
target_compile_definitions(ForgeTrainingTests PRIVATE FORGE_SOURCE_DIR="${CMAKE_SOURCE_DIR}" ROCKETFORGE_TESTS_HAVE_CHILD_PROCESS_MODES)
rocketforge_long_path_aware(ForgeTrainingTests)

# Added simulation engines that asked for the engine tests (rocketforge_add_sim_engine's CONFORMANCE_ID).
get_property(_rf_conformance_engine_ids GLOBAL PROPERTY ROCKETFORGE_CONFORMANCE_ENGINE_IDS)
if(_rf_conformance_engine_ids)
    list(JOIN _rf_conformance_engine_ids "," _rf_conformance_engine_id_list)
    set_property(SOURCE SimConformance_tests.cpp CustomSimEngine_tests.cpp APPEND PROPERTY
        COMPILE_DEFINITIONS "ROCKETFORGE_CONFORMANCE_ENGINE_IDS=${_rf_conformance_engine_id_list}")
endif()

# The embedded receivers and their module state run in their own process with local stand-ins for the SDK and viewer.
add_executable(ForgePythonBoundaryTests PythonBoundary_tests.cpp)
target_compile_features(ForgePythonBoundaryTests PRIVATE cxx_std_20)
target_link_libraries(ForgePythonBoundaryTests PRIVATE ForgePython GTest::gtest_main)
set(_python_fixture "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/python_boundary")
target_compile_definitions(ForgePythonBoundaryTests PRIVATE
    FORGE_TEST_PYTHON=$<BOOL:${ROCKETFORGE_WITH_PYTHON}> FORGE_PYTHON_FIXTURE="${_python_fixture}")
add_dependencies(ForgeTrainingTests ForgePythonBoundaryTests)
add_test(NAME PythonBoundary COMMAND ForgePythonBoundaryTests)
set_tests_properties(PythonBoundary PROPERTIES LABELS ForgeTrainingTests TIMEOUT 90
    ENVIRONMENT "PYTHONPATH=${_python_fixture};PYTHONDONTWRITEBYTECODE=1;WANDB_MODE=disabled")

# Tests of ForgeGUI's Qt-only units build only where Qt is installed.
# Without Qt, each such test file compiles to a single skipped test.
find_package(Qt6 COMPONENTS Core Sql QUIET)
if(Qt6_FOUND)
    target_sources(ForgeTrainingTests PRIVATE ${CMAKE_SOURCE_DIR}/ForgeGUI/src/ModelBenchmark/ModelBenchmarkLibrary.cpp)
    target_sources(ForgeTrainingTests PRIVATE ${CMAKE_SOURCE_DIR}/ForgeGUI/src/RemoteSync/RemoteSyncCommand.cpp)
    target_sources(ForgeTrainingTests PRIVATE ${CMAKE_SOURCE_DIR}/ForgeGUI/src/RemoteSync/RemoteSyncRunner.cpp)
    target_sources(ForgeTrainingTests PRIVATE ${CMAKE_SOURCE_DIR}/ForgeGUI/src/TrainingSetup/TrainingWorker.cpp)
    target_sources(ForgeTrainingTests PRIVATE ${CMAKE_SOURCE_DIR}/ForgeGUI/src/ModelBenchmark/ModelBenchmarkWorker.cpp)
    target_sources(ForgeTrainingTests PRIVATE ${CMAKE_SOURCE_DIR}/ForgeGUI/src/DebugBridge.cpp)
    set_target_properties(ForgeTrainingTests PROPERTIES AUTOMOC ON)
    target_link_libraries(ForgeTrainingTests PRIVATE Qt6::Core Qt6::Sql)
    target_compile_definitions(ForgeTrainingTests PRIVATE ROCKETFORGE_TESTS_HAVE_QT)

    if(WIN32)
        get_target_property(_tests_qmake_executable Qt6::qmake IMPORTED_LOCATION)
        get_filename_component(_tests_qt_bin_dir "${_tests_qmake_executable}" DIRECTORY)
        add_custom_command(TARGET ForgeTrainingTests POST_BUILD
            COMMAND "${_tests_qt_bin_dir}/windeployqt.exe"
                    --no-translations
                    "$<TARGET_FILE:ForgeTrainingTests>"
        )
    endif()
endif()

# Listing happens when CTest runs rather than as a post-build step, so builds never launch the exe.
gtest_discover_tests(ForgeTrainingTests
    DISCOVERY_MODE PRE_TEST
    DISCOVERY_TIMEOUT 60
    PROPERTIES TIMEOUT 120 LABELS ForgeTrainingTests
)

add_executable(ForgeBuildStorageProcessWorker BuildStorageProcessWorker.cpp)
rocketforge_long_path_aware(ForgeBuildStorageProcessWorker)
target_link_libraries(ForgeBuildStorageProcessWorker PRIVATE ForgeTraining)
target_compile_features(ForgeBuildStorageProcessWorker PRIVATE cxx_std_20)
add_dependencies(ForgeTrainingTests ForgeBuildStorageProcessWorker)

set_property(SOURCE BuildStorage_tests.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    BUILD_STORAGE_WORKER_PATH="$<TARGET_FILE:ForgeBuildStorageProcessWorker>")
