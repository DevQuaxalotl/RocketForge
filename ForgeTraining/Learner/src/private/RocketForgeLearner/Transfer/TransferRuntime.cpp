#include "TransferLearning.h"
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeLearner/Matches/PolicyMatchRunner.h>
#include <RocketForgeLearner/Metrics/DisplayedMetrics.h>
#include <RocketForgeLearner/Util/LoggedIteration.h>
#include <RocketForgeLearner/Util/Timer.h>
#include <RocketForgeLearner/Util/WelfordStat.h>
#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Networks/ModelNames.h>
#include <RLGymCPP/ThreadPool.h>
#include <fstream>
#include <random>

using namespace RocketForge;
using namespace RLGC;

namespace {
	// Every evaluation replays the same kickoffs, so results compare across evaluations.
	constexpr int EVALUATION_KICKOFF_SEED = 12345;

	// The teacher samples its legal actions and the student plays its most likely one, as TransferLearning.md describes.
	constexpr bool TEACHER_DETERMINISTIC = false;
	constexpr bool STUDENT_DETERMINISTIC = true;

	constexpr bool STEP_ASYNC = false;

	struct ObsTransform {
		std::vector<double> mean, scale;
		int entityPrefix = 0;

		void Update(BatchedWelfordStat& stats, float maxMean, float minStd) {
			mean = stats.GetMean();
			scale = stats.GetSTD();
			for (double& value : mean)
				value = std::clamp(value, -double(maxMean), double(maxMean));
			for (double& value : scale)
				value = 1.0 / std::max(value, double(minStd));
		}

		void Apply(float* row) const {
			const size_t normalizedWidth = entityPrefix && !mean.empty() ? entityPrefix : mean.size();
			for (size_t i = 0; i < normalizedWidth; i++)
				row[i] = static_cast<float>((row[i] - mean[i]) * scale[i]);
		}
	};

	int EncoderPrefix(const PartialModelConfig& model) {
		return model.HasEncoder() ? model.EncoderNormalizedPrefix() : EntityObsLayout::CARS_BEGIN;
	}

	ObsTransform LoadTeacherTransform(const TransferLearnConfig& config, int width) {
		ObsTransform transform;
		const PartialModelConfig& policy = config.teacherAgent ? config.teacherAgent->policy : config.oldPolicyConfig;
		const PartialModelConfig& shared = config.teacherAgent ? config.teacherAgent->sharedHead : config.oldSharedHeadConfig;
		const PartialModelConfig& model = shared.IsValid() ? shared : policy;
		if (model.HasEncoder())
			transform.entityPrefix = EncoderPrefix(model);
		else if (config.teacherAgent && config.teacherAgent->critic.HasEncoder())
			transform.entityPrefix = EncoderPrefix(config.teacherAgent->critic);

		TORCH_CHECK(transform.entityPrefix <= width, "Teacher encoder prefix exceeds observation width");
		const std::filesystem::path path = config.oldModelsPath / RUNNING_STATS_FILE_NAME;
		if (!std::filesystem::exists(path))
			return transform;

		std::ifstream input(path);
		const nlohmann::json saved = nlohmann::json::parse(input);
		if (saved.contains("obs_stat") && !saved.at("obs_stat").is_null()) {
			BatchedWelfordStat stats(width);
			const auto& fields = saved.at("obs_stat");
			const auto errors = JsonLoad(fields, stats);
			TORCH_CHECK(
				errors.empty() && fields.contains("count") && fields.contains("means") && fields.contains("vars") && stats.count >= 0,
				"Invalid teacher observation statistics"
			);
			TORCH_CHECK(stats.runningMeans.size() == width && stats.runningVariances.size() == width, "Teacher normalization width mismatch");
			for (size_t i = 0; i < stats.runningMeans.size(); i++)
				TORCH_CHECK(std::isfinite(stats.runningMeans[i]) && std::isfinite(stats.runningVariances[i]) && stats.runningVariances[i] >= 0,
					"Invalid teacher normalization values");
			transform.Update(stats, config.teacherMaxObsMean, config.teacherMinObsStd);
		}

		return transform;
	}

	class MatchObservations final : public ObsBuilder {
	public:
		MatchObservations(const Agent& agent, const ObsTransform& transform) :
				_builder(agent.MakeConfiguredObsBuilder()),
				_transform(transform) {}

		void Reset(const GameState& state) override { _builder->Reset(state); }

		FList BuildObs(const Player& player, const GameState& state) override {
			FList row;
			_builder->BuildObsInto(player, state, row);
			TORCH_CHECK(_transform.mean.empty() || _transform.mean.size() == row.size(), "Match normalization width mismatch");
			_transform.Apply(row.data());
			return row;
		}

	private:
		std::unique_ptr<ObsBuilder> _builder;
		ObsTransform _transform;
	};

	/** A side of the evaluation matches, which plays its highest-probability action, so it needs no sampling settings. */
	PolicyMatchRuntime MatchRuntime(
		const Agent& agent,
		RocketForge::NetworkSet& models,
		int width,
		const ObsTransform& transform,
		int group
	) {
		PolicyMatchRuntime runtime;

		std::unique_ptr<ActionParser> parser(agent.MakeActionParser());
		runtime.models = &models;
		runtime.runtimeGroup = group;
		runtime.obsSize = width;
		runtime.numActions = parser->GetActionAmount();
		runtime.usesActionMask = parser->UsesActionMask();

		runtime.carConfig = agent.carConfig;
		runtime.tickSkip = agent.tickSkip;
		runtime.actionDelay = agent.actionDelay;
		runtime.makeRuntimeComponents = [&agent, &transform] {
			return PolicyMatchRuntimeComponents{ std::make_unique<MatchObservations>(agent, transform),
				std::unique_ptr<ActionParser>(agent.MakeActionParser()) };
		};
		return runtime;
	}

	void CollectPolicyActions(
		RocketForge::NetworkSet& models,
		torch::Tensor observations,
		torch::Tensor masks,
		const std::vector<int64_t>& rows,
		int64_t microbatch,
		torch::Device device,
		bool deterministic,
		float temperature,
		float probabilityFloor,
		bool useCudaGraphs,
		std::vector<int>& actions
	) {
		if (rows.empty())
			return;
		// A single controller owns every row at either end of the fade.
		// In that case each microbatch is a contiguous view of the rollout.
		const bool contiguous = rows.size() == actions.size();
		const torch::Tensor indices = contiguous ? torch::Tensor{} : torch::tensor(rows);
		for (int64_t start = 0; start < static_cast<int64_t>(rows.size()); start += microbatch) {
			const int64_t end = std::min<int64_t>(start + microbatch, rows.size());
			auto batch = [&](const torch::Tensor& values) {
				return contiguous ? values.slice(0, start, end) : values.index_select(0, indices.slice(0, start, end));
			};
			torch::Tensor sampled;
			ModelManager::InferActionsFromModels(
				models,
				batch(observations).to(device),
				batch(masks).to(device),
				deterministic,
				temperature,
				&sampled,
				nullptr,
				probabilityFloor,
				useCudaGraphs
			);
			const auto result = TENSOR_TO_VEC<int>(sampled);
			for (int64_t i = start; i < end; ++i)
				actions[rows[i]] = result[i - start];
		}
	}

	void EvaluateTeacher(const TransferLearnConfig& config, const std::vector<PolicyMatchRuntime>& runtimes, Learner& learner, Report& report) {
		const RocketSim::GameMode gameMode = learner.Envs().arenas.front()->gameMode;

		for (int teamSize : config.evaluationTeamSizes) {
			PolicyMatchRunnerParams params;
			params.runtimes = runtimes;
			params.device = learner.TrainingAlgorithm().device;
			params.tickSkip = runtimes[0].tickSkip;
			params.actionDelay = runtimes[0].actionDelay;
			params.noGoalTicks = config.evaluationSeconds * CommonValues::TICKS_PER_SECOND;
			params.noGoalSteps = (params.noGoalTicks + params.tickSkip - 1) / params.tickSkip;
			const int games = config.evaluationGamesPerMode;
			params.numSlots = std::min<int>(games, learner.Envs().arenas.size());
			params.makeArena = [&](const PolicyMatchTask& task) {
				PolicyMatchArena arena;
				arena.arena = MakePolicyMatchArena(
					teamSize,
					runtimes[task.blueModel].carConfig,
					runtimes[task.orangeModel].carConfig,
					learner.Config().engine,
					gameMode
				);
				return arena;
			};

			int scheduled = 0, wins = 0, losses = 0, draws = 0;
			PolicyMatchSnapshot snapshot;
			params.fillPendingTasks = [&](std::vector<PolicyMatchTask>& pending, int active, int target) {
				while (scheduled < games && active + static_cast<int>(pending.size()) < target) {
					if (scheduled % 2 == 0) {
						const int seed = EVALUATION_KICKOFF_SEED + scheduled / 2;
						snapshot = SamplePolicyMatchStartState(
							PolicyMatchStartType::Kickoff,
							teamSize,
							runtimes[0].carConfig,
							seed,
							learner.Config().engine,
							gameMode
						);
					}

					PolicyMatchTask task;
					task.gameId = scheduled;
					task.teamSize = teamSize;
					task.blueModel = scheduled % 2;
					task.orangeModel = 1 - task.blueModel;
					task.snapshot = snapshot;
					pending.push_back(std::move(task));
					scheduled++;
				}
			};
			params.isSchedulingComplete = [&] { return scheduled == games; };
			params.onFinished = [&](const PolicyMatchFinish& match) {
				if (!match.goalScored)
					draws++;
				else if (match.winningModel == 0)
					wins++;
				else
					losses++;

				return false;
			};

			params.independentSlotTiming = runtimes[0].tickSkip != runtimes[1].tickSkip || runtimes[0].actionDelay != runtimes[1].actionDelay;
			if (params.independentSlotTiming)
				RunPolicyMatchVariableTimingSlots(params);
			else
				RunPolicyMatchSlots(params);

			const std::string prefix = "Transfer/Matches/" + std::to_string(teamSize) + "v" + std::to_string(teamSize) + "/";
			report[prefix + "Games"] = wins + draws + losses;
			report[prefix + "Wins"] = wins;
			report[prefix + "Draws"] = draws;
			report[prefix + "Losses"] = losses;
			if (wins + losses > 0)
				report[prefix + "Goal Share"] = double(wins) / (wins + losses);

			RG_LOG("[Transfer evaluation] " << teamSize << "v" << teamSize << " student vs teacher: " << wins << " W / " << draws << " D / " << losses << " L");
		}
	}

	/** The metrics the console shows for a transfer iteration, with whichever evaluation results the report holds. */
	std::vector<std::string> TransferDisplayedMetrics(const Report& report) {
		std::vector<std::string> keys = TransferConsoleMetricKeys();

		for (const auto& [key, value] : report.data) {
			if (key.starts_with("Transfer/Matches/"))
				keys.push_back(key);
		}

		return keys;
	}

	/** Rejects a transfer that can't start, and returns the teacher's identity, which a resumed transfer must match. */
	std::string CheckTransferStart(
		const TransferLearnConfig& config,
		const std::string& resumedTeacher,
		const LearnerRuntimeConfig& runtimeConfig,
		const EnvSet& envs
	) {
		TransferLearning::ValidateConfig(config);
		TORCH_CHECK(config.makeOldObsFn && config.makeOldActFn, "Transfer requires teacher observation and action factories");

		const std::string identity =
			config.teacherIdentity.empty() ? std::filesystem::canonical(config.oldModelsPath).string() : config.teacherIdentity;
		TORCH_CHECK(resumedTeacher.empty() || resumedTeacher == identity, "Cannot resume transfer with a different teacher checkpoint");

		if (!runtimeConfig.checkpointFolder.empty()) {
			const auto parent = std::filesystem::weakly_canonical(config.oldModelsPath).parent_path();
			TORCH_CHECK(
				parent != std::filesystem::weakly_canonical(runtimeConfig.checkpointFolder),
				"Use a durable teacher checkpoint outside the student's rolling checkpoint folder"
			);
		}

		TORCH_CHECK(!envs.arenas.empty() && !envs.state.gameStates.front().players.empty(), "Transfer requires a populated training arena");

		const RocketSim::GameMode studentMode = envs.arenas.front()->gameMode;
		TORCH_CHECK(
			!config.teacherAgent || config.teacherAgent->gameMode == studentMode,
			"The teacher plays ",
			FormatGameModeName(config.teacherAgent->gameMode),
			" but the student trains in ",
			FormatGameModeName(studentMode),
			". Transfer needs a teacher trained in the student's game mode."
		);

		return identity;
	}

	/** The teacher's observation builder and action parser for each arena, and the widths they produce. */
	struct TeacherEnvs {
		std::vector<std::unique_ptr<ObsBuilder>> obsBuilders;
		std::vector<std::unique_ptr<ActionParser>> actionParsers;
		RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR;
		int obsSize = 0;
		int numActions = 0;
	};

	/**
	 * Builds the teacher's builder and parser for each arena and measures its observation width.
	 * Without a transfer action map, the teacher's action table must match the student's.
	 */
	TeacherEnvs MakeTeacherEnvs(const TransferLearnConfig& config, const EnvSet& envs, int studentNumActions) {
		TeacherEnvs teacher;

		for (size_t i = 0; i < envs.arenas.size(); i++) {
			teacher.obsBuilders.emplace_back(config.makeOldObsFn());
			TORCH_CHECK(teacher.obsBuilders.back(), "Teacher observation factory returned null");
			teacher.obsBuilders.back()->Reset(envs.state.gameStates[i]);
			teacher.actionParsers.emplace_back(config.makeOldActFn());
			TORCH_CHECK(teacher.actionParsers.back(), "Teacher action factory returned null");
			teacher.actionParsers.back()->ResetRuntimeActionOverride();
		}

		teacher.gameMode = envs.arenas.front()->gameMode;
		teacher.numActions = teacher.actionParsers.front()->GetActionAmount();

		for (size_t i = 0; i < teacher.actionParsers.size(); i++) {
			TORCH_CHECK(
				teacher.numActions > 0 && teacher.actionParsers[i]->GetActionAmount() == teacher.numActions,
				"All teacher arenas must have the same positive action count"
			);

			if (!config.mapActsFn) {
				TORCH_CHECK(
					teacher.actionParsers[i]->GetActionAmount() == studentNumActions &&
						teacher.actionParsers[i]->GetPolicyCompatibilityKey() == envs.actionParsers[i]->GetPolicyCompatibilityKey(),
					"Teacher and student action tables differ. Supply a transfer action map in student action order."
				);
			}
		}

		// Measuring the width builds one observation, so the builder starts its episode again afterwards.
		const GameState& sampleState = envs.state.gameStates.front();
		FList sample;
		teacher.obsBuilders[0]->BuildObsInto(sampleState.players[0], sampleState, sample);
		teacher.obsSize = static_cast<int>(sample.size());
		teacher.obsBuilders[0]->Reset(envs.state.gameStates[0]);

		return teacher;
	}

	/** Loads the teacher's networks frozen: in eval mode, with no parameter taking gradients. */
	std::unique_ptr<NetworkSet> LoadTeacherNetworks(const TransferLearnConfig& config, const TeacherEnvs& envs, torch::Device device) {
		RG_NO_GRAD;

		std::unique_ptr<NetworkSet> teacher;

		if (config.teacherAgent) {
			teacher = config.teacherAgent->MakeInferenceNetworks(envs.obsSize, envs.numActions, device);
		} else {
			NetworkSetConfig networks;
			networks.gameMode = envs.gameMode;
			networks.sharedHead = config.oldSharedHeadConfig;
			networks.policy = config.oldPolicyConfig;
			teacher = std::make_unique<NetworkSet>(networks, NetworkShape{envs.obsSize, envs.numActions}, device);
		}

		teacher->Load(config.oldModelsPath);

		for (Model* model : teacher->Models()) {
			model->eval();
			for (auto& parameter : model->parameters())
				parameter.requires_grad_(false);
		}

		return teacher;
	}

	/**
	 * One transfer batch, one row per player per step in step order:
	 * what the student and the teacher each saw and could do, and whether the student played the row.
	 */
	struct TransferBatch {
		std::vector<float> studentObs;
		std::vector<float> teacherObs;
		std::vector<uint8_t> studentMasks;
		std::vector<uint8_t> teacherMasks;

		/** Each row's teacher action index for every student action; empty without a transfer action map. */
		std::vector<int> actionMaps;

		std::vector<uint8_t> studentPlayed;
		int64_t stepsCollected = 0;

		int studentObsSize = 0;
		int studentNumActions = 0;
		int teacherObsSize = 0;
		int teacherNumActions = 0;

		/** Sizes every buffer for this many rows; a buffer that is already that size keeps its memory. */
		void Resize(size_t rows, bool hasActionMaps) {
			studentObs.resize(rows * studentObsSize);
			teacherObs.resize(rows * teacherObsSize);
			studentMasks.resize(rows * studentNumActions);
			teacherMasks.resize(rows * teacherNumActions);
			actionMaps.resize(hasActionMaps ? rows * studentNumActions : 0);
			studentPlayed.resize(rows);
		}
	};

	/** Trains the student to imitate the teacher on the batch. */
	void TrainStudent(
		PPOLearner& algorithm,
		const NetworkSet& teacher,
		TransferBatch& batch,
		const TransferLearnConfig& config,
		Report& report
	) {
		// from_blob doesn't copy: these tensors view the batch's CPU buffers, which outlive the update.
		const int64_t rows = batch.stepsCollected;
		torch::Tensor studentObs = torch::from_blob(batch.studentObs.data(), {rows, batch.studentObsSize});
		torch::Tensor teacherObs = torch::from_blob(batch.teacherObs.data(), {rows, batch.teacherObsSize});
		torch::Tensor studentMasks = torch::from_blob(batch.studentMasks.data(), {rows, batch.studentNumActions}, torch::kUInt8);
		torch::Tensor teacherMasks = torch::from_blob(batch.teacherMasks.data(), {rows, batch.teacherNumActions}, torch::kUInt8);
		torch::Tensor actionMaps;
		if (!batch.actionMaps.empty())
			actionMaps = torch::from_blob(batch.actionMaps.data(), {rows, batch.studentNumActions}, torch::kInt32);

		algorithm.TransferLearn(
			teacher,
			studentObs,
			teacherObs,
			studentMasks,
			teacherMasks,
			actionMaps,
			report,
			config,
			torch::from_blob(batch.studentPlayed.data(), {rows}, torch::kUInt8)
		);

		report["Transfer/Student Played Fraction"] =
			double(std::count(batch.studentPlayed.begin(), batch.studentPlayed.end(), uint8_t{1})) / batch.stepsCollected;
	}

	/**
	 * Collects transfer batches: steps every arena with the student or the teacher controlling each episode,
	 * and records both the student's and the teacher's view of every player's decision.
	 * The share of episodes the student controls follows TransferLearnConfig::StudentShare.
	 */
	class TransferCollector {
	public:
		/**
		 * Draws who controls each arena's first episode and starts the student's standardization from the learner's statistics.
		 * learner, config, teacher and teacherTransform must outlive the collector.
		 */
		TransferCollector(
			Learner& learner,
			const TransferLearnConfig& config,
			TeacherEnvs teacherEnvs,
			NetworkSet& teacher,
			const ObsTransform& teacherTransform
		);

		/** Steps the arenas until the batch holds at least batchSize rows, a whole step at a time. The next call reuses the batch. */
		TransferBatch& Collect(int batchSize, Report& report);

	private:
		/** One step's rows: whose policy chooses each row's action, and the parser that applies it. */
		struct StepRows {
			std::vector<int64_t> teacherRows;
			std::vector<int64_t> studentRows;
			std::vector<ActionParser*> parsers;
		};

		bool DrawStudentEpisode(uint64_t collected);

		/** Marks every teacher-controlled episode as ended. */
		void EndTeacherEpisodes();

		/** Resets ended episodes, the teacher's builders and parsers with them, and draws who controls each new episode. */
		void ResetEndedEpisodes(uint64_t collected);

		/** Counts the step's observations in the student's running statistics, which its networks apply each iteration. */
		void SampleStudentObsStats();

		/**
		 * Writes the step's student and teacher rows into the batch after its collected steps,
		 * and sets each arena's decision timing for its controller.
		 */
		StepRows RecordStep();

		/** RecordStep for one arena's players, which may run at the same time as other arenas'. */
		void RecordArena(int arenaIdx, StepRows& rows);

		/** Each player's action, chosen by whichever policy controls the player's episode. */
		std::vector<int> InferActions(const StepRows& rows);

		Learner& _learner;
		const TransferLearnConfig& _config;
		TeacherEnvs _teacherEnvs;
		NetworkSet& _teacher;
		const ObsTransform& _teacherTransform;
		std::mt19937_64 _episodeRng;
		EnvSet::DecisionTiming _studentTiming;
		EnvSet::DecisionTiming _teacherTiming;

		/** Per arena: whether the student controls the current episode. */
		std::vector<uint8_t> _studentControl;

		/** Kept between collections, because allocating this much memory anew takes longer than filling it. */
		TransferBatch _batch;
	};

	TransferCollector::TransferCollector(
		Learner& learner,
		const TransferLearnConfig& config,
		TeacherEnvs teacherEnvs,
		NetworkSet& teacher,
		const ObsTransform& teacherTransform
	) :
			_learner(learner),
			_config(config),
			_teacherEnvs(std::move(teacherEnvs)),
			_teacher(teacher),
			_teacherTransform(teacherTransform),
			_episodeRng(static_cast<uint64_t>(learner.Config().randomSeed) + learner.TransferTimesteps()) {
		EnvSet& envs = learner.Envs();
		_studentTiming = {envs.config.tickSkip, envs.config.actionDelay};
		_teacherTiming = _studentTiming;
		if (config.teacherAgent)
			_teacherTiming = {config.teacherAgent->tickSkip, config.teacherAgent->actionDelay};
		TORCH_CHECK(
			_teacherTiming.tickSkip > 0 && _teacherTiming.actionDelay >= 0 && _teacherTiming.actionDelay <= _teacherTiming.tickSkip,
			"Invalid teacher decision timing"
		);

		envs.episodeTimings.resize(envs.arenas.size());
		_studentControl.resize(envs.arenas.size());
		for (auto& owner : _studentControl)
			owner = DrawStudentEpisode(learner.TransferTimesteps());

		_batch.studentObsSize = learner.ObsSize();
		_batch.studentNumActions = learner.NumActions();
		_batch.teacherObsSize = _teacherEnvs.obsSize;
		_batch.teacherNumActions = _teacherEnvs.numActions;
	}

	TransferBatch& TransferCollector::Collect(int batchSize, Report& report) {
		RG_NO_GRAD;

		EnvSet& envs = _learner.Envs();

		// A simulator step collects one decision per player across all arenas.
		const int players = envs.state.numPlayers;
		const size_t capacity = (static_cast<size_t>(batchSize) + players - 1) / players * players;
		_batch.Resize(capacity, bool(_config.mapActsFn));

		for (_batch.stepsCollected = 0; _batch.stepsCollected < batchSize; _batch.stepsCollected += players) {
			const uint64_t collected = _learner.TransferTimesteps() + _batch.stepsCollected;

			// End the last teacher episodes at the first decision boundary after the fade.
			if (collected >= TransferLearnConfig::FADE_TIMESTEPS)
				EndTeacherEpisodes();

			// Reset finished episodes and choose who controls each new one.
			ResetEndedEpisodes(collected);

			SampleStudentObsStats();

			// Record both views of every player's decision, before stepping clears the events observation builders read.
			const StepRows rows = RecordStep();

			// Infer: the teacher and the student each choose actions for their own rows.
			const std::vector<int> actions = InferActions(rows);

			// Step every arena, each player through the parser of whoever controls its episode.
			envs.StepFirstHalf(STEP_ASYNC, rows.parsers);
			envs.StepSecondHalf(actions, rows.parsers, STEP_ASYNC);

			if (_learner.StepCallback())
				_learner.StepCallback()(&_learner, envs.state.gameStates, report);
		}

		return _batch;
	}

	bool TransferCollector::DrawStudentEpisode(uint64_t collected) {
		return std::generate_canonical<double, 53>(_episodeRng) < TransferLearnConfig::StudentShare(collected);
	}

	void TransferCollector::EndTeacherEpisodes() {
		EnvSet& envs = _learner.Envs();

		for (size_t i = 0; i < _studentControl.size(); i++) {
			if (!_studentControl[i])
				envs.state.terminals[i] = true;
		}
	}

	void TransferCollector::ResetEndedEpisodes(uint64_t collected) {
		EnvSet& envs = _learner.Envs();
		const auto terminals = envs.state.terminals;
		envs.Reset();

		for (int i = 0; i < envs.arenas.size(); i++) {
			if (terminals[i]) {
				_teacherEnvs.obsBuilders[i]->Reset(envs.state.gameStates[i]);
				_teacherEnvs.actionParsers[i]->ResetRuntimeActionOverride();
				_studentControl[i] = DrawStudentEpisode(collected);
			}
		}
	}

	void TransferCollector::SampleStudentObsStats() {
		BatchedWelfordStat* obsStats = _learner.ObsStats();
		if (!obsStats)
			return;

		EnvSet& envs = _learner.Envs();
		const int countedWidth = _learner.Config().networks.StandardizedWidth(_learner.ObsSize());
		for (int row = 0; row < envs.state.numPlayers; row++)
			obsStats->IncrementRow(&envs.state.obs.At(row, 0), countedWidth);
	}

	TransferCollector::StepRows TransferCollector::RecordStep() {
		EnvSet& envs = _learner.Envs();
		const int players = envs.state.numPlayers;

		StepRows rows;
		rows.parsers.resize(players);

		// Each arena has its own builder and parser for the teacher, as it does for the student, so arenas record at the same time.
		RunJobsAndRethrow([&](int arenaIdx) { RecordArena(arenaIdx, rows); }, static_cast<int>(envs.arenas.size()));

		for (int player = 0; player < players; player++) {
			const int64_t row = _batch.stepsCollected + player;
			const uint8_t* teacherMask = &_batch.teacherMasks[row * _batch.teacherNumActions];

			// An empty teacher mask has no distribution to sample.
			// Leave its action at zero and retain the empty mask so this row also contributes no imitation loss.
			if (_batch.studentPlayed[row])
				rows.studentRows.push_back(player);
			else if (std::any_of(teacherMask, teacherMask + _batch.teacherNumActions, [](uint8_t legal) { return legal != 0; }))
				rows.teacherRows.push_back(player);
		}

		// The mapping function is one object that every arena shares, so it only ever runs on this thread.
		if (_config.mapActsFn) {
			int64_t row = _batch.stepsCollected;

			for (const GameState& state : envs.state.gameStates) {
				for (const Player& player : state.players) {
					const std::vector<int> actionMap = _config.mapActsFn(player, state);
					if (actionMap.size() != _batch.studentNumActions)
						RG_ERR_CLOSE("StartTransferLearn: Your action map must have the same size as the new action parser's actions");
					std::copy(actionMap.begin(), actionMap.end(), _batch.actionMaps.begin() + row * _batch.studentNumActions);
					row++;
				}
			}
		}

		return rows;
	}

	void TransferCollector::RecordArena(int arenaIdx, StepRows& rows) {
		EnvSet& envs = _learner.Envs();
		const GameState& state = envs.state.gameStates[arenaIdx];
		const bool student = _studentControl[arenaIdx];
		ObsBuilder& teacherObsBuilder = *_teacherEnvs.obsBuilders[arenaIdx];
		ActionParser& teacherParser = *_teacherEnvs.actionParsers[arenaIdx];
		envs.episodeTimings[arenaIdx] = student ? _studentTiming : _teacherTiming;

		FList obs;
		int playerIdx = envs.state.arenaPlayerStartIdx[arenaIdx];

		for (const Player& player : state.players) {
			const int64_t row = _batch.stepsCollected + playerIdx;

			// The teacher's view.
			obs.clear();
			teacherObsBuilder.BuildObsInto(player, state, obs);
			const std::vector<uint8_t> mask = teacherParser.LegalActions(player, state);
			TORCH_CHECK(
				obs.size() == _batch.teacherObsSize && mask.size() == _batch.teacherNumActions,
				"Teacher observation or action width changed during collection"
			);
			_teacherTransform.Apply(obs.data());
			std::copy(obs.begin(), obs.end(), _batch.teacherObs.begin() + row * _batch.teacherObsSize);
			std::copy(mask.begin(), mask.end(), _batch.teacherMasks.begin() + row * _batch.teacherNumActions);

			// The student's view. A demolished player's action has no effect until respawn, so none counts as legal.
			std::copy_n(&envs.state.obs.At(playerIdx, 0), _batch.studentObsSize, _batch.studentObs.begin() + row * _batch.studentObsSize);
			const auto studentMask = _batch.studentMasks.begin() + row * _batch.studentNumActions;
			if (player.isDemoed)
				std::fill_n(studentMask, _batch.studentNumActions, uint8_t{0});
			else
				std::copy_n(&envs.state.actionMasks.At(playerIdx, 0), _batch.studentNumActions, studentMask);

			rows.parsers[playerIdx] = student ? envs.actionParsers[arenaIdx] : &teacherParser;
			_batch.studentPlayed[row] = student;
			playerIdx++;
		}
	}

	std::vector<int> TransferCollector::InferActions(const StepRows& rows) {
		EnvSet& envs = _learner.Envs();
		PPOLearner& student = _learner.TrainingAlgorithm();
		const int64_t rowCount = envs.state.numPlayers;

		torch::Tensor teacherObs =
			torch::from_blob(_batch.teacherObs.data() + _batch.stepsCollected * _batch.teacherObsSize, {rowCount, _batch.teacherObsSize});
		torch::Tensor teacherMasks = torch::from_blob(
			_batch.teacherMasks.data() + _batch.stepsCollected * _batch.teacherNumActions,
			{rowCount, _batch.teacherNumActions},
			torch::kUInt8
		);
		torch::Tensor studentObs = torch::from_blob(envs.state.obs.data.data(), {rowCount, _batch.studentObsSize});
		torch::Tensor studentMasks =
			torch::from_blob(envs.state.actionMasks.data.data(), {rowCount, _batch.studentNumActions}, torch::kUInt8);

		std::vector<int> actions(rowCount);
		const int64_t microbatch = _config.microBatchSize > 0 ? _config.microBatchSize : rowCount;
		const bool useCudaGraphs = student.Config().rollout.useCudaGraphs && student.device.is_cuda();

		CollectPolicyActions(
			_teacher,
			teacherObs,
			teacherMasks,
			rows.teacherRows,
			microbatch,
			student.device,
			TEACHER_DETERMINISTIC,
			_config.teacherTemperature,
			_config.teacherProbabilityFloor,
			useCudaGraphs,
			actions
		);

		CollectPolicyActions(
			student.Networks(),
			studentObs,
			studentMasks,
			rows.studentRows,
			microbatch,
			student.device,
			STUDENT_DETERMINISTIC,
			student.Config().networks.inference.temperature,
			student.Config().networks.inference.minActionProbability,
			useCudaGraphs,
			actions
		);

		return actions;
	}
}

void RocketForge::Learner::StartTransferLearn(const TransferLearnConfig& tlConfig) {
	const LearnerRuntimeConfig& runtimeConfig = _config.runtime;

	RG_LOG("Starting transfer learning...");
	const std::string identity = CheckTransferStart(tlConfig, _transferTeacher, runtimeConfig, *_envSet);
	const bool resuming = !_transferTeacher.empty();

	// Prepare the teacher: a builder and parser for each arena, its frozen networks, and its observation standardization.
	TeacherEnvs teacherEnvs = MakeTeacherEnvs(tlConfig, *_envSet, _numActions);
	const std::unique_ptr<NetworkSet> teacher = LoadTeacherNetworks(tlConfig, teacherEnvs, _algorithm->device);
	const int teacherObsSize = teacherEnvs.obsSize;

	// A teacher whose networks carry an input affine standardizes its observations itself.
	Model* teacherInput = teacher->SharedHead() ? teacher->SharedHead() : &teacher->Policy();
	ObsTransform teacherTransform;
	if (!teacherInput->GetInputAffine().defined())
		teacherTransform = LoadTeacherTransform(tlConfig, teacherObsSize);

	TransferCollector collector(*this, tlConfig, std::move(teacherEnvs), *teacher, teacherTransform);

	// Evaluation matches play the student against the teacher, each through its own observation standardization.
	// The student's networks standardize their own inputs, and the runtimes keep both transforms by reference.
	const ObsTransform studentTransform = {};
	std::vector<PolicyMatchRuntime> runtimes;
	if (!tlConfig.evaluationTeamSizes.empty()) {
		TORCH_CHECK(tlConfig.studentAgent && tlConfig.teacherAgent, "Transfer evaluation requires both agents");
		runtimes.push_back(MatchRuntime(*tlConfig.studentAgent, _algorithm->Networks(), _obsSize, studentTransform, 0));

		// A stage override of the timing reaches the learner's config, not the agent.
		runtimes[0].tickSkip = _config.tickSkip;
		runtimes[0].actionDelay = _config.actionDelay;

		runtimes.push_back(MatchRuntime(*tlConfig.teacherAgent, *teacher, teacherObsSize, teacherTransform, 1));
	}

	_algorithm->BeginTransfer(tlConfig.lr, resuming ? _loadedCheckpoint : std::filesystem::path{});
	_transferTeacher = identity;

	// A run that is already at its target or stopped saves and returns without collecting.
	if (StopIfTargetReached()) {
		SaveFinalCheckpoint();
		return;
	}

	const uint64_t target = runtimeConfig.stopAtTotalTimesteps ? runtimeConfig.stopAtTotalTimesteps : UINT64_MAX;
	try {
		const auto runIteration = [&](const char*& phase) {
			FreezeObservationStats();

			Report report = {};

			// Collect: step every arena until the batch is full, pairing each student row with the teacher's.
			const int batchSize = static_cast<int>(std::min<uint64_t>(tlConfig.batchSize, target - _totalTimesteps));
			phase = "collecting";
			Timer collectionTimer = {};
			TransferBatch& batch = collector.Collect(batchSize, report);
			const float collectionTime = collectionTimer.Elapsed();

			// Update: train the student on the batch.
			phase = "training the student";
			Timer consumptionTimer = {};
			TrainStudent(*_algorithm, *teacher, batch, tlConfig, report);
			const float consumptionTime = consumptionTimer.Elapsed();

			// Count the batch, and evaluate against the teacher when an evaluation interval ends.
			phase = "evaluating and reporting";
			const uint64_t prevTimesteps = AdvanceProgress(batch.stepsCollected, report);
			report["Progress/Collected Timesteps"] = batch.stepsCollected;

			_transferIterations++;
			const uint64_t prevTransferTimesteps = _transferTimesteps;
			_transferTimesteps += batch.stepsCollected;
			const uint64_t interval = tlConfig.evaluationIntervalSteps;

			if (prevTransferTimesteps / interval != _transferTimesteps / interval) {
				Timer evaluationTimer = {};
				EvaluateTeacher(tlConfig, runtimes, *this, report);
				report["Transfer/Evaluation Time"] = evaluationTimer.Elapsed();
			}

			// Evaluation stays out of the iteration time, or the overall speed would drop on every evaluation iteration.
			// The GUI adds the evaluation time to its estimate separately.
			const double iterationTime = collectionTime + consumptionTime;
			report.SetPerSecond("Progress/Collection Steps Per Second", batch.stepsCollected, collectionTime);
			report.SetPerSecond("Progress/Consumption Steps Per Second", batch.stepsCollected, consumptionTime);
			report["Progress/Steps Per Second"] = iterationTime > 0 ? batch.stepsCollected / iterationTime : 0;
			report["Timing/Collection Time"] = collectionTime;
			report["Timing/Consumption Time"] = consumptionTime;
			report["Timing/Iteration Time"] = iterationTime;
			report["Transfer/Next Evaluation"] = (_transferTimesteps / interval + 1) * interval;

			// Report the iteration.
			report["Transfer/Timesteps"] = _transferTimesteps;
			report["Transfer/Student Episode Probability"] = TransferLearnConfig::StudentShare(_transferTimesteps);
			report.Finish();
			PublishReport(report, TransferDisplayedMetrics(report));

			// Save: always at the target or a stop, otherwise on the save interval; then end at a stop or the iteration limit.
			phase = "saving";
			return SaveAndCheckRunEnd(prevTimesteps);
		};

		while (!RunLoggedIteration(_totalTimesteps, runIteration)) {
		}
	} catch (std::exception& e) {
		RG_ERR_CLOSE("Exception thrown during transfer learn loop: " << e.what());
	}
}
