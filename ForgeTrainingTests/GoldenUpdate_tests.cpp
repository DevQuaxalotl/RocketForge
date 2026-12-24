#include <gtest/gtest.h>

#include "GoldenRecording.h"
#include "TestSupport.h"

#include <RocketForgeLearner/Algorithms/PPG/PPGLearner.h>
#include <RocketForgeLearner/Critic/DecomposedCritic.h>
#include <RocketForgeLearner/AddOns/EntropyControl/EntropyController.h>
#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/AddOns/Fisher/FisherController.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Critic/PopArtStats.h>
#include <RocketForgeLearner/AddOns/SelfImitation/SelfImitation.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RLGymCPP/TerminalConditions/TerminalCondition.h>

#include <torch/cuda.h>
#include <torch/serialize.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>

// Golden-update tests: one recorded Learn() per learner configuration, replayed against the current code.
// The recordings are local files named by FORGE_GOLDEN_UPDATE_DIR, made once on a reference version of the learner;
// FORGE_GOLDEN_RECORD=1 writes them instead of checking them,
// and FORGE_GOLDEN_CASES (comma-separated labels) limits that to the cases named, still checking the rest.
// A recording holds everything the update reads (weights, optimizer and feature state, experience)
// and everything it writes, so a rewritten learner can be checked against it through a save converter.

using namespace RocketForge;
using RocketForgeTests::Golden::CpuRounding;
using RocketForgeTests::Golden::RoundingFor;
namespace fs = std::filesystem;

namespace {
	constexpr int DENSE_OBS_SIZE = 12;
	constexpr int NUM_ACTIONS = 5;
	constexpr int64_t ROWS = 64;
	constexpr int ATTENTION_TEAM_SIZE = 1;
	constexpr uint64_t CASE_SEED = 20261201;
	constexpr int BUFFER_SEED = 77;
	constexpr int64_t SELF_IMITATION_SEED = 991;
	constexpr uint64_t GUIDING_POLICY_SEED = 4417;
	const std::vector<std::string> HEAD_NAMES = { "Alpha", "Beta", "Gamma" };
	const std::string ENTROPY_IDENTITY = "golden-update";
	const std::string FISHER_IDENTITY = "golden-update";

	struct GoldenCase {
		std::string label;
		std::function<void(RocketForge::LearnerConfig&)> configure;
		bool decomposedCritic = false;
		bool popArt = false;
		bool ppg = false;
		bool attention = false;
		int warmupUpdates = 2;
		bool cudaOnly = false;

		/** Never re-recorded: its recording was copied from the source revision that produced it. */
		bool archived = false;

		/** Trains in reduced precision on the GPU, so its GPU check needs a much looser tolerance. */
		bool lowPrecision = false;
	};

	RocketForge::LearnerConfig MakeBaseConfig() {
		RocketForge::LearnerConfig config = {};
		RocketForge::ApplyVersion1Defaults(config);

		// Each case names its precision, so recordings made on CUDA keep their format when the default changes.
		config.compute.trainingPrecision = TrainingPrecision::FP32;
		config.rollout.timestepsPerIteration = ROWS;
		config.rollout.batchSize = ROWS / 2;
		config.rollout.microBatchSize = ROWS / 4;
		config.PPO().epochs = 2;
		config.training.policy.learningRate = 1e-3f;
		config.training.critic.learningRate = 1e-3f;
		config.policyUpdate.entropyScale = 0.01f;
		config.rollout.useCudaGraphs = false;
		config.compute.useTrainingGraphs = false;

		// The fork features are off unless a case turns one on.
		config.PPO().useGoalCritic.reset();
		config.critic.useHlGauss.reset();
		config.PPO().useReachability.reset();

		config.networks.policy.activationType = config.networks.critic.activationType = config.networks.sharedHead.activationType =
			RocketForge::ModelActivationType::RELU;
		config.auxiliaryActivation = RocketForge::ModelActivationType::LEAKY_RELU;

		config.PPO().useSelfImitation.reset();
		config.PPO().useEntropyController.reset();
		config.critic.networkCount = 1;
		config.policyUpdate.useFisherPenalty.reset();
		config.policyUpdate.policyObjective.mode = PolicyObjective::ClippedPPO;
		config.training.policy.optimizer = ModelOptimType::ADAM;

		config.networks.policy.layerSizes = { 16, 16 };
		config.networks.critic.layerSizes = { 16, 16 };
		return config;
	}

	void UseAttention(RocketForge::LearnerConfig& config, bool selfAttention, ModelActivationType activation = ModelActivationType::RELU) {
		using namespace RocketForge::Entity;
		const Tokens tokens = selfAttention ? Tokens::All : Tokens::Self;
		const Block read = selfAttention ? Block{SelfAttention{Tokens::All, 2}} : Block{CrossAttention{Tokens::Self, Tokens::Field, 2}};
		for (PartialModelConfig* model : {&config.networks.policy, &config.networks.critic})
			model->encoder = EncoderPlan{.width = 16, .layers = {read, FeedForward{tokens, 16, activation}}};
	}

	void UseGoldenPPG(RocketForge::LearnerConfig& config) {
		RocketForge::PPGConfig& ppg = config.UsePPG();
		ppg.policyEpochs = 2;
		ppg.criticEpochs = 1;
		ppg.auxiliary.phaseInterval = 1;
		ppg.auxiliary.epochs = 1;
		ppg.auxiliary.batchSize = ROWS / 2;
	}

	void UseFisherPPG(RocketForge::LearnerConfig& config) {
		UseGoldenPPG(config);
		config.policyUpdate.normalizeAdvantages = true;
		config.training.policy.gradClipNorm = .18f;
		auto& fisher = config.policyUpdate.useFisherPenalty.emplace();
		fisher.rowsPerBatch = 24;
		fisher.rowsPerChunk = 16;
	}

	/**
	 * Saves a seeded, untrained policy for the guiding-policy loss and returns its folder.
	 * It draws from the CPU generator under its own seed and then restores the generator,
	 * so building a case's config never shifts the draws of the learner or experience built after it.
	 */
	fs::path SaveGuidingPolicy(const RocketForge::LearnerConfig& config) {
		at::Generator generator = at::globalContext().defaultGenerator(c10::DeviceType::CPU);
		torch::Tensor savedState;
		{
			std::lock_guard<std::mutex> lock(generator.mutex());
			savedState = generator.get_state();
			generator.set_current_seed(GUIDING_POLICY_SEED);
		}

		const fs::path folder = RocketForgeTests::TestTempDir("guiding-policy");
		RocketForge::NetworkSet(config.networks, {DENSE_OBS_SIZE, NUM_ACTIONS}, torch::kCPU).Save(folder);

		std::lock_guard<std::mutex> lock(generator.mutex());
		generator.set_state(savedState);
		return folder;
	}

	void UseGuidingPolicy(RocketForge::LearnerConfig& config) {
		RocketForge::GuidingPolicyConfig& guiding = config.policyUpdate.guidingPolicy.emplace();
		guiding.path = SaveGuidingPolicy(config);
		guiding.strength = 0.5f;
	}

	/** Every capture-safe add-on at once, so their losses add in MakeUpdateAddOns order and their hooks share each batch. */
	void UseEveryCaptureSafeAddOn(RocketForge::LearnerConfig& config) {
		config.networks.sharedHead.layerSizes = {16};
		config.networks.sharedHead.addOutputLayer = false;

		config.policyUpdate.entropyScale = 0.018f;
		config.PPO().useEntropyController.emplace().mode = EntropyControlMode::Adaptive;
		config.PPO().useEntropyController->arenaGroups = EntropyControllerConfig::MIN_ARENA_GROUPS;
		config.PPO().useEntropyController->windowTimesteps = EntropyController::MIN_WINDOW_UPDATES * ROWS;

		RocketForge::FisherPenaltyConfig& fisher = config.policyUpdate.useFisherPenalty.emplace();
		fisher.rowsPerBatch = 24;
		fisher.rowsPerChunk = 16;

		config.PPO().useSelfImitation.emplace();
		config.PPO().useGoalCritic.emplace();
		UseGuidingPolicy(config);
	}

	std::vector<GoldenCase> AllCases() {
		std::vector<GoldenCase> cases;

		cases.push_back({ "plain", [](RocketForge::LearnerConfig&) {} });
		cases.push_back({ "shared-head", [](RocketForge::LearnerConfig& config) {
			config.networks.sharedHead.layerSizes = { 16 };
			config.networks.sharedHead.addOutputLayer = false;
		} });

		GoldenCase decomposed = { "decomposed-critic", [](RocketForge::LearnerConfig& config) { config.critic.decomposed.enabled = true; } };
		decomposed.decomposedCritic = true;
		cases.push_back(decomposed);

		GoldenCase popArt = { "popart", [](RocketForge::LearnerConfig& config) {
			config.critic.decomposed.enabled = true;
			config.critic.decomposed.lossWeighting = CriticHeadLossWeighting::Contribution;
		} };
		popArt.decomposedCritic = true;
		popArt.popArt = true;
		cases.push_back(popArt);

		GoldenCase ppg = {"ppg", UseFisherPPG};
		ppg.ppg = true;
		cases.push_back(ppg);

		// The Fisher-off PPG recording predates the shared actor update, so it is kept as recorded.
		ppg.label = "ppg-fisher-off";
		ppg.archived = true;
		ppg.configure = UseGoldenPPG;
		cases.push_back(ppg);

		GoldenCase cross = {"attention-cross", [](RocketForge::LearnerConfig& config) { UseAttention(config, false); }};
		cross.attention = true;
		cases.push_back(cross);

		GoldenCase self = {"attention-self", [](RocketForge::LearnerConfig& config) { UseAttention(config, true); }};
		self.attention = true;
		cases.push_back(self);

		GoldenCase bf16 = {"bf16", [](RocketForge::LearnerConfig& config) {
							   config.compute.trainingPrecision = RocketForge::TrainingPrecision::BF16;
						   }};
		bf16.cudaOnly = true;
		bf16.lowPrecision = true;
		cases.push_back(bf16);

		// Enough warm-up updates to open both of SIL's gates (its return and scoring warm-ups).
		GoldenCase selfImitation = {"self-imitation", [](RocketForge::LearnerConfig& config) {
										config.PPO().useSelfImitation.emplace();
										config.networks.sharedHead.layerSizes = {16};
										config.networks.sharedHead.addOutputLayer = false;
									}};
		selfImitation.warmupUpdates = RocketForge::SelfImitationConfig{}.scoringWarmupUpdates + 1;
		cases.push_back(selfImitation);

		cases.push_back({ "entropy-controller", [](RocketForge::LearnerConfig& config) {
			config.policyUpdate.entropyScale = 0.018f;
			config.PPO().useEntropyController.emplace().mode = EntropyControlMode::Adaptive;
			config.PPO().useEntropyController->arenaGroups = EntropyControllerConfig::MIN_ARENA_GROUPS;
			config.PPO().useEntropyController->windowTimesteps = EntropyController::MIN_WINDOW_UPDATES * ROWS;
		} });
		cases.push_back({ "policy-objective", [](RocketForge::LearnerConfig& config) { config.policyUpdate.policyObjective.mode = PolicyObjective::CispoPositive; } });
		// A short warm-up and lag so the filter already applies to some matrices in the recorded update.
		GoldenCase wiener = { "wiener-adam", [](RocketForge::LearnerConfig& config) {
			config.training.policy.optimizer = ModelOptimType::WIENER_ADAM;
			config.training.optimizer.wiener.warmup = 2;
			config.training.optimizer.wiener.lag = 2;
		} };
		wiener.warmupUpdates = 8;
		cases.push_back(wiener);

		cases.push_back({ "critic-networks-2", [](RocketForge::LearnerConfig& config) { config.critic.networkCount = 2; } });

		// Fewer Fisher rows than an optimizer batch's 32, in two chunks, so the penalty both samples rows and chunks them.
		const auto useFisher = [](RocketForge::LearnerConfig& config, RocketForge::FisherControlMode control) {
			RocketForge::FisherPenaltyConfig& fisher = config.policyUpdate.useFisherPenalty.emplace();
			fisher.control = control;
			fisher.rowsPerBatch = 24;
			fisher.rowsPerChunk = 16;
		};
		cases.push_back({"fisher-fixed", [useFisher](RocketForge::LearnerConfig& config) {
							 useFisher(config, RocketForge::FisherControlMode::Fixed);
						 }});
		GoldenCase fisherAdaptive = {"fisher-adaptive", [useFisher](RocketForge::LearnerConfig& config) {
										 useFisher(config, RocketForge::FisherControlMode::Adaptive);
									 }};
		fisherAdaptive.warmupUpdates = 3;
		cases.push_back(fisherAdaptive);

		cases.push_back({"goal-critic", [](RocketForge::LearnerConfig& config) { config.PPO().useGoalCritic.emplace(); }});

		// The value trunk sits under both the PopArt-normalized critic and the goal head.
		GoldenCase goalPopArt = {"goal-critic-popart", [](RocketForge::LearnerConfig& config) {
									 config.PPO().useGoalCritic.emplace();
									 config.critic.decomposed.enabled = true;
									 config.critic.decomposed.lossWeighting = CriticHeadLossWeighting::Contribution;
								 }};
		goalPopArt.decomposedCritic = true;
		goalPopArt.popArt = true;
		cases.push_back(goalPopArt);

		// A non-divisible chunk size exercises padding while all three auxiliary targets train.
		cases.push_back({"swiglu-reach-histogram", [](RocketForge::LearnerConfig& config) {
							 config.PPO().useGoalCritic.emplace();
							 config.PPO().useReachability.emplace();
							 config.critic.useHlGauss.emplace();
							 config.critic.networkCount = 3;
							 config.rollout.microBatchSize = 7;
							 config.networks.policy.activationType = config.networks.critic.activationType = ModelActivationType::SWIGLU;
						 }});

		GoldenCase gatedAttention = {"swiglu-attention", [](RocketForge::LearnerConfig& config) {
										 UseAttention(config, true, ModelActivationType::SWIGLU);
									 }};
		gatedAttention.attention = true;
		cases.push_back(gatedAttention);

		GoldenCase fp16 = {"fp16", [](RocketForge::LearnerConfig& config) { config.compute.trainingPrecision = TrainingPrecision::FP16; }};
		fp16.cudaOnly = fp16.lowPrecision = true;
		cases.push_back(fp16);

		cases.push_back({"guiding-policy", UseGuidingPolicy});

		GoldenCase addOns = {"add-ons-combined", UseEveryCaptureSafeAddOn};
		addOns.warmupUpdates = RocketForge::SelfImitationConfig{}.scoringWarmupUpdates + 1;
		cases.push_back(addOns);

		return cases;
	}

	int ObsSize(const GoldenCase& goldenCase) {
		return goldenCase.attention ? RocketForge::EntityObsLayout::Width(ATTENTION_TEAM_SIZE) : DENSE_OBS_SIZE;
	}

	RocketForge::LearnerConfig CaseConfig(const GoldenCase& goldenCase) {
		RocketForge::LearnerConfig config = MakeBaseConfig();
		goldenCase.configure(config);
		return config;
	}

	/** A case's learner together with the settings it reads, which are declared first so they outlive it. */
	struct CaseLearner {
		std::unique_ptr<RocketForge::LearnerConfig> config;
		std::unique_ptr<PPOLearner> learner;

		PPOLearner* get() const { return learner.get(); }

		PPOLearner* operator->() const { return learner.get(); }

		PPOLearner& operator*() const { return *learner; }
	};

	CaseLearner MakeLearner(const GoldenCase& goldenCase, torch::Device device) {
		torch::manual_seed(CASE_SEED);
		CaseLearner result;
		result.config = std::make_unique<RocketForge::LearnerConfig>(CaseConfig(goldenCase));
		RocketForge::LearnerConfig& config = *result.config;

		if (goldenCase.ppg) {
			result.learner = std::make_unique<PPGLearner>(ObsSize(goldenCase), NUM_ACTIONS, config, device);
		} else {
			const int criticOutputs = goldenCase.decomposedCritic ? (int)HEAD_NAMES.size() : 1;
			const bool initializeModels = true;
			result.learner =
				std::make_unique<PPOLearner>(ObsSize(goldenCase), NUM_ACTIONS, config, device, initializeModels, criticOutputs);
		}

		if (goldenCase.popArt)
			result->ValueCritic().SetHeadNames(HEAD_NAMES);
		return result;
	}

	/** One rollout's worth of experience plus the inputs that PopArt and SIL read before the update. */
	struct GoldenExperience {
		ExperienceTensors data;
		torch::Tensor headTargets, presence, sampleWeights;
		torch::Tensor silValues, scaledRewards, terminals;

		/** The obs after each truncated row, which SIL's scoring head bootstraps from. */
		torch::Tensor bootstrapStates;
	};

	GoldenExperience MakeExperience(const GoldenCase& goldenCase, torch::Device device, int64_t rows = ROWS) {
		const RocketForge::LearnerConfig config = CaseConfig(goldenCase);
		const int obsSize = ObsSize(goldenCase);
		GoldenExperience experience;
		ExperienceTensors& data = experience.data;

		torch::Tensor states = torch::randn({rows, obsSize});
		if (goldenCase.attention) {
			const int carSlots = RocketForge::EntityObsLayout::CarSlots(obsSize);
			states.narrow(1, obsSize - carSlots, carSlots).fill_(1);
		}

		torch::Tensor masks = torch::rand({rows, NUM_ACTIONS}) > 0.3;
		masks.select(1, 0).fill_(true);
		torch::Tensor actions = (torch::rand({rows, NUM_ACTIONS}) * masks).argmax(1);
		torch::Tensor validCounts = masks.sum(1).to(torch::kFloat);

		data.states = states.to(device);
		data.actionMasks = masks.to(torch::kUInt8).to(device);
		data.actions = actions.to(device);
		data.logProbs = (-validCounts.log() + 0.1f * torch::randn({rows})).to(device);
		data.advantages = torch::randn({rows}).to(device);

		if (goldenCase.decomposedCritic) {
			experience.headTargets = torch::randn({rows, (int64_t)HEAD_NAMES.size()}) * 3 + 1;
			experience.presence = (torch::rand({rows, (int64_t)HEAD_NAMES.size()}) > 0.1).to(torch::kFloat);
			experience.sampleWeights = torch::rand({rows, (int64_t)HEAD_NAMES.size()}) + 0.5;
			data.targetValues = experience.headTargets.to(device);
			data.criticLossWeights = experience.presence.to(device);
		} else {
			data.targetValues = torch::randn({rows}).to(device);
		}

		const bool ppo = config.Algorithm() == RocketForge::LearnerAlgorithm::PPO;
		if (ppo && config.PPO().useSelfImitation) {
			experience.silValues = torch::randn({rows});
			experience.scaledRewards = torch::randn({rows}) * 2;

			// About 5% of rows end an episode and 5% are truncated, so SIL bootstraps some returns.
			const torch::Tensor terminalRoll = torch::rand({rows});
			experience.terminals = ((terminalRoll > 0.9).to(torch::kInt8) + (terminalRoll > 0.95).to(torch::kInt8));
			const int64_t truncations = (experience.terminals == RLGC::TerminalType::TRUNCATED).sum().item<int64_t>();
			experience.bootstrapStates = torch::randn({ truncations, obsSize });
		}

		if (ppo && config.PPO().useEntropyController.has_value())
			data.arenaIndices = torch::randint(0, 2 * config.PPO().useEntropyController->arenaGroups, {rows}, torch::kInt64).to(device);

		// A goal target is a discounted goal outcome, so its values span a loss, nothing and a goal.
		if (RocketForge::FindGoalCritic(config))
			data.goalTargets = torch::randint(-1, 2, {rows}).to(torch::kFloat).to(device);

		if (config.UsesReachability()) {
			data.reachGoals = torch::randn({rows, 2, 6}).to(device);
			data.reachBallMoved = (torch::rand({rows}) > 0.2f).to(device);
			data.reachValid = (torch::arange(rows) % 9 != 0).to(device);
		}

		return experience;
	}

	/** Runs what a training iteration runs between building the experience and the end of Learn(). */
	void RunUpdate(PPOLearner& learner, GoldenExperience& experience, int bufferSeed, Report& report) {
		const torch::Device device = learner.device;

		if (auto* stats = learner.ValueCritic().HeadStats()) {
			const CriticHeadLossWeighting weighting = learner.Config().critic.decomposed.lossWeighting;
			const torch::Tensor normalizedTargets =
				ApplyPopArtUpdate(*stats, learner.Networks().Critics(), experience.headTargets, experience.presence);
			experience.data.targetValues = normalizedTargets.to(device);
			experience.data.criticLossWeights =
				ComputeCriticLossWeights(experience.presence, experience.sampleWeights, stats->GetSigmas(), weighting).to(device);
		}

		if (learner.Config().Algorithm() == RocketForge::LearnerAlgorithm::PPO && learner.Config().PPO().useSelfImitation) {
			torch::manual_seed(SELF_IMITATION_SEED);
			const torch::Tensor bootstrapStates = experience.bootstrapStates.defined() ? experience.bootstrapStates.to(device) : torch::Tensor();
			learner.PrepareSelfImitation(experience.data, experience.data.targetValues.cpu(), experience.silValues, experience.scaledRewards,
				experience.terminals, bootstrapStates, report);
		}

		ExperienceBuffer buffer(bufferSeed, device);
		buffer.data = experience.data;
		const bool isFirstIteration = false;
		learner.Learn(buffer, report, isFirstIteration);
	}

	/**************** Saving and loading a recording ****************/

	struct NamedTensor {
		const char* name;
		torch::Tensor* tensor;
	};

	std::vector<NamedTensor> ExperienceFields(GoldenExperience& experience) {
		ExperienceTensors& data = experience.data;
		return {
			{"states", &data.states},
			{"actions", &data.actions},
			{"log_probs", &data.logProbs},
			{"action_masks", &data.actionMasks},
			{"advantages", &data.advantages},
			{"target_values", &data.targetValues},

			{"critic_loss_weights", &data.criticLossWeights},
			{"arena_indices", &data.arenaIndices},
			{"goal_targets", &data.goalTargets},
			{"reach_goals", &data.reachGoals},
			{"reach_ball_moved", &data.reachBallMoved},
			{"reach_valid", &data.reachValid},

			{"head_targets", &experience.headTargets},
			{"presence", &experience.presence},
			{"sample_weights", &experience.sampleWeights},
			{"sil_values", &experience.silValues},
			{"scaled_rewards", &experience.scaledRewards},
			{"terminals", &experience.terminals},
			{"bootstrap_states", &experience.bootstrapStates},
		};
	}

	void SaveExperience(GoldenExperience experience, const fs::path& path) {
		torch::serialize::OutputArchive archive;
		for (const NamedTensor& field : ExperienceFields(experience)) {
			if (field.tensor->defined())
				archive.write(field.name, field.tensor->cpu());
		}
		archive.save_to(path.string());
	}

	GoldenExperience LoadExperience(const fs::path& path, torch::Device device) {
		torch::serialize::InputArchive archive;
		archive.load_from(path.string());

		GoldenExperience experience;
		for (const NamedTensor& field : ExperienceFields(experience))
			archive.try_read(field.name, *field.tensor);

		ExperienceTensors& data = experience.data;
		for (torch::Tensor* onDevice :
			 {&data.states,
			  &data.actions,
			  &data.logProbs,
			  &data.actionMasks,
			  &data.advantages,
			  &data.targetValues,
			  &data.criticLossWeights,
			  &data.arenaIndices,
			  &data.goalTargets,
			  &data.reachGoals,
			  &data.reachBallMoved,
			  &data.reachValid}) {
			if (onDevice->defined())
				*onDevice = onDevice->to(device);
		}
		return experience;
	}

	void WriteJson(const nlohmann::json& json, const fs::path& path) {
		std::ofstream out(path);
		out << json.dump(1);
	}

	nlohmann::json ReadJson(const fs::path& path) {
		std::ifstream in(path);
		return nlohmann::json::parse(in);
	}

	/** Saves the learner state that a checkpoint carries: networks, optimizers, SIL, PopArt stats and the entropy and Fisher controllers. */
	void SaveLearnerState(PPOLearner& learner, const fs::path& folder) {
		fs::create_directories(folder);
		learner.SaveTo(folder);

		nlohmann::json runningStats = nlohmann::json::object();
		learner.ValueCritic().SaveStats(runningStats);

		if (learner.entropyController) {
			nlohmann::json entropy;
			JsonArchive saver = JsonArchive::MakeSaver(entropy);
			learner.entropyController->SerializeCheckpoint(saver, ENTROPY_IDENTITY);
			runningStats["entropy_controller"] = entropy;
		}

		if (learner.fisherController) {
			nlohmann::json fisher;
			JsonArchive saver = JsonArchive::MakeSaver(fisher);
			learner.fisherController->SerializeCheckpoint(saver, FISHER_IDENTITY);
			runningStats["fisher_controller"] = fisher;
		}
		WriteJson(runningStats, folder / "learner_state.json");
	}

	void LoadLearnerState(PPOLearner& learner, const fs::path& folder) {
		learner.LoadFrom(folder);

		const nlohmann::json runningStats = ReadJson(folder / "learner_state.json");
		learner.ValueCritic().LoadStats(runningStats);

		if (learner.entropyController) {
			JsonArchive loader = JsonArchive::MakeLoader(runningStats.at("entropy_controller"));
			learner.entropyController->SerializeCheckpoint(loader, ENTROPY_IDENTITY);
		}

		if (learner.fisherController) {
			JsonArchive loader = JsonArchive::MakeLoader(runningStats.at("fisher_controller"));
			learner.fisherController->SerializeCheckpoint(loader, FISHER_IDENTITY);
		}
	}

	/** The minibatch order ExperienceBuffer draws for each epoch, so a learner without that engine can reproduce it. */
	torch::Tensor ShuffleOrder(int bufferSeed, int epochs) {
		std::default_random_engine engine(bufferSeed);
		torch::Tensor orders = torch::empty({ epochs, ROWS }, torch::kInt64);
		for (int epoch = 0; epoch < epochs; epoch++) {
			std::vector<int64_t> indices(ROWS);
			std::iota(indices.begin(), indices.end(), int64_t{ 0 });
			std::shuffle(indices.begin(), indices.end(), engine);
			orders[epoch].copy_(torch::tensor(indices, torch::kInt64));
		}
		return orders;
	}

	nlohmann::json ReportJson(const Report& report) {
		nlohmann::json json = nlohmann::json::object();
		for (const auto& [key, value] : report.data)
			json[key] = value;
		return json;
	}

	/**
	 * Loads before/, runs the measured update, and saves the result to outFolder in the same layout as after/.
	 * With trainingGraphs, it also checks that every case the captured update supports replays a graph.
	 */
	void ReplayInto(
		const GoldenCase& goldenCase,
		const fs::path& caseFolder,
		torch::Device device,
		const fs::path& outFolder,
		bool trainingGraphs = false
	) {
		auto learner = MakeLearner(goldenCase, device);
		learner->Config().compute.useTrainingGraphs = trainingGraphs;
		LoadLearnerState(*learner, caseFolder / "before");
		GoldenExperience experience = LoadExperience(caseFolder / "before" / "experience.pt", device);

		Report report;
		RunUpdate(*learner, experience, BUFFER_SEED, report);

		if (trainingGraphs)
			EXPECT_GT(report["Debug/Training Graph Replays"], 0);

		SaveLearnerState(*learner, outFolder);
		WriteJson(ReportJson(report), outFolder / "report.json");

		const int epochs = goldenCase.ppg ? learner->Config().PPG().policyEpochs : learner->Config().PPO().epochs;
		torch::serialize::OutputArchive shuffle;
		shuffle.write("orders", ShuffleOrder(BUFFER_SEED, epochs));
		shuffle.save_to((outFolder / "shuffle.pt").string());
	}

	void Record(const GoldenCase& goldenCase, const fs::path& caseFolder, torch::Device device) {
		fs::remove_all(caseFolder);

		auto learner = MakeLearner(goldenCase, device);
		for (int update = 0; update < goldenCase.warmupUpdates; update++) {
			GoldenExperience warmup = MakeExperience(goldenCase, device);
			Report report;
			RunUpdate(*learner, warmup, BUFFER_SEED + update + 1, report);
		}

		SaveLearnerState(*learner, caseFolder / "before");

		torch::manual_seed(CASE_SEED + 1);
		SaveExperience(MakeExperience(goldenCase, device), caseFolder / "before" / "experience.pt");

		nlohmann::json meta;
		meta["case"] = goldenCase.label;
		meta["libtorch_version"] = TORCH_VERSION;
		meta["device"] = device.str();
		meta["torch_threads"] = torch::get_num_threads();
		meta["warmup_updates"] = goldenCase.warmupUpdates;
		WriteJson(meta, caseFolder / "meta.json");

		ReplayInto(goldenCase, caseFolder, device, caseFolder / "after");
	}

	/**************** Comparing ****************/

	struct Tolerance {
		double relative = 0;
		double absolute = 0;
	};

	// The archived report predates the split into Policy, Critic and Debug.
	// Translate only expected report keys so their original values still have to match.
	const std::string& CurrentMetric(const std::string& key) {
		static const std::map<std::string, std::string> RENAMED = {
			{"LossAndEntropy/Critic Loss", "Critic/Loss"},
			{"LossAndEntropy/Critic Update Magnitude", "Critic/Update Magnitude"},
			{"LossAndEntropy/Entropy Bonus", "Debug/Policy Entropy Bonus"},
			{"LossAndEntropy/Entropy Bonus to Policy Loss Ratio", "Policy/Entropy Bonus Ratio"},
			{"LossAndEntropy/Mean KL Divergence", "Policy/KL Divergence"},
			{"LossAndEntropy/Policy Entropy", "Policy/Entropy"},
			{"LossAndEntropy/Policy Loss", "Policy/Loss"},
			{"LossAndEntropy/Policy Loss Abs", "Debug/Policy Loss Abs"},
			{"LossAndEntropy/Policy Relative Entropy Loss", "Debug/Policy Relative Entropy Loss"},
			{"LossAndEntropy/Policy Update Magnitude", "Policy/Update Magnitude"},
			{"LossAndEntropy/SB3 Clip Fraction", "Policy/Clip Fraction"}
		};
		const auto found = RENAMED.find(key);

		return found == RENAMED.end() ? key : found->second;
	}

	// The Fisher-off CPU replay moved weights and four metrics by less than 1.5e-8 and Adam moments by less than 7.46e-9.
	// Keep the shuffle, optimizer settings, counters and all other fields exact.
	double ArchivedUpdateRounding(std::string_view path) {
		if ((path.starts_with("POLICY.lt/") || path.starts_with("CRITIC.lt/")) && (path.ends_with("/weight") || path.ends_with("/bias")))
			return 2e-8;

		if (path.find("_OPTIM.lt/state/") != std::string_view::npos && (path.ends_with("/exp_avg") || path.ends_with("/exp_avg_sq")))
			return 1e-8;

		if (path == "report.json/Critic/Update Magnitude" || path == "report.json/Policy/Update Magnitude" ||
			path == "report.json/Debug/Policy Relative Entropy Loss" || path == "report.json/PPG/Aux Policy Clone KL")
			return 2e-8;

		return 0;
	}

	class Comparison {
	public:
		explicit Comparison(Tolerance tolerance, CpuRounding rounding = CpuRounding::Exact) : _tolerance(tolerance), _rounding(rounding) {}

		std::vector<std::string> mismatches;

		void Folders(const fs::path& expected, const fs::path& actual) {
			for (const fs::directory_entry& entry : fs::directory_iterator(expected)) {
				const fs::path name = entry.path().filename();
				const fs::path actualPath = actual / name;
				if (!fs::exists(actualPath)) {
					mismatches.push_back("missing file " + name.string());
					continue;
				}

				if (entry.is_directory())
					Folders(entry.path(), actualPath);
				else if (name.extension() == ".json")
					CompareJson(ReadJson(entry.path()), ReadJson(actualPath), name.string());
				else
					CompareArchiveFiles(entry.path(), actualPath, name.string());
			}
		}

	private:
		Tolerance _tolerance;
		CpuRounding _rounding;
		bool _insideOptimizerGroups = false;

		double AbsoluteTolerance(const std::string& path) const {
			return _rounding == CpuRounding::Archived ? ArchivedUpdateRounding(path) : _tolerance.absolute;
		}

		void CompareArchiveFiles(const fs::path& expectedPath, const fs::path& actualPath, const std::string& label) {
			torch::serialize::InputArchive expected, actual;
			expected.load_from(expectedPath.string(), torch::kCPU);
			actual.load_from(actualPath.string(), torch::kCPU);
			CompareArchive(expected, actual, label);
		}

		static std::string IValueText(const c10::IValue& value) {
			std::ostringstream text;
			text << value;
			return text.str();
		}

		/**
		 * A torch optimizer archive's state keys, in parameter order.
		 * libtorch names each parameter's state by its address, which differs on every run,
		 * so optimizer state is matched by position instead.
		 */
		static std::vector<std::string> OptimizerParamKeys(torch::serialize::InputArchive& optimizer) {
			std::vector<std::string> keys;
			torch::serialize::InputArchive groups;
			if (!optimizer.try_read("param_groups", groups))
				return keys;

			// libtorch writes these archive keys with slashes in them ("param_groups/0", "params/3").
			for (int group = 0;; group++) {
				torch::serialize::InputArchive groupArchive;
				if (!groups.try_read("param_groups/" + std::to_string(group), groupArchive))
					break;

				for (int index = 0;; index++) {
					c10::IValue key;
					if (!groupArchive.try_read("params/" + std::to_string(index), key))
						break;
					keys.push_back(IValueText(key));
				}
			}
			return keys;
		}

		void CompareOptimizerState(torch::serialize::InputArchive& expected, torch::serialize::InputArchive& actual, const std::string& path) {
			const std::vector<std::string> expectedKeys = OptimizerParamKeys(expected);
			const std::vector<std::string> actualKeys = OptimizerParamKeys(actual);
			if (expectedKeys.size() != actualKeys.size()) {
				mismatches.push_back(path + ": parameter count differs");
				return;
			}

			torch::serialize::InputArchive expectedState, actualState;
			const bool expectedHasState = expected.try_read("state", expectedState);
			if (expectedHasState != actual.try_read("state", actualState)) {
				mismatches.push_back(path + "/state: present in only one archive");
				return;
			}
			if (!expectedHasState)
				return;

			for (size_t i = 0; i < expectedKeys.size(); i++) {
				const std::string paramPath = path + "/state/param" + std::to_string(i);
				torch::serialize::InputArchive expectedParam, actualParam;
				const bool expectedHasParam = expectedState.try_read(expectedKeys[i], expectedParam);
				if (expectedHasParam != actualState.try_read(actualKeys[i], actualParam))
					mismatches.push_back(paramPath + ": state present in only one archive");
				else if (expectedHasParam)
					CompareArchive(expectedParam, actualParam, paramPath);
			}
		}

		void CompareArchive(torch::serialize::InputArchive& expected, torch::serialize::InputArchive& actual, const std::string& path) {
			const bool isOptimizer = !OptimizerParamKeys(expected).empty();
			if (isOptimizer)
				CompareOptimizerState(expected, actual, path);

			for (const std::string& key : expected.keys()) {
				const std::string keyPath = path + "/" + key;

				// The state is matched by position above, and "params/<i>" holds only the addresses that name it.
				if (isOptimizer && key == "state")
					continue;
				if (_insideOptimizerGroups && key.starts_with("params/"))
					continue;

				torch::serialize::InputArchive expectedChild, actualChild;
				if (expected.try_read(key, expectedChild)) {
					const bool enteringGroups = isOptimizer && key == "param_groups";
					if (enteringGroups)
						_insideOptimizerGroups = true;

					if (actual.try_read(key, actualChild))
						CompareArchive(expectedChild, actualChild, keyPath);
					else
						mismatches.push_back("missing archive " + keyPath);

					if (enteringGroups)
						_insideOptimizerGroups = false;
					continue;
				}

				c10::IValue expectedValue, actualValue;
				expected.try_read(key, expectedValue);
				if (!actual.try_read(key, actualValue)) {
					mismatches.push_back("missing value " + keyPath);
					continue;
				}
				CompareValue(expectedValue, actualValue, keyPath);
			}
		}

		void CompareValue(const c10::IValue& expected, const c10::IValue& actual, const std::string& path) {
			if (expected.isTensor()) {
				if (!actual.isTensor())
					mismatches.push_back(path + ": expected a tensor");
				else
					CompareTensor(expected.toTensor(), actual.toTensor(), path);
				return;
			}

			if (expected.isTensorList()) {
				const std::vector<torch::Tensor> expectedTensors = expected.toTensorVector();
				const std::vector<torch::Tensor> actualTensors = actual.isTensorList() ? actual.toTensorVector() : std::vector<torch::Tensor>();
				if (expectedTensors.size() != actualTensors.size()) {
					mismatches.push_back(path + ": tensor list length differs");
					return;
				}
				for (size_t i = 0; i < expectedTensors.size(); i++)
					CompareTensor(expectedTensors[i], actualTensors[i], path + "[" + std::to_string(i) + "]");
				return;
			}

			if (expected.isList()) {
				if (!actual.isList()) {
					mismatches.push_back(path + ": expected a list");
					return;
				}

				const c10::List<c10::IValue> expectedList = expected.toList();
				const c10::List<c10::IValue> actualList = actual.toList();
				if (expectedList.size() != actualList.size()) {
					mismatches.push_back(path + ": list length differs");
					return;
				}
				for (size_t i = 0; i < expectedList.size(); i++)
					CompareValue(expectedList.get(i), actualList.get(i), path + "[" + std::to_string(i) + "]");
				return;
			}

			if (IValueText(expected) != IValueText(actual))
				mismatches.push_back(path + ": " + IValueText(expected) + " != " + IValueText(actual));
		}

		void CompareTensor(torch::Tensor expected, torch::Tensor actual, const std::string& path) {
			expected = expected.cpu();
			actual = actual.cpu();
			if (expected.sizes() != actual.sizes() || expected.scalar_type() != actual.scalar_type()) {
				mismatches.push_back(path + ": shape or dtype differs");
				return;
			}

			const bool equalNan = true;
			const double absolute = AbsoluteTolerance(path);
			const bool matches = expected.is_floating_point()
				? torch::allclose(actual.to(torch::kDouble), expected.to(torch::kDouble), _tolerance.relative, absolute, equalNan)
				: torch::equal(actual, expected);

			if (!matches) {
				const double worst = (actual.to(torch::kDouble) - expected.to(torch::kDouble)).abs().max().item<double>();
				mismatches.push_back(RocketForgeTests::Golden::TensorMismatch(path, worst));
			}
		}

		void CompareJson(const nlohmann::json& expected, const nlohmann::json& actual, const std::string& path) {
			if (expected.is_number() && actual.is_number()) {
				const double expectedNumber = expected.get<double>();
				const double actualNumber = actual.get<double>();
				const bool bothNan = std::isnan(expectedNumber) && std::isnan(actualNumber);
				const double allowed = AbsoluteTolerance(path) + _tolerance.relative * std::abs(expectedNumber);
				if (!bothNan && !(std::abs(actualNumber - expectedNumber) <= allowed))
					mismatches.push_back(path + ": " + expected.dump() + " != " + actual.dump());
				return;
			}

			if (expected.is_object() && actual.is_object()) {
				for (const auto& [key, value] : expected.items()) {
					// Timings, device memory and the step's wall-clock share are not part of the update's result.
					if (key.starts_with("Timing/") || key.find("Time") != std::string::npos)
						continue;

					const std::string& current = path == "report.json" ? CurrentMetric(key) : key;

					if (!actual.contains(current))
						mismatches.push_back(path + "/" + current + ": missing");
					else
						CompareJson(value, actual.at(current), path + "/" + current);
				}
				return;
			}

			if (expected != actual)
				mismatches.push_back(path + ": " + expected.dump() + " != " + actual.dump());
		}
	};

	std::string JoinMismatches(const std::vector<std::string>& mismatches) {
		constexpr size_t MAX_SHOWN = 20;
		std::string text;
		for (size_t i = 0; i < std::min(mismatches.size(), MAX_SHOWN); i++)
			text += "\n  " + mismatches[i];
		if (mismatches.size() > MAX_SHOWN)
			text += "\n  ... and " + std::to_string(mismatches.size() - MAX_SHOWN) + " more";
		return text;
	}

	/** Replays a recorded case and returns the differences from its after/ folder; empty when it matches. */
	std::vector<std::string> CheckCase(
		const GoldenCase& goldenCase,
		const fs::path& caseFolder,
		torch::Device device,
		Tolerance tolerance,
		bool trainingGraphs = false
	) {
		const fs::path actual = RocketForgeTests::TestTempDir(goldenCase.label);
		ReplayInto(goldenCase, caseFolder, device, actual, trainingGraphs);

		const auto rounding =
			device.is_cpu() && goldenCase.archived ? RoundingFor(goldenCase.label, ReadJson(caseFolder / "meta.json")) : CpuRounding::Exact;
		Comparison comparison(tolerance, rounding);
		comparison.Folders(caseFolder / "after", actual);
		return comparison.mismatches;
	}

	const char* GoldenRoot() {
		return std::getenv("FORGE_GOLDEN_UPDATE_DIR");
	}

	bool Recording() {
		const char* record = std::getenv("FORGE_GOLDEN_RECORD");
		return record && std::string(record) == "1";
	}

	bool RecordsCase(const std::string& label) {
		if (!Recording())
			return false;

		const char* cases = std::getenv("FORGE_GOLDEN_CASES");
		if (!cases || !*cases)
			return true;

		std::stringstream list(cases);
		std::string listed;
		while (std::getline(list, listed, ',')) {
			if (listed == label)
				return true;
		}
		return false;
	}

	void RecordOrCheckEveryCase(torch::Device device, const std::string& deviceFolder, Tolerance tolerance, Tolerance lowPrecisionTolerance) {
		const fs::path root = fs::path(GoldenRoot()) / deviceFolder;

		// CPU reductions split across threads round differently, and a Learner elsewhere in the process sets the thread count,
		// so one thread keeps CPU results exact whatever ran before and on any machine.
		struct ThreadCountRestorer {
			int threads = at::get_num_threads();
			~ThreadCountRestorer() { at::set_num_threads(threads); }
		} restorer;
		at::set_num_threads(1);

		std::vector<std::string> missing;
		for (const GoldenCase& goldenCase : AllCases()) {
			if (goldenCase.cudaOnly && !device.is_cuda())
				continue;

			SCOPED_TRACE(goldenCase.label);
			const fs::path caseFolder = root / goldenCase.label;
			const Tolerance caseTolerance = goldenCase.lowPrecision ? lowPrecisionTolerance : tolerance;

			if (!goldenCase.archived && RecordsCase(goldenCase.label)) {
				Record(goldenCase, caseFolder, device);
				const std::vector<std::string> rerun = CheckCase(goldenCase, caseFolder, device, caseTolerance);
				EXPECT_TRUE(rerun.empty()) << "a second replay of the fresh recording differs:" << JoinMismatches(rerun);
				continue;
			}

			if (!fs::exists(caseFolder / "after")) {
				missing.push_back(goldenCase.label);
				continue;
			}

			const std::vector<std::string> mismatches = CheckCase(goldenCase, caseFolder, device, caseTolerance);
			EXPECT_TRUE(mismatches.empty()) << mismatches.size() << " difference(s) from the recording:" << JoinMismatches(mismatches);
		}

		EXPECT_TRUE(missing.empty()) << "no recording under " << root << " for:" << JoinMismatches(missing);
	}
}

TEST(GoldenRecording, OnlyVerifiedArchivesUseCrossVersionRounding) {
	const auto unstamped = nlohmann::json::object();
	const nlohmann::json original = {{"libtorch_version", "2.9.1"}};
	const nlohmann::json current = {{"libtorch_version", "2.13.0"}};

	for (const char* label : {"ppg-fisher-off", "dense", "decomposed-popart"}) {
		SCOPED_TRACE(label);
		EXPECT_EQ(RoundingFor(label, unstamped, "2.13.0"), CpuRounding::Archived);
		EXPECT_EQ(RoundingFor(label, original, "2.13.0"), CpuRounding::Archived);
		EXPECT_EQ(RoundingFor(label, unstamped, "2.9.1"), CpuRounding::Exact);
		EXPECT_EQ(RoundingFor(label, current, "2.13.0"), CpuRounding::Exact);
		EXPECT_EQ(RoundingFor(label, original, "2.14.0"), CpuRounding::Exact);
	}

	for (const char* label : {"ppg", "fixed-t/dense", "plain"})
		EXPECT_EQ(RoundingFor(label, unstamped, "2.13.0"), CpuRounding::Exact);
}

TEST(GoldenRecording, RenamedMetricsStillRequireTheirValuesAndOnlyReportsUseAliases) {
	const auto expected = RocketForgeTests::TestTempDir("expected");
	const auto actual = RocketForgeTests::TestTempDir("actual");
	const nlohmann::json oldReport = {{"LossAndEntropy/Critic Loss", 1.0}, {"LossAndEntropy/SB3 Clip Fraction", 0.5}};
	const nlohmann::json newReport = {{"Critic/Loss", 1.0}, {"Policy/Clip Fraction", 0.5}};
	WriteJson(oldReport, expected / "report.json");
	WriteJson(newReport, actual / "report.json");
	const auto differences = [&] {
		Comparison comparison({}, CpuRounding::Archived);
		comparison.Folders(expected, actual);

		return comparison.mismatches;
	};

	EXPECT_TRUE(differences().empty());
	WriteJson({{"Critic/Loss", 1.000000001}}, actual / "report.json");
	EXPECT_EQ(differences().size(), 2u);

	WriteJson(newReport, actual / "report.json");
	WriteJson(oldReport, expected / "learner_state.json");
	WriteJson(newReport, actual / "learner_state.json");
	EXPECT_EQ(differences().size(), 2u);
	EXPECT_EQ(ReadJson(expected / "report.json"), oldReport);
}

TEST(GoldenRecording, ArchivedUpdatesBoundWeightAndMetricDrift) {
	const auto expected = RocketForgeTests::TestTempDir("expected");
	const auto actual = RocketForgeTests::TestTempDir("actual");
	const auto write = [](const fs::path& folder, float delta) {
		torch::serialize::OutputArchive model, layer;
		layer.write("weight", torch::tensor({delta}));
		model.write("0", layer);
		model.save_to((folder / "POLICY.lt").string());
		WriteJson({{"Policy/Update Magnitude", delta}}, folder / "report.json");
	};
	const auto differences = [&](CpuRounding rounding) {
		Comparison comparison({}, rounding);
		comparison.Folders(expected, actual);

		return comparison.mismatches;
	};

	constexpr float REFERENCE = 0, ROUNDING = 1e-8f, REGRESSION = 3e-8f;
	write(expected, REFERENCE);
	write(actual, ROUNDING);
	EXPECT_TRUE(differences(CpuRounding::Archived).empty());
	EXPECT_EQ(differences(CpuRounding::Exact).size(), 2u);

	write(actual, REGRESSION);
	EXPECT_EQ(differences(CpuRounding::Archived).size(), 2u);
}

// Runs without recordings: records a few cases into a temp folder and replays them,
// so the harness itself can't rot while the recordings sit unused.
TEST(GoldenUpdate, FreshRecordingReplaysExactlyOnCpu) {
	const Tolerance exact = {};
	const std::vector<std::string> selfChecked =
		{"plain", "popart", "ppg", "attention-self", "swiglu-reach-histogram", "guiding-policy", "add-ons-combined"};
	for (const GoldenCase& goldenCase : AllCases()) {
		if (std::find(selfChecked.begin(), selfChecked.end(), goldenCase.label) == selfChecked.end())
			continue;

		SCOPED_TRACE(goldenCase.label);
		const fs::path caseFolder = RocketForgeTests::TestTempDir("record-" + goldenCase.label);
		Record(goldenCase, caseFolder, torch::kCPU);
		EXPECT_EQ(ReadJson(caseFolder / "meta.json").at("libtorch_version"), TORCH_VERSION);

		const std::vector<std::string> mismatches = CheckCase(goldenCase, caseFolder, torch::kCPU, exact);
		EXPECT_TRUE(mismatches.empty()) << JoinMismatches(mismatches);
	}
}

TEST(GoldenUpdate, WarmScalarAndPopArtCheckpointsProduceTheSameNextUpdate) {
	for (const auto& goldenCase : AllCases()) {
		if (goldenCase.label != "plain" && goldenCase.label != "popart")
			continue;

		SCOPED_TRACE(goldenCase.label);
		const auto folder = RocketForgeTests::TestTempDir(goldenCase.label);
		auto original = MakeLearner(goldenCase, torch::kCPU);
		auto warmup = MakeExperience(goldenCase, torch::kCPU);
		Report warmReport;
		RunUpdate(*original, warmup, BUFFER_SEED, warmReport);
		SaveLearnerState(*original, folder / "saved");

		auto resumed = MakeLearner(goldenCase, torch::kCPU);
		LoadLearnerState(*resumed, folder / "saved");
		auto next = MakeExperience(goldenCase, torch::kCPU);
		auto run = [&](PPOLearner& learner, const fs::path& output) {
			auto experience = next;
			Report report;
			RunUpdate(learner, experience, BUFFER_SEED + 1, report);
			SaveLearnerState(learner, output);
			WriteJson(ReportJson(report), output / "report.json");
		};
		run(*original, folder / "uninterrupted");
		run(*resumed, folder / "resumed");
		Comparison exact(Tolerance{});
		exact.Folders(folder / "uninterrupted", folder / "resumed");
		EXPECT_TRUE(exact.mismatches.empty()) << JoinMismatches(exact.mismatches);
	}
}

TEST(GoldenUpdate, CpuMatchesRecordingExactly) {
	if (!GoldenRoot())
		GTEST_SKIP() << "FORGE_GOLDEN_UPDATE_DIR is not set";

	const Tolerance exact = {};
	RecordOrCheckEveryCase(torch::kCPU, "cpu", exact, exact);
}

TEST(GoldenUpdate, CapturedGpuUpdateMatchesRecordedWeightsOptimizersAndMetrics) {
	ROCKETFORGE_REQUIRE_CUDA();
	if (Recording())
		GTEST_SKIP() << "Replay the completed CUDA recordings with FORGE_GOLDEN_RECORD disabled";
	if (!GoldenRoot())
		GTEST_SKIP() << "FORGE_GOLDEN_UPDATE_DIR is not set";

	std::vector<std::string> missing;

	for (const GoldenCase& testCase : AllCases()) {
		SCOPED_TRACE(testCase.label);
		const auto folder = fs::path(GoldenRoot()) / "cuda" / testCase.label;

		if (!fs::is_directory(folder / "after")) {
			missing.push_back(testCase.label);
			continue;
		}

		const Tolerance tolerance = testCase.lowPrecision ? Tolerance{2e-2, 1e-3} : Tolerance{1e-4, 1e-6};
		const bool trainingGraphs = true;
		const auto differences = CheckCase(testCase, folder, torch::Device(torch::kCUDA), tolerance, trainingGraphs);
		EXPECT_TRUE(differences.empty()) << JoinMismatches(differences);
	}

	EXPECT_TRUE(missing.empty()) << "no CUDA recording for:" << JoinMismatches(missing);
}

// Each optimizer type and loss without its own captured golden: an eager recording made here, replayed with training graphs.
TEST(GoldenUpdate, CapturedUpdatesMatchEagerForEachOptimizerAndTheGuidingLoss) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);
	const auto useOptimizer = [](ModelOptimType type) {
		return [type](RocketForge::LearnerConfig& config) { config.training.policy.optimizer = config.training.critic.optimizer = type; };
	};

	const GoldenCase cases[] = {
		{"muon-policy", [](RocketForge::LearnerConfig& config) { config.training.policy.optimizer = ModelOptimType::MUON; }},
		{"adamw", useOptimizer(ModelOptimType::ADAMW)},
		{"magsgd", useOptimizer(ModelOptimType::MAGSGD)},
		{"guiding-policy-captured", UseGuidingPolicy},
	};

	for (const GoldenCase& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		const auto reference = RocketForgeTests::TestTempDir("eager-" + testCase.label);
		Record(testCase, reference, device);

		const bool trainingGraphs = true;
		const auto differences = CheckCase(testCase, reference, device, Tolerance{1e-4, 1e-6}, trainingGraphs);
		EXPECT_TRUE(differences.empty()) << JoinMismatches(differences);
	}
}

TEST(GoldenUpdate, CapturedBFloat16PPGMatchesEagerIncludingTheAuxiliaryPhase) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);
	GoldenCase testCase{"bf16-ppg", [](RocketForge::LearnerConfig& config) {
							UseFisherPPG(config);
							config.compute.trainingPrecision = TrainingPrecision::BF16;
						}};
	testCase.ppg = true;
	const auto reference = RocketForgeTests::TestTempDir("eager-bf16-ppg");
	Record(testCase, reference, device);

	// BF16 uses the same tolerance as the recorded BF16 PPO update.
	constexpr Tolerance tolerance{2e-2, 1e-3};
	const bool trainingGraphs = true;
	const auto differences = CheckCase(testCase, reference, device, tolerance, trainingGraphs);
	EXPECT_TRUE(differences.empty()) << JoinMismatches(differences);
}

TEST(GoldenUpdate, CapturedUpdatesReusePaddedBatchesAndFollowScheduledRates) {
	ROCKETFORGE_REQUIRE_CUDA();
	GoldenCase testCase{"ensemble", [](RocketForge::LearnerConfig& config) {
							config.critic.networkCount = 2;
							config.rollout.microBatchSize = 7;
						}};
	const torch::Device device(torch::kCUDA);
	auto eager = MakeLearner(testCase, device);
	auto captured = MakeLearner(testCase, device);
	captured->Config().compute.useTrainingGraphs = true;
	const auto folder = RocketForgeTests::TestTempDir("captured-ensemble");

	for (int update = 0; update < 4; ++update) {
		SCOPED_TRACE(update);
		auto experience = MakeExperience(testCase, device);
		experience.data.valid = (torch::arange(ROWS, device) >= (update == 2 ? 8 : 1)).to(torch::kFloat);

		for (auto* learner : {eager.get(), captured.get()}) {
			learner->Config().policyUpdate.entropyScale = 0.01f * (update + 1);
			learner->SetLearningRates(update == 2 ? 0.f : 0.0007f, 0.001f);

			Report report;
			RunUpdate(*learner, experience, BUFFER_SEED + update, report);
			if (learner == captured.get())
				EXPECT_GT(report["Debug/Training Graph Replays"], 0);

			const auto output = folder / (learner == eager.get() ? "eager" : "replay");
			SaveLearnerState(*learner, output);
			WriteJson(ReportJson(report), output / "report.json");
		}

		Comparison comparison({1e-4, 1e-6});
		comparison.Folders(folder / "eager", folder / "replay");
		ASSERT_TRUE(comparison.mismatches.empty()) << JoinMismatches(comparison.mismatches);
		if (update == 2)
			LoadLearnerState(*captured, folder / "eager");
	}
}

TEST(GoldenUpdate, CapturedEnsembleMatchesEagerWhetherItSplitsThePaddedOrTheValidRows) {
	ROCKETFORGE_REQUIRE_CUDA();
	GoldenCase testCase{"ensemble-split", [](RocketForge::LearnerConfig& config) {
							config.critic.networkCount = 2;
							config.critic.useHlGauss.emplace();
							config.rollout.microBatchSize = ROWS / 4;
						}};
	const torch::Device device(torch::kCUDA);
	auto eager = MakeLearner(testCase, device);
	auto captured = MakeLearner(testCase, device);
	captured->Config().compute.useTrainingGraphs = true;
	const auto folder = RocketForgeTests::TestTempDir("captured-ensemble-split");

	// Batches of 31 valid rows in two chunks of 16 split the padded rows.
	// Batches of 30 would leave the second critic 14 rows of an even 15, under 95%, so they split the valid rows.
	const int64_t validRowCounts[] = {63, 61, 62, 63};

	for (size_t update = 0; update < std::size(validRowCounts); ++update) {
		SCOPED_TRACE(update);
		auto experience = MakeExperience(testCase, device);
		experience.data.valid = (torch::arange(ROWS, device) < validRowCounts[update]).to(torch::kFloat);

		for (auto* learner : {eager.get(), captured.get()}) {
			Report report;
			RunUpdate(*learner, experience, BUFFER_SEED + update, report);
			if (learner == captured.get())
				EXPECT_GT(report["Debug/Training Graph Replays"], 0);

			const auto output = folder / (learner == eager.get() ? "eager" : "replay");
			SaveLearnerState(*learner, output);
			WriteJson(ReportJson(report), output / "report.json");
		}

		Comparison comparison({1e-4, 1e-6});
		comparison.Folders(folder / "eager", folder / "replay");
		ASSERT_TRUE(comparison.mismatches.empty()) << JoinMismatches(comparison.mismatches);
	}
}

TEST(GoldenUpdate, CapturedFP16UpdatesSkipOverflowAndFollowTheLossScale) {
	ROCKETFORGE_REQUIRE_CUDA();
	const GoldenCase testCase{"captured-fp16", [](RocketForge::LearnerConfig& config) {
								  config.compute.trainingPrecision = TrainingPrecision::FP16;
							  }};
	const torch::Device device(torch::kCUDA);
	auto eager = MakeLearner(testCase, device);
	auto captured = MakeLearner(testCase, device);
	captured->Config().compute.useTrainingGraphs = true;
	const auto folder = RocketForgeTests::TestTempDir("captured-fp16");

	for (int update = 0; update < 4; ++update) {
		SCOPED_TRACE(update);
		auto experience = MakeExperience(testCase, device);

		// A nonfinite advantage overflows every gradient, which skips the steps and halves the scale for the next update.
		const bool overflow = update == 1;
		if (overflow)
			experience.data.advantages[0] = std::numeric_limits<float>::quiet_NaN();

		for (auto* learner : {eager.get(), captured.get()}) {
			Report report;
			RunUpdate(*learner, experience, BUFFER_SEED + update, report);
			EXPECT_EQ(report["Optimizer/AMP Skipped Steps"] > 0, overflow);
			if (learner == captured.get())
				EXPECT_GT(report["Debug/Training Graph Replays"], 0);
			SaveLearnerState(*learner, folder / (learner == eager.get() ? "eager" : "replay"));
		}

		Comparison comparison({1e-4, 1e-6});
		comparison.Folders(folder / "eager", folder / "replay");
		ASSERT_TRUE(comparison.mismatches.empty()) << JoinMismatches(comparison.mismatches);
	}
}

TEST(GoldenUpdate, CapturedFisherMatchesEagerAsTheCoefficientAndLossScaleChange) {
	ROCKETFORGE_REQUIRE_CUDA();

	// Fewer Fisher rows than an optimizer batch, in a full and a partial chunk, through self-attention's per-token sites.
	const auto useFisher = [](RocketForge::LearnerConfig& config) {
		const bool selfAttention = true;
		UseAttention(config, selfAttention, ModelActivationType::SWIGLU);
		config.rollout.microBatchSize = 8;
		RocketForge::FisherPenaltyConfig& fisher = config.policyUpdate.useFisherPenalty.emplace();
		fisher.control = RocketForge::FisherControlMode::Adaptive;
		fisher.rowsPerBatch = 31;
		fisher.rowsPerChunk = 16;
	};
	GoldenCase fp32{"captured-fisher", useFisher};
	fp32.attention = true;
	GoldenCase fp16{"captured-fisher-fp16", [useFisher](RocketForge::LearnerConfig& config) {
						useFisher(config);
						config.compute.trainingPrecision = TrainingPrecision::FP16;
						config.policyUpdate.useFisherPenalty->estimator = FisherEstimator::SampledAction;
					}};
	fp16.attention = true;

	// The second read comes after a hidden site, so the penalty differentiates its gradient.
	GoldenCase reads{"captured-fisher-reads", [useFisher](RocketForge::LearnerConfig& config) {
						 useFisher(config);
						 const bool selfAttention = false;
						 UseAttention(config, selfAttention, ModelActivationType::SWIGLU);
						 RocketForge::Entity::Block& layers = config.networks.policy.encoder->layers;
						 layers = RocketForge::Entity::Repeat(2, layers);
					 }};
	reads.attention = true;

	// Four optimizer batches per update, each with four PPO microbatches.
	// The Fisher tail is 15, then 14, then 13. Only the first two tails keep a recording.
	struct Rollout {
		int64_t rows;
		int fisherReplays;
	};

	const Rollout rollouts[] = {{64, 6}, {64, 8}, {60, 7}, {58, 4}, {64, 8}, {64, 6}};
	const torch::Device device(torch::kCUDA);

	for (const GoldenCase& testCase : {fp32, fp16, reads}) {
		SCOPED_TRACE(testCase.label);
		auto eager = MakeLearner(testCase, device);
		auto captured = MakeLearner(testCase, device);
		captured->Config().compute.useTrainingGraphs = true;
		const auto folder = RocketForgeTests::TestTempDir(testCase.label);
		double previousCoefficient = 0;
		bool previousOverflow = false;

		for (size_t update = 0; update < std::size(rollouts); ++update) {
			SCOPED_TRACE(update);
			auto experience = MakeExperience(testCase, device, rollouts[update].rows);
			const bool newSampleBudget = update == std::size(rollouts) - 1;

			// A different sample budget makes the previously eager 13-row tail a regular part of every batch.
			if (newSampleBudget) {
				for (auto* learner : {eager.get(), captured.get()})
					learner->Config().policyUpdate.useFisherPenalty->rowsPerBatch = 29;
			}

			// In FP16 a nonfinite advantage skips the steps and halves the loss scale that the next update's chunks read.
			const bool overflow = testCase.label == fp16.label && update == 1;
			if (overflow)
				experience.data.advantages[0] = std::numeric_limits<float>::quiet_NaN();

			for (auto* learner : {eager.get(), captured.get()}) {
				// Both learners use the same draws from the global generator.
				torch::manual_seed(CASE_SEED + update);
				Report report;
				RunUpdate(*learner, experience, BUFFER_SEED + update, report);
				const double skipped = report.Has("Optimizer/AMP Skipped Steps") ? report["Optimizer/AMP Skipped Steps"] : 0;
				EXPECT_EQ(skipped > 0, overflow);

				if (learner == captured.get()) {
					const int warmedBatches = update == 0 || newSampleBudget ? 3 : 4;
					const int ppoReplaysPerBatch = 5;
					EXPECT_EQ(
						report["Debug/Training Graph Replays"],
						warmedBatches * ppoReplaysPerBatch - skipped + rollouts[update].fisherReplays
					);
					EXPECT_EQ(report["Timing/Graph Recaptures"], newSampleBudget ? 1 : 0);

					// Adaptive control moves the coefficient after every update it accepts.
					if (update > 0 && !previousOverflow)
						EXPECT_NE(report["Optimizer/Fisher Coefficient"], previousCoefficient);
					previousCoefficient = report["Optimizer/Fisher Coefficient"];
				}

				const auto output = folder / (learner == eager.get() ? "eager" : "replay");
				SaveLearnerState(*learner, output);
				WriteJson(ReportJson(report), output / "report.json");
			}

			previousOverflow = overflow;
			Comparison comparison({1e-4, 1e-6});
			comparison.Folders(folder / "eager", folder / "replay");
			ASSERT_TRUE(comparison.mismatches.empty()) << JoinMismatches(comparison.mismatches);
		}
	}
}

TEST(GoldenUpdate, CapturedEntropyProbeMatchesEagerAsGroupSizesChange) {
	ROCKETFORGE_REQUIRE_CUDA();
	const GoldenCase testCase{"captured-entropy-probe", [](RocketForge::LearnerConfig& config) {
								  config.policyUpdate.entropyScale = 0.018f;
								  config.PPO().useEntropyController.emplace().mode = EntropyControlMode::Adaptive;
								  config.PPO().useEntropyController->arenaGroups = EntropyControllerConfig::MIN_ARENA_GROUPS;
								  config.PPO().useEntropyController->windowTimesteps = EntropyController::MIN_WINDOW_UPDATES * ROWS;
							  }};

	// Random arenas give each group a different row count, so some chunks are padded and some sizes stay eager.
	const int64_t rolloutRows[] = {64, 64, 60, 58, 64, 64};
	const torch::Device device(torch::kCUDA);
	auto eager = MakeLearner(testCase, device);
	auto captured = MakeLearner(testCase, device);
	captured->Config().compute.useTrainingGraphs = true;
	const auto folder = RocketForgeTests::TestTempDir("captured-entropy-probe");

	for (size_t update = 0; update < std::size(rolloutRows); ++update) {
		SCOPED_TRACE(update);
		auto experience = MakeExperience(testCase, device, rolloutRows[update]);

		for (auto* learner : {eager.get(), captured.get()}) {
			Report report;
			RunUpdate(*learner, experience, BUFFER_SEED + update, report);

			if (learner == captured.get()) {
				// The first optimizer batch and each layout change cost one PPO warm-up.
				// Only a repeated rollout shape is guaranteed to hit the probe's bounded cache.
				const int batchesPerUpdate = 4, ppoReplaysPerBatch = 3;
				const int warmedBatches = batchesPerUpdate - (update == 0) - static_cast<int>(report["Timing/Graph Recaptures"]);
				const int ppoReplays = warmedBatches * ppoReplaysPerBatch;
				if (update == 0)
					EXPECT_EQ(report["Debug/Training Graph Replays"], ppoReplays);
				else if (rolloutRows[update] == rolloutRows[update - 1])
					EXPECT_GT(report["Debug/Training Graph Replays"], ppoReplays);
				else
					EXPECT_GE(report["Debug/Training Graph Replays"], ppoReplays);

				// Once the window holds enough updates, the replayed gradients are evaluated after every update.
				const bool due = update + 1 >= EntropyController::MIN_WINDOW_UPDATES;
				EXPECT_EQ(report["Debug/Entropy Controller Evaluated"], due ? 1 : 0);
			}

			const auto output = folder / (learner == eager.get() ? "eager" : "replay");
			SaveLearnerState(*learner, output);
			WriteJson(ReportJson(report), output / "report.json");
		}

		Comparison comparison({1e-4, 1e-6});
		comparison.Folders(folder / "eager", folder / "replay");
		ASSERT_TRUE(comparison.mismatches.empty()) << JoinMismatches(comparison.mismatches);
	}
}

TEST(GoldenUpdate, CapturedReachabilityAndHlGaussMatchEagerAcrossTheHandoff) {
	ROCKETFORGE_REQUIRE_CUDA();
	const GoldenCase testCase{"captured-reach-histogram", [](RocketForge::LearnerConfig& config) {
								  config.PPO().useReachability.emplace();
								  config.critic.useHlGauss.emplace();
								  config.critic.networkCount = 2;

								  // A non-divisible chunk leaves a padded final chunk in each batch.
								  config.rollout.microBatchSize = 7;

								  // Hand off after the second pass, so later updates record the live histogram's gradient path.
								  config.critic.useHlGauss->warmPasses = 2;
								  config.critic.useHlGauss->tolerance = 1e6f;
							  }};
	const torch::Device device(torch::kCUDA);
	auto eager = MakeLearner(testCase, device);
	auto captured = MakeLearner(testCase, device);
	captured->Config().compute.useTrainingGraphs = true;
	const auto folder = RocketForgeTests::TestTempDir("captured-reach-histogram");

	for (int update = 0; update < 4; ++update) {
		SCOPED_TRACE(update);
		auto experience = MakeExperience(testCase, device);

		for (auto* learner : {eager.get(), captured.get()}) {
			Report report;
			RunUpdate(*learner, experience, BUFFER_SEED + update, report);
			EXPECT_EQ(report["Debug/Critic HL-Gauss Live"] > 0, update >= 1);
			EXPECT_TRUE(report.Has("Reach/Aux Loss"));
			if (learner == captured.get())
				EXPECT_GT(report["Debug/Training Graph Replays"], 0);
			const auto output = folder / (learner == eager.get() ? "eager" : "replay");
			SaveLearnerState(*learner, output);
			WriteJson(ReportJson(report), output / "report.json");
		}

		Comparison comparison({1e-4, 1e-6});
		comparison.Folders(folder / "eager", folder / "replay");
		ASSERT_TRUE(comparison.mismatches.empty()) << JoinMismatches(comparison.mismatches);
	}
}

TEST(GoldenUpdate, CapturedCoupledReachabilityMatchesEagerThroughTheRamp) {
	ROCKETFORGE_REQUIRE_CUDA();

	// Each update trains ROWS timesteps and reports the coupling it trained with: zero for two updates, then half, then full.
	const GoldenCase testCase{"captured-coupled-reach", [](RocketForge::LearnerConfig& config) {
								  config.PPO().useReachability.emplace();
								  config.PPO().useReachability->encoderCoupling = RocketForge::ReachEncoderCoupling{ROWS, 2 * ROWS};
								  config.rollout.microBatchSize = 7;
							  }};
	const torch::Device device(torch::kCUDA);
	auto eager = MakeLearner(testCase, device);
	auto captured = MakeLearner(testCase, device);
	captured->Config().compute.useTrainingGraphs = true;
	const auto folder = RocketForgeTests::TestTempDir("captured-coupled-reach");
	const double expectedCoupling[] = {0, 0, 0.5, 1};

	for (int update = 0; update < 4; ++update) {
		SCOPED_TRACE(update);
		auto experience = MakeExperience(testCase, device);

		for (auto* learner : {eager.get(), captured.get()}) {
			Report report;
			RunUpdate(*learner, experience, BUFFER_SEED + update, report);
			EXPECT_DOUBLE_EQ(report["Reach/Coupling"], expectedCoupling[update]);
			EXPECT_TRUE(report.Has("Reach/Policy Grad Share"));
			EXPECT_GT(report["Reach/Critic Full Grad Share"], 0);
			if (learner == captured.get())
				EXPECT_GT(report["Debug/Training Graph Replays"], 0);
			const auto output = folder / (learner == eager.get() ? "eager" : "replay");
			SaveLearnerState(*learner, output);
			WriteJson(ReportJson(report), output / "report.json");
		}

		Comparison comparison({1e-4, 1e-6});
		comparison.Folders(folder / "eager", folder / "replay");
		ASSERT_TRUE(comparison.mismatches.empty()) << JoinMismatches(comparison.mismatches);
	}
}

TEST(GoldenUpdate, CapturedUpdatesKeepTheirRecordingAcrossRolloutSizes) {
	ROCKETFORGE_REQUIRE_CUDA();

	// Fixed-T collection overshoots its target by a varying few hundred rows; every recapture costs a fresh graph memory pool.
	constexpr int64_t TARGET_ROWS = 250000;
	const auto useRolloutSizes = [](RocketForge::LearnerConfig& config) {
		config.rollout.timestepsPerIteration = TARGET_ROWS;
		config.rollout.batchSize = TARGET_ROWS;
		config.rollout.microBatchSize = TARGET_ROWS / 5;
		config.compute.useTrainingGraphs = true;
	};

	// An ensemble's split points move with the valid-row count unless it splits the padded rows.
	const GoldenCase cases[] = {
		{"one-critic", useRolloutSizes},
		{"two-critics-hl-gauss",
		 [useRolloutSizes](RocketForge::LearnerConfig& config) {
			 useRolloutSizes(config);
			 config.critic.networkCount = 2;
			 config.critic.useHlGauss.emplace();
		 }},
	};
	const torch::Device device(torch::kCUDA);
	const int64_t validRowCounts[] = {250166, 250506, 250300};
	const int64_t rows = *std::max_element(std::begin(validRowCounts), std::end(validRowCounts));

	for (const GoldenCase& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		auto learner = MakeLearner(testCase, device);

		// The learner keeps one buffer for the whole run.
		ExperienceBuffer buffer(BUFFER_SEED, device);
		for (size_t update = 0; update < std::size(validRowCounts); ++update) {
			SCOPED_TRACE(update);
			GoldenExperience experience = MakeExperience(testCase, device, rows);
			experience.data.valid = (torch::arange(rows, device) < validRowCounts[update]).to(torch::kFloat);
			buffer.data = experience.data;

			Report report;
			const bool isFirstIteration = false;
			learner->Learn(buffer, report, isFirstIteration);
			EXPECT_GT(report["Debug/Training Graph Replays"], 0);
			EXPECT_EQ(report["Timing/Graph Recaptures"], 0);
		}
	}
}

TEST(GoldenUpdate, FittedMicroBatchSettlesAfterTheFirstUpdate) {
	ROCKETFORGE_REQUIRE_CUDA();

	constexpr int64_t TARGET_ROWS = 250000;
	const GoldenCase testCase{"fitted", [](RocketForge::LearnerConfig& config) {
								  config.rollout.timestepsPerIteration = TARGET_ROWS;
								  config.rollout.batchSize = TARGET_ROWS;
								  config.rollout.microBatchSize = TARGET_ROWS;
								  config.compute.useTrainingGraphs = true;
								  config.compute.fitMicroBatchToMemory = true;
							  }};
	const torch::Device device(torch::kCUDA);
	auto learner = MakeLearner(testCase, device);
	ExperienceBuffer buffer(BUFFER_SEED, device);
	EXPECT_EQ(learner->MicroBatchRows(), TARGET_ROWS);

	// The first update fits and measures; a refit may lower the rows once, which the second update records afresh.
	std::vector<double> rows, recaptures;
	for (int update = 0; update < 3; ++update) {
		GoldenExperience experience = MakeExperience(testCase, device, TARGET_ROWS);
		buffer.data = experience.data;

		Report report;
		const bool isFirstIteration = false;
		learner->Learn(buffer, report, isFirstIteration);
		rows.push_back(report["Progress/Micro Batch"]);
		recaptures.push_back(report["Timing/Graph Recaptures"]);
	}

	EXPECT_GT(rows[0], 0);
	EXPECT_LE(rows[0], TARGET_ROWS);
	EXPECT_LE(rows[1], rows[0]);
	EXPECT_EQ(rows[2], rows[1]);
	EXPECT_EQ(learner->MicroBatchRows(), rows[2]);
	EXPECT_EQ(recaptures[1], rows[1] < rows[0] ? 1 : 0);
	EXPECT_EQ(recaptures[2], 0);
}

TEST(GoldenUpdate, CapturedUpdatesRespectParameterFreezeAndUnfreeze) {
	ROCKETFORGE_REQUIRE_CUDA();
	const GoldenCase testCase{"freeze", [](RocketForge::LearnerConfig&) {}};
	const torch::Device device(torch::kCUDA);
	auto eager = MakeLearner(testCase, device);
	auto captured = MakeLearner(testCase, device);
	captured->Config().compute.useTrainingGraphs = true;
	const auto folder = RocketForgeTests::TestTempDir("captured-freeze");

	for (int update = 0; update < 3; ++update) {
		SCOPED_TRACE(update);
		auto experience = MakeExperience(testCase, device);

		for (auto* learner : {eager.get(), captured.get()}) {
			auto bias = learner->Networks().Policy().parameters().back();
			bias.set_requires_grad(update != 1);
			const auto before = bias.detach().clone();

			Report report;
			RunUpdate(*learner, experience, BUFFER_SEED + update, report);

			EXPECT_EQ(torch::equal(before, bias), update == 1);
			if (learner == captured.get())
				EXPECT_GT(report["Debug/Training Graph Replays"], 0);
			SaveLearnerState(*learner, folder / (learner == eager.get() ? "eager" : "replay"));
		}

		Comparison comparison({1e-4, 1e-6});
		comparison.Folders(folder / "eager", folder / "replay");
		ASSERT_TRUE(comparison.mismatches.empty()) << JoinMismatches(comparison.mismatches);
	}
}

TEST(GoldenUpdate, FailedGraphWarmupDiscardsPartialGradientsBeforeRetry) {
	ROCKETFORGE_REQUIRE_CUDA();
	const GoldenCase testCase{"retry", [](RocketForge::LearnerConfig&) {}};
	const torch::Device device(torch::kCUDA);
	auto captured = MakeLearner(testCase, device);
	captured->Config().compute.useTrainingGraphs = true;
	auto experience = MakeExperience(testCase, device);
	auto bias = captured->Networks().Policy().parameters().back();
	int backwards = 0;
	const auto hook = bias.register_hook([&](torch::Tensor grad) {
		TORCH_CHECK(++backwards != 2, "Interrupted second microbatch");
		return grad;
	});
	Report interrupted;
	EXPECT_THROW(RunUpdate(*captured, experience, BUFFER_SEED, interrupted), c10::Error);
	bias.remove_hook(hook);
	ASSERT_EQ(backwards, 2);
	for (auto* model : captured->Models())
		for (const auto& parameter : model->parameters())
			EXPECT_FALSE(parameter.grad().defined());

	auto eager = MakeLearner(testCase, device);
	const auto folder = RocketForgeTests::TestTempDir("captured-retry");

	for (auto* learner : {eager.get(), captured.get()}) {
		Report report;
		RunUpdate(*learner, experience, BUFFER_SEED, report);
		SaveLearnerState(*learner, folder / (learner == eager.get() ? "eager" : "replay"));
	}

	Comparison comparison({1e-4, 1e-6});
	comparison.Folders(folder / "eager", folder / "replay");
	EXPECT_TRUE(comparison.mismatches.empty()) << JoinMismatches(comparison.mismatches);
}

TEST(GoldenUpdate, AutogradErrorsDuringCaptureReachTheCaller) {
	ROCKETFORGE_REQUIRE_CUDA();
	const GoldenCase testCase{"capture-error", [](RocketForge::LearnerConfig&) {}};
	const torch::Device device(torch::kCUDA);
	auto learner = MakeLearner(testCase, device);
	learner->Config().compute.useTrainingGraphs = true;
	auto experience = MakeExperience(testCase, device);
	auto bias = learner->Networks().Policy().parameters().back();
	int backwards = 0;
	const auto hook = bias.register_hook([&](torch::Tensor grad) {
		// The first batch runs eagerly, one backward for each of its two microbatches; the third backward is the first one captured.
		TORCH_CHECK(++backwards != 3, "Interrupted recording");
		return grad;
	});
	Report report;

	try {
		RunUpdate(*learner, experience, BUFFER_SEED, report);
		ADD_FAILURE() << "The failed backward was retried";
	} catch (const c10::Error& error) {
		EXPECT_NE(std::string(error.what_without_backtrace()).find("Interrupted recording"), std::string::npos);
	}

	bias.remove_hook(hook);
	EXPECT_EQ(backwards, 3);
}

TEST(GoldenUpdate, UnsupportedHostReadDuringCaptureFallsBackToEager) {
	ROCKETFORGE_REQUIRE_CUDA();
	const GoldenCase testCase{"capture-fallback", [](RocketForge::LearnerConfig&) {}};
	const torch::Device device(torch::kCUDA);
	auto eager = MakeLearner(testCase, device);
	auto captured = MakeLearner(testCase, device);
	captured->Config().compute.useTrainingGraphs = true;
	auto experience = MakeExperience(testCase, device);
	const auto folder = RocketForgeTests::TestTempDir("captured-fallback");

	for (auto* learner : {eager.get(), captured.get()}) {
		auto bias = learner->Networks().Policy().parameters().back();
		const auto hook = bias.register_hook([](torch::Tensor grad) {
			grad.sum().item<float>();
			return grad;
		});
		Report report;
		RunUpdate(*learner, experience, BUFFER_SEED, report);
		bias.remove_hook(hook);
		if (learner == captured.get())
			EXPECT_EQ(report["Debug/Training Graph Replays"], 0);

		learner->Config().policyUpdate.clipRange *= 0.5f;
		Report next;
		RunUpdate(*learner, experience, BUFFER_SEED + 1, next);

		if (learner == captured.get())
			EXPECT_GT(next["Debug/Training Graph Replays"], 0);
		SaveLearnerState(*learner, folder / (learner == eager.get() ? "eager" : "replay"));
	}

	Comparison comparison({1e-4, 1e-6});
	comparison.Folders(folder / "eager", folder / "replay");
	EXPECT_TRUE(comparison.mismatches.empty()) << JoinMismatches(comparison.mismatches);
}

TEST(GoldenUpdate, GpuMatchesRecordingWithinTolerance) {
	ROCKETFORGE_REQUIRE_CUDA();
	if (!GoldenRoot())
		GTEST_SKIP() << "FORGE_GOLDEN_UPDATE_DIR is not set";

	// GPU kernels may reorder reductions between runs, so GPU checks allow rounding-level differences.
	const Tolerance fp32 = { 1e-4, 1e-6 };
	const Tolerance bf16 = { 2e-2, 1e-3 };
	RecordOrCheckEveryCase(torch::kCUDA, "cuda", fp32, bf16);
}
