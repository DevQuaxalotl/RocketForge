#include <gtest/gtest.h>

#include <RocketForgeInference/Networks/HlGaussCheckpoint.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/AddOns/SelfImitation/SelfImitation.h>
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeInference/Agents/AgentModelConfig.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Inference/InferUnit.h>
#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include <Inference/InferenceModelSource.h>
#include <SaveConverter/SaveConverter.h>
#include <TrainingSetup/TrainingSetupSnapshot.h>

#include "TestSupport.h"

#include <torch/serialize.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>

namespace {
	using namespace RocketForge;

	/**
	 * Copies the checkpoint, and its segment's setup when it sits in a segment, into root with the same layout.
	 * Returns the copied checkpoint folder.
	 */
	std::filesystem::path CopyCheckpointForConversion(const std::filesystem::path& checkpoint, const std::filesystem::path& root) {
		namespace fs = std::filesystem;
		const fs::path source = fs::canonical(checkpoint);
		const bool inSegment = source.parent_path().filename() == "checkpoints";
		const fs::path destination =
			inSegment ? root / source.parent_path().parent_path().filename() / "checkpoints" / source.filename() : root / source.filename();
		fs::create_directories(destination);
		fs::copy(source, destination, fs::copy_options::recursive);

		if (inSegment) {
			const fs::path segment = source.parent_path().parent_path();
			for (const char* name : {"training_setup.json", "segment.json"})
				if (fs::is_regular_file(segment / name))
					fs::copy_file(segment / name, destination.parent_path().parent_path() / name);
		}

		return destination;
	}

	/** Sets the optimizer types and Wiener settings that trained the checkpoint in folder,
		from its setup or its policy optimizer archive. */
	void RestoreOptimizers(LearnerConfig& config, const TrainingSetupSnapshot& setup, const std::filesystem::path& folder) {
		for (const auto& parameter : setup.hyperparameters) {
			if (parameter.group != "Training")
				continue;
			auto& training = config.training;
			RocketForge::ModelOptimType type;

			if (RocketForge::MODEL_OPTIM_TYPE_NAMES.ValueOf(parameter.value, type)) {
				if (parameter.name == "Policy Optimizer")
					training.policy.optimizer = type;
				else if (parameter.name == "Critic Optimizer")
					training.critic.optimizer = type;
				else if (parameter.name == "Shared Head Optimizer")
					training.sharedHead.optimizer = type;
			}

			if (parameter.name == "Wiener Horizon")
				training.optimizer.wiener.horizon = std::stod(parameter.value);
			else if (parameter.name == "Wiener Lag")
				training.optimizer.wiener.lag = std::stoll(parameter.value);
		}

		// Early setup files predate the optimizer fields and were used with both policy optimizers.
		if (!config.training.policy.optimizer) {
			torch::serialize::InputArchive archive;
			archive.load_from((folder / "POLICY_OPTIM.lt").string(), torch::kCPU);
			c10::IValue version;

			if (archive.try_read("wiener_version", version)) {
				config.training.policy.optimizer = RocketForge::ModelOptimType::WIENER_ADAM;
				c10::IValue horizon, lag;
				archive.read("horizon", horizon);
				archive.read("lag", lag);
				config.training.optimizer.wiener.horizon = horizon.toDouble();
				config.training.optimizer.wiener.lag = lag.toInt();
			} else {
				config.training.policy.optimizer = RocketForge::ModelOptimType::ADAM;
			}
		}
	}
}

TEST(NetworkSet, LoadsBaselineCheckpoint) {
	const char* path = std::getenv("FORGE_BASELINE_CHECKPOINT");
	if (!path || !*path)
		GTEST_SKIP() << "Set FORGE_BASELINE_CHECKPOINT to a pre-refactor PPO checkpoint";

	// Current readers refuse the old format, so the test converts a copy as upgrade-saves would and leaves the original alone.
	const std::filesystem::path root = RocketForgeTests::TestTempDir("baseline_checkpoint");
	const std::filesystem::path folder = CopyCheckpointForConversion(path, root);
	const char* setupOverride = std::getenv("FORGE_BASELINE_SETUP");
	if (setupOverride && *setupOverride)
		std::filesystem::copy_file(setupOverride, folder / "training_setup.json", std::filesystem::copy_options::overwrite_existing);

	RocketForge::ConvertSaves(root);

	const auto setupPath = RocketForge::FindModelSetupFile(folder);
	const auto setup = RocketForge::LoadExistingTrainingSetupSnapshot(setupPath);
	ASSERT_TRUE(setup && setup->agentSetup) << setupPath;

	auto agent = AgentRegistry::Create(setup->agentName);
	ASSERT_NE(agent, nullptr) << setup->agentName;
	RocketForge::ApplyAgentSetupSnapshot(*agent, *setup->agentSetup);

	// Rebuild the learner layout that wrote the checkpoint from its files.
	RocketForge::LearnerConfig config;
	RocketForge::ApplyVersion1Defaults(config);
	config.networks.policy = RocketForge::ResolveModelConfig(*agent, agent->policy);
	config.networks.critic = RocketForge::ResolveModelConfig(*agent, agent->critic);
	config.networks.sharedHead = RocketForge::ResolveModelConfig(*agent, agent->sharedHead);
	config.auxiliaryActivation = agent->modelActivationType;
	config.critic.networkCount = RocketForge::CheckpointFolders::CheckpointCriticNetworks(folder);

	if (RocketForge::CheckpointFolders::CheckpointUsesGoalCritic(folder))
		config.PPO().useGoalCritic.emplace();
	else
		config.PPO().useGoalCritic.reset();

	if (RocketForge::SelfImitation::HasCheckpoint(folder))
		config.PPO().useSelfImitation.emplace();

	const auto histogram = RocketForge::HlGaussCheckpoint::Read(folder);
	if (histogram) {
		config.critic.useHlGauss.emplace();
		config.critic.useHlGauss->bins = histogram->bins;
		config.critic.useHlGauss->support = histogram->support;
		config.critic.useHlGauss->sigmaRatio = histogram->sigmaRatio;
	}

	if (!std::filesystem::is_regular_file(folder / "REACH_PHI.lt"))
		config.PPO().useReachability.reset();
	else
		config.PPO().useReachability.emplace().carStateHead = std::filesystem::is_regular_file(folder / "REACH_PSI_CARSTATE.lt");
	RestoreOptimizers(config, *setup, folder);

	const auto stats = nlohmann::json::parse(std::ifstream(folder / "RUNNING_STATS.json"));
	config.critic.decomposed.enabled = stats.contains("value_heads");
	const int outputs = config.critic.decomposed.enabled ? static_cast<int>(stats.at("value_heads").size()) : 1;

	const std::unique_ptr<RLGC::ActionParser> actions(agent->MakeActionParser());
	ASSERT_NE(actions, nullptr);
	const int obsSize = agent->GetObsSize(), numActions = actions->GetActionAmount();

	const bool initializeModels = true;
	RocketForge::PPOLearner learner(obsSize, numActions, config, torch::kCPU, initializeModels, outputs);
	RocketForge::PPOLearner reference(obsSize, numActions, config, torch::kCPU, initializeModels, outputs);
	learner.LoadFrom(folder);

	const bool allowNotExist = false;
	const bool optimizerRequired = true;

	for (RocketForge::Model* model : learner.Models()) {
		SCOPED_TRACE(model->modelName);
		RocketForge::Model* expected = reference.FindModel(model->modelName);
		ASSERT_NE(expected, nullptr);
		expected->Load(folder, allowNotExist);
		ASSERT_TRUE(torch::equal(model->CopyParams(), expected->CopyParams()));
		auto& referenceGroup = reference.Training().GroupFor(*expected);
		ASSERT_TRUE(referenceGroup.Load(folder, torch::kCPU, optimizerRequired));

		// An optimizer can silently start fresh while the restored weights still look correct.
		// Its next update must match a strict, independent read of the original optimizer archive.
		auto& group = learner.Training().GroupFor(*model);
		for (RocketForge::Model* network : {model, expected})
			for (auto& parameter : network->parameters())
				parameter.mutable_grad() = torch::ones_like(parameter);

		const auto before = expected->CopyParams();
		group.SetLearningRate(1e-3f);
		referenceGroup.SetLearningRate(1e-3f);
		group.Step();
		referenceGroup.Step();
		ASSERT_FALSE(torch::equal(before, expected->CopyParams()));
		EXPECT_TRUE(torch::equal(model->CopyParams(), expected->CopyParams()));
	}

	// The benchmark, RLBot and the debugger load a segment checkpoint through its inference source,
	// which also checks the converted folder's save format.
	if (folder.parent_path().filename() == "checkpoints") {
		const auto resolved = RocketForge::ResolveInferenceAgent(RocketForge::FromSegmentCheckpoint(setup->agentName, folder));
		const std::unique_ptr<RLGC::ObsBuilder> obsBuilder(resolved.agent->MakeObsBuilder());
		const std::unique_ptr<RLGC::ActionParser> parser(resolved.agent->MakeActionParser());
		const bool useGPU = false;
		EXPECT_NE(RocketForge::MakeInferUnit(resolved, obsBuilder.get(), parser.get(), useGPU), nullptr);
	}
}

TEST(InferUnit, KeepsTheMinimumActionProbability) {
	const int obsSize = 3, numActions = 90;
	Agent agent;
	agent.sharedHead.layerSizes = {};
	agent.policy.layerSizes = {};

	const std::unique_ptr<RocketForge::NetworkSet> networks = agent.MakeInferenceNetworks(obsSize, numActions, torch::kCPU);
	{
		// One action far ahead of the rest leaves them below any useful minimum.
		RG_NO_GRAD;
		for (RocketForge::Model* model : networks->Models())
			for (torch::Tensor& parameter : model->parameters())
				if (parameter.dim() == 1)
					parameter[0] = 50.f;
	}

	const std::filesystem::path folder = RocketForgeTests::TestTempDir("infer_unit_minimum");
	networks->Save(folder);

	const std::unique_ptr<RLGC::ActionParser> parser(new RLGC::DefaultAction());
	ASSERT_EQ(parser->GetActionAmount(), numActions);
	RLGC::ObsBuilder* noObsBuilder = nullptr;
	const bool useGPU = false;
	RocketForge::InferUnit unit(noObsBuilder, obsSize, parser.get(), agent, folder, useGPU);
	unit.captureDiagnostics = true;

	const std::vector<float> obs(obsSize, 0.5f);
	const std::vector<uint8_t> masks(numActions, 1);
	const int rows = 1;
	const bool deterministic = false;
	const float temperature = 1;

	unit.BatchInferActionIndicesFromObs(obs, masks, rows, deterministic, temperature);
	EXPECT_LT(std::ranges::min(unit.lastActionProbs), 1e-6f);

	unit.minActionProbability = 0.005f;
	unit.BatchInferActionIndicesFromObs(obs, masks, rows, deterministic, temperature);
	EXPECT_GE(std::ranges::min(unit.lastActionProbs), 0.004f);
}
