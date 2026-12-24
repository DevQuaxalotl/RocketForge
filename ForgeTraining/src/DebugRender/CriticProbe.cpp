#include "CriticProbe.h"

#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeInference/Networks/HlGaussCheckpoint.h>
#include <RocketForgeInference/Agents/AgentModelConfig.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Networks/Model.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeInference/Networks/ModelNames.h>

#include <nlohmann/json.hpp>

#include <fstream>
#include <string>

using namespace std;
using namespace RLGC;
using namespace ForgeDebug;

namespace fs = std::filesystem;

void ForgeDebug::ValueHeadStats::Serialize(RocketForge::JsonArchive& ar) {
	ar.Field("name", name);
	ar.Field("initialized", initialized);
	ar.Field("mean", mean);
	ar.Field("mean_sq", meanSq);
}

namespace {
	/** The saved fields of RocketForge::WelfordStat, which is private to the learner library. */
	struct SavedReturnStat {
		double mean = 0.0;
		double var = 0.0;
		int64_t count = 0;

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.Field("mean", mean);
			ar.Field("var", var);
			ar.Field("count", count);
		}
	};
}

namespace RocketForge
{
	optional<CriticCheckpointStats> LoadCriticCheckpointStats(const fs::path& checkpointFolder)
	{
		ifstream file(checkpointFolder / RocketForge::RUNNING_STATS_FILE_NAME);
		if (!file.is_open())
			return nullopt;

		const bool allowExceptions = false;
		nlohmann::json json = nlohmann::json::parse(file, nullptr, allowExceptions);
		if (json.is_discarded() || !json.is_object())
			return nullopt;

		CriticCheckpointStats stats;
		optional<SavedReturnStat> returnStat;

		RocketForge::JsonArchive ar = RocketForge::JsonArchive::MakeLoader(json);
		ar.Field("value_heads", stats.valueHeads);
		ar.Field("return_stat", returnStat);
		if (!ar.GetErrors().empty())
			return nullopt;

		if (returnStat)
			stats.returnStd = WelfordStd(returnStat->var, returnStat->count);

		return stats;
	}

	unique_ptr<CriticProbe> CriticProbe::TryLoad(const CriticProbeLoadConfig& config)
	{
		if (!fs::exists(config.checkpointFolder / "CRITIC.lt")) {
			RG_LOG("Critic display: no CRITIC.lt in " << config.checkpointFolder << ", critic hidden");
			return nullptr;
		}

		optional<CriticCheckpointStats> stats = LoadCriticCheckpointStats(config.checkpointFolder);
		if (!stats) {
			RG_LOG("Critic display: no readable RUNNING_STATS.json in " << config.checkpointFolder << ", critic hidden");
			return nullptr;
		}

		unique_ptr<CriticProbe> probe(new CriticProbe());
		probe->_obsSize = config.agent->GetObsSize();
		probe->_useGPU = config.useGPU;
		probe->_sigmaFloor = config.popArtSigmaFloor;
		probe->_returnStd = stats->returnStd;

		const int numCriticOutputs = stats->valueHeads.empty() ? 1 : (int)stats->valueHeads.size();
		const torch::Device device = config.useGPU ? torch::kCUDA : torch::kCPU;

		// A critic whose output count doesn't match the saved value heads fails here as a shape mismatch.
		try {
			const auto histogram = RocketForge::HlGaussCheckpoint::Read(config.checkpointFolder);
			probe->_readout = make_unique<CriticReadout>(CriticReadout::ForState(histogram, device));

			NetworkSetConfig networkConfig;
			networkConfig.policy = RocketForge::ResolveModelConfig(*config.agent, config.agent->policy);
			networkConfig.critic = RocketForge::ResolveModelConfig(*config.agent, config.agent->critic);
			networkConfig.sharedHead = RocketForge::ResolveModelConfig(*config.agent, config.agent->sharedHead);
			networkConfig.addLayerNorm = config.agent->addLayerNorm;
			networkConfig.gameMode = config.agent->gameMode;
			NetworkShape shape{
				probe->_obsSize,
				config.numActions,
				numCriticOutputs,
				RocketForge::CheckpointFolders::CheckpointCriticNetworks(config.checkpointFolder),
				RocketForge::CheckpointFolders::CheckpointUsesCriticTrunk(config.checkpointFolder),
				histogram ? histogram->bins : 0
			};

			probe->_models = make_unique<NetworkSet>(networkConfig, shape, device);
			probe->_models->Load(config.checkpointFolder);
		} catch (const exception& e) {
			RG_LOG("Critic display: failed to load the critic from " << config.checkpointFolder << ": " << e.what());
			return nullptr;
		}

		for (const ValueHeadStats& headStats : stats->valueHeads) {
			DecomposedCriticHead head;
			head.stats = headStats;
			probe->_heads.push_back(head);
		}
		probe->RemapHeads(*config.rewards);

		return probe;
	}

	void CriticProbe::RemapHeads(const vector<WeightedReward>& rewards)
	{
		_headRewardIndices.clear();
		for (const DecomposedCriticHead& head : _heads) {
			int rewardIdx = -1;
			for (int i = 0; i < (int)rewards.size(); i++) {
				if (rewards[i].reward->GetName() == head.stats.name) {
					rewardIdx = i;
					break;
				}
			}
			_headRewardIndices.push_back(rewardIdx);
		}
	}

	CriticProbe::~CriticProbe() = default;

	CriticDebugData CriticProbe::Evaluate(const vector<float>& obs, const vector<WeightedReward>& rewards) const
	{
		RG_ASSERT((int)obs.size() == _obsSize);
		RG_NO_GRAD;

		const torch::Device device = _useGPU ? torch::kCUDA : torch::kCPU;

		torch::Tensor obsTensor = torch::tensor(obs).reshape({ 1, (int64_t)_obsSize }).to(device);
		torch::Tensor outputs = RocketForge::ModelManager::InferCriticHeads(obsTensor, *_models, nullptr, *_readout).flatten();
		const vector<float> outputValues = RocketForge::TENSOR_TO_VEC<float>(outputs);

		if (_heads.empty())
			return MakeSingleCriticEstimate(outputValues[0], _returnStd);

		vector<DecomposedCriticHead> heads = _heads;
		for (size_t headIdx = 0; headIdx < heads.size(); headIdx++) {
			const int rewardIdx = _headRewardIndices[headIdx];
			if (rewardIdx >= 0 && rewardIdx < (int)rewards.size())
				heads[headIdx].weight = rewards[rewardIdx].weight;
		}

		return CombineDecomposedCritic(outputValues, heads, _sigmaFloor);
	}
}
