#include <RocketForgeLearner/Training/TrainingGraphComparison.h>

#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeLearner/Rollout/StepJob.h>
#include <RocketForgeLearner/Training/ExperienceBuffer.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>

using namespace RocketForge;

namespace {
	using WeightsByNetwork = std::map<std::string, torch::Tensor>;

	// Where one run ended: its networks, and the metrics of its last update.
	struct TrainedRun {
		WeightsByNetwork weights;
		Report report;
	};

	WeightsByNetwork CopyWeights(const PPOLearner& algorithm) {
		WeightsByNetwork weights;
		for (const Model* model : algorithm.Models())
			weights[model->modelName] = model->CopyParams();

		return weights;
	}

	// The distance between two copies of a network's weights, as a share of how far the reference moved from its start.
	double RelativeDifference(const torch::Tensor& weights, const torch::Tensor& reference, const torch::Tensor& start) {
		const double difference = (weights - reference).norm().item<double>();
		const double moved = (reference - start).norm().item<double>();
		if (difference == 0)
			return 0;

		return moved > 0 ? difference / moved : std::numeric_limits<double>::infinity();
	}

	double RelativeDifference(double value, double reference) {
		const bool same = value == reference || (std::isnan(value) && std::isnan(reference));
		return same ? 0 : std::abs(value - reference) / std::max(std::abs(value), std::abs(reference));
	}

	// Timings differ from run to run, and the debug counters say how graphs were used.
	bool DescribesTheRun(const std::string& metric) {
		return metric.starts_with("Timing/") || metric.starts_with("Debug/") || metric.ends_with(" Time");
	}
}

TrainingGraphComparison RocketForge::Learner::CompareTrainingGraphs(int rollouts, const std::filesystem::path& scratchFolder) {
	RG_ASSERT(rollouts > 0);

	// Each rollout is consumed once per run, which an observer that expects a new one each time must not see.
	_config.runtime.onRolloutConsumed = nullptr;

	// Every run starts from here, observation statistics included, so each one gives the networks the inputs that chose the actions.
	WriteCheckpoint(scratchFolder);
	FreezeObservationStats();
	ApplyScheduledConfigValues();

	OpponentSlots opponents(*this, _recentPfsp.get());
	std::vector<std::unique_ptr<StepJob>> jobs;
	std::vector<CollectedRollout> collected;

	// A step job reuses its storage for the next rollout, so each rollout that stays needs a job of its own.
	for (int rollout = 0; rollout < rollouts; ++rollout) {
		Report report;
		opponents.BeginIteration();
		jobs.push_back(std::make_unique<StepJob>(*this, opponents));
		collected.push_back(jobs.back()->Collect(report));
	}

	TrainingGraphComparison result;
	WeightsByNetwork start;

	const auto train = [&](bool useGraphs) {
		_config.compute.useTrainingGraphs = useGraphs;
		LoadStats(scratchFolder / RUNNING_STATS_FILE_NAME);
		_algorithm->LoadFrom(scratchFolder);
		FreezeObservationStats();
		start = CopyWeights(*_algorithm);

		torch::manual_seed(static_cast<uint64_t>(std::max<int64_t>(_config.randomSeed, 0)));
		ExperienceBuffer experience(_config.randomSeed, torch::kCPU);
		TrainedRun run;

		for (size_t rollout = 0; rollout < collected.size(); ++rollout) {
			Report report;
			RolloutTrajectory unobserved;
			const bool isFirstIteration = _totalTimesteps == 0;
			ApplyScheduledConfigValues();
			ConsumeRollout(collected[rollout], jobs[rollout]->AddOns(), unobserved, experience, report);
			ApplyLearningRates(report);
			_algorithm->Learn(experience, report, isFirstIteration);
			_totalTimesteps += collected[rollout].stepsCollected;

			if (report.Has("Debug/Training Graph Replays"))
				result.replays += static_cast<int64_t>(report["Debug/Training Graph Replays"]);

			report.Finish();
			run.report = std::move(report);
		}

		run.weights = CopyWeights(*_algorithm);
		return run;
	};

	// The first run settles the microbatch size that fits in memory, which changes how every later run splits its batches.
	const bool useGraphs = true;
	train(!useGraphs);
	const TrainedRun reference = train(!useGraphs), repeat = train(!useGraphs), graphs = train(useGraphs);

	for (const auto& [name, weights] : reference.weights)
		result.networks.push_back({
			name,
			RelativeDifference(graphs.weights.at(name), weights, start.at(name)),
			RelativeDifference(repeat.weights.at(name), weights, start.at(name))
		});

	// The report keeps its metrics in no order, so this gives them one.
	const std::map<std::string, double> metrics(reference.report.data.begin(), reference.report.data.end());

	for (const auto& [name, value] : metrics) {
		if (!DescribesTheRun(name) && graphs.report.Has(name) && repeat.report.Has(name))
			result.metrics.push_back(
				{name, RelativeDifference(graphs.report[name], value), RelativeDifference(repeat.report[name], value)}
			);
	}

	return result;
}
