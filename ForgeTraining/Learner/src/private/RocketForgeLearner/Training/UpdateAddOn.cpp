#include "UpdateAddOn.h"
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnSet.h>
#include <RocketForgeLearner/AddOns/EntropyControl/EntropyController.h>
#include <RocketForgeLearner/AddOns/Fisher/FisherController.h>
#include <RocketForgeLearner/AddOns/Fisher/FisherPenalty.h>
#include <RocketForgeLearner/AddOns/GoalCritic/GoalCritic.h>
#include <RocketForgeLearner/Training/PolicyObjective.h>
#include <RocketForgeLearner/AddOns/Reachability/Reachability.h>
#include <RocketForgeLearner/AddOns/SelfImitation/SelfImitation.h>
#include <RocketForgeLearner/Metrics/PhaseTimer.h>

using namespace RocketForge;
using torch::Tensor;

namespace {
	void StoreCount(Tensor& slot, const Tensor& count) {
		if (slot.defined())
			slot.copy_(count);
		else
			slot = count;
	}

	void AddLoss(Tensor& total, const Tensor& term) {
		if (term.defined())
			total = total.defined() ? total + term : term;
	}

	class EntropyProbe final : public UpdateAddOn {
		PPOLearner& _learner;

	public:
		explicit EntropyProbe(PPOLearner& learner) : _learner(learner) {}

		bool SupportsCapture() const override { return true; }

		void SetEntropyCoefficient(float& value) const override { value = static_cast<float>(_learner.entropyController->Coefficient()); }

		void ObserveShuffle(
			const ExperienceTensors& rollout,
			const std::vector<ExperienceTensors>& batches,
			PolicyUpdateState* recordings,
			Report& report
		) override {
			// Reuse the training shuffle so the shadow probe consumes no additional random draws.
			_learner.entropyController->Observe(rollout, batches, _learner.Networks(), _learner.Config(), report, recordings);
		}
	};

	class FisherUpdate final : public UpdateAddOn {
		PPOLearner& _learner;
		double _coefficient;
		FisherPenalty _penalty;

	public:
		explicit FisherUpdate(PPOLearner& learner) :
				_learner(learner),
				_coefficient(learner.FisherCoefficient()),
				_penalty(learner.Networks(), learner.Config(), _coefficient) {}

		bool SupportsCapture() const override { return true; }

		void ConfigureGraph(PolicyGraphSettings& key, std::vector<TrainableGroup*>&, const ExperienceTensors&) override {
			key.fisher = _penalty.GraphSettings();
		}

		void BeginBatch(const ExperienceTensors& batch, PolicyUpdateState& state, float lossScale) override {
			if (_coefficient > 0) {
				const Tensor states = batch.states.narrow(0, 0, batch.validRows);
				const Tensor actionMasks = batch.actionMasks.narrow(0, 0, batch.validRows);
				_penalty.BackwardBatch(states, actionMasks, lossScale, &state);
			}
		}

		void BeforeClip() override { _penalty.EndBatch(); }

		void FinishUpdate(Report& report, PolicyUpdateState&, bool accepted, bool) override {
			const auto stats = _penalty.ReportMetrics(report, "Debug/Fisher Grad Norm PPO");
			if (accepted && _learner.fisherController)
				_learner.fisherController->Update(stats, report);
		}
	};

	class ImitationUpdate final : public UpdateAddOn {
		PPOLearner& _learner;
		SelfImitation* _imitation;
		bool _fit = false;
		bool _weighted = false;
		bool _fitted = false;

	public:
		ImitationUpdate(PPOLearner& learner, SelfImitation* imitation) : _learner(learner), _imitation(imitation) {}

		bool SupportsCapture() const override { return true; }

		void ConfigureGraph(PolicyGraphSettings& key, std::vector<TrainableGroup*>& groups, const ExperienceTensors& data) override {
			key.silCoefficient = _learner.Config().PPO().useSelfImitation->coefficient;
			const float rate = _learner.CriticLearningRate();

			if (_imitation && rate != 0 && data.scoringReturns.defined()) {
				for (auto& group : _imitation->ScoringGroups()) {
					group.SetLearningRate(rate);
					groups.push_back(&group);
				}
			}
		}

		void BeginPass(int pass) override {
			if (!_imitation)
				return;

			for (TrainableGroup& group : _imitation->ScoringGroups())
				group.BeginPass(pass);
		}

		void BeginBatch(const ExperienceTensors& batch, PolicyUpdateState& state, float) override {
			_fit = _imitation && _learner.CriticLearningRate() != 0 && batch.scoringReturns.defined();
			_weighted = _learner.PolicyLearningRate() != 0 && batch.silWeights.defined();

			if (_weighted) {
				StoreCount(state.silRows, (batch.silWeights * batch.valid).count_nonzero().clamp_min(1));
				if (state.silLoss.defined())
					state.silLoss.zero_();
				else
					state.silLoss = torch::zeros_like(batch.validCount);
			}
		}

		void PolicyLoss(const UpdateSlice& slice, const Tensor&, const Tensor& logProbs, const Tensor&, Tensor& total) override {
			if (_weighted) {
				const Tensor weights = slice.inputs.silWeights.slice(0, slice.start, slice.stop) * slice.valid;
				const float coefficient = _learner.Config().PPO().useSelfImitation->coefficient;
				const Tensor loss = -(logProbs.flatten() * weights).sum() * coefficient / slice.state.silRows;
				total = total + loss;
				slice.state.silLoss.add_(loss.detach());
			}
		}

		bool FitsScoring() const override { return _fit; }

		void ScoringBackward(const ExperienceTensors& data, int64_t start, int64_t stop) override {
			_imitation->TrainScoring(
				_learner.Networks().SharedHead(),
				data.states.slice(0, start, stop),
				data.scoringReturns.slice(0, start, stop),
				data.valid.slice(0, start, stop),
				data.validCount
			);
		}

		void ClipScoringGradients() override {
			for (auto& group : _imitation->ScoringGroups())
				group.ClipGradients();
		}

		void StepScoring(Report& report) override {
			PhaseTimer timer(report, "Timing/Phase Learn SIL Scoring", _learner.Config().compute.syncPhaseTimers, _learner.device);
			_imitation->StepScoring(_learner.CriticLearningRate());
		}

		void FinishBatch(PolicyUpdateState& state) override {
			_fitted |= _fit;
			if (_weighted)
				state.metrics.silLoss.Add(state.silLoss);
		}

		void FinishUpdate(Report& report, PolicyUpdateState& state, bool, bool) override {
			if (_fitted)
				_imitation->FinishScoringUpdate();
			if (!_imitation)
				return;

			report["SIL/Loss"] = state.metrics.silLoss.mean;

			for (const TrainableGroup& group : _imitation->ScoringGroups())
				group.ReportMetrics(report);
		}
	};

	class GuidingUpdate final : public UpdateAddOn {
		NetworkSet& _networks;
		float _strength;

	public:
		GuidingUpdate(NetworkSet& networks, float strength) : _networks(networks), _strength(strength) {}

		bool SupportsCapture() const override { return true; }

		void ConfigureGraph(PolicyGraphSettings& key, std::vector<TrainableGroup*>&, const ExperienceTensors&) override {
			key.guidingStrength = _strength;
		}

		void PolicyLoss(const UpdateSlice& slice, const Tensor& probs, const Tensor&, const Tensor& microDivisor, Tensor& total) override {
			Tensor guiding;
			{
				RG_NO_GRAD;
				guiding = _networks.PolicyProbs(_networks.SharedFeatures(slice.obs), slice.actionMasks);
			}

			const Tensor terms = (guiding - probs).abs().mean(-1);
			slice.state.metrics.guidingLoss.AddMean(ValidMean(terms.detach(), slice.valid, microDivisor), slice.valid.sum());
			total = total + ValidMean(terms, slice.valid, slice.inputs.validCount) * _strength;
		}

		void FinishUpdate(Report& report, PolicyUpdateState& state, bool, bool firstIteration) override {
			if (!firstIteration)
				report["Policy/Guiding Loss"] = state.metrics.guidingLoss.mean;
		}
	};

	class GoalUpdate final : public UpdateAddOn {
		PPOLearner& _learner;
		GoalCritic& _goal;

	public:
		GoalUpdate(PPOLearner& learner, GoalCritic& goal) : _learner(learner), _goal(goal) {}

		bool SupportsCapture() const override { return true; }

		bool NeedsValueFeatures() const override { return true; }

		void BeginBatch(const ExperienceTensors& batch, PolicyUpdateState& state, float) override {
			TORCH_CHECK(batch.goalTargets.defined(), "Goal critic requires one goal target per PPO row");
			StoreCount(state.goalRows, batch.valid.sum().clamp_min(1));
		}

		void ValueLoss(const UpdateSlice& slice, const Tensor& valueFeatures, Tensor& total) override {
			const Tensor& goalFeatures = _learner.Networks().ValueTrunk() ? valueFeatures : slice.obs;
			const Tensor loss = _goal.Loss(slice.inputs, slice.start, slice.stop, goalFeatures, slice.state.goalRows);
			AddLoss(total, loss);

			// The loss is this chunk's error sum over the whole batch's rows,
			// so the metric adds back the sum and counts only the chunk's own rows.
			const Tensor trainedRows = slice.inputs.valid.slice(0, slice.start, slice.stop).sum();
			slice.state.metrics.goalLoss.AddMean(loss.detach() * slice.state.goalRows / trainedRows.clamp_min(1), trainedRows);
		}

		void ClipGradients() override { _goal.Group().ClipGradients(); }

		void FinishUpdate(Report& report, PolicyUpdateState& state, bool, bool) override {
			report["Goal Critic/Loss"] = state.metrics.goalLoss.mean;
		}
	};

	// Sampling happens outside the graph. Each replay reads the staged chunk from fixed-size buffers.
	class ReachUpdate final : public UpdateAddOn {
		PPOLearner& _learner;

		// The rows the first epoch trains on, which advance the coupling's warmup and ramp once the update finishes.
		uint64_t _trainedRows = 0;

		// The batch the clip hooks follow, and whether this update has measured its gradient shares during the detached warmup.
		const ExperienceTensors* _batch = nullptr;
		bool _measured = false;

	public:
		explicit ReachUpdate(PPOLearner& learner) : _learner(learner) {}

		bool SupportsCapture() const override { return true; }

		void ObserveShuffle(const ExperienceTensors&, const std::vector<ExperienceTensors>& batches, PolicyUpdateState*, Report&) override {
			for (const ExperienceTensors& batch : batches)
				_trainedRows += static_cast<uint64_t>(batch.validRows);
		}

		void BeginBatch(const ExperienceTensors& batch, PolicyUpdateState&, float) override {
			_learner.reach->SampleBatch(batch.validRows, batch.chunkRows, batch.states.device());
			_batch = &batch;
		}

		// Once the ramp starts every batch adds its own share; before that, one measurement per update keeps the extra backward cheap.
		void BeforeClip() override {
			if (!_batch || !_learner.reach->Coupled() || (_measured && _learner.reach->CouplingScale() == 0))
				return;

			_learner.reach->AddEncoderGradients(*_batch);
			_measured = true;
		}

		void StageChunk(int64_t chunk) override { _learner.reach->StageChunk(chunk); }

		void AuxiliaryLoss(const UpdateSlice& slice, Tensor& loss) override {
			AddLoss(loss, _learner.reach->Loss(_learner.Networks().SharedHead(), slice.inputs, slice.start, slice.auxiliaryFeatures));
		}

		void ClipGradients() override { _learner.reach->ClipGradients(); }

		void FinishUpdate(Report& report, PolicyUpdateState&, bool accepted, bool) override {
			_learner.reach->FinishUpdate(report, accepted);
			_learner.reach->AddTrainedTimesteps(_trainedRows);
		}
	};

	// Shows a bot's registered add-ons the update through TrainingRows, which is all of the update they can reach.
	class CustomUpdate final : public UpdateAddOn {
		TrainingAddOnSet& _addOns;
		NetworkSet& _networks;
		TrainingPrecision _precision;

		// The microbatch's value features, which the update computes after ReplacementPolicyTerms and before AuxiliaryLoss.
		Tensor _valueFeatures;

	public:
		CustomUpdate(TrainingAddOnSet& addOns, NetworkSet& networks, TrainingPrecision precision) :
				_addOns(addOns),
				_networks(networks),
				_precision(precision) {}

		bool SupportsCapture() const override { return _addOns.CaptureBlocker().empty(); }

		std::string CaptureBlocker() const override { return "training add-on \"" + _addOns.CaptureBlocker() + "\""; }

		bool NeedsValueFeatures() const override { return _addOns.ReadsValueFeatures(); }

		bool NeedsSharedFeatures() const override { return true; }

		void ValueLoss(const UpdateSlice&, const Tensor& valueFeatures, Tensor&) override {
			if (_addOns.ReadsValueFeatures())
				_valueFeatures = valueFeatures;
		}

		void ConfigureGraph(PolicyGraphSettings& key, std::vector<TrainableGroup*>&, const ExperienceTensors&) override {
			key.stageValueTargets = true;
			key.stageEntropyCoefficients = true;
			key.addOnColumns = _addOns.ColumnLayout();
		}

		Tensor ReplacementPolicyTerms(const UpdateSlice& slice) override {
			Tensor terms;
			WithRows(slice, [&](const TrainingRows& rows) {
				terms = _addOns.PolicyLossTerms(rows, slice.inputs.addOnColumns, slice.start, slice.stop);
			});

			return terms;
		}

		void AuxiliaryLoss(const UpdateSlice& slice, Tensor& loss) override {
			WithRows(slice, [&](const TrainingRows& rows) {
				_addOns.AddLosses(rows, slice.inputs.addOnColumns, slice.start, slice.stop, loss);
			});

			// The features belong to this microbatch's graph, which must not outlive its backward.
			_valueFeatures = Tensor();
		}

		void ClipGradients() override { _addOns.ClipGradients(); }

		void FinishUpdate(Report& report, PolicyUpdateState&, bool, bool) override { _addOns.FinishUpdate(report); }

	private:
		// Runs job on the slice's rows in the training precision, which the add-ons' heads run in as the critic does.
		template <typename Job>
		void WithRows(const UpdateSlice& slice, Job&& job) const {
			// TrainingRows holds references, so the row slices need names that outlive it.
			const ExperienceTensors& inputs = slice.inputs;
			const Tensor actions = inputs.actions.slice(0, slice.start, slice.stop);
			const Tensor advantages = inputs.advantages.slice(0, slice.start, slice.stop);
			const Tensor returns = inputs.targetValues.slice(0, slice.start, slice.stop);
			const Tensor rolloutLogProbs = inputs.logProbs.slice(0, slice.start, slice.stop);
			const Tensor entropyScale = slice.state.EntropyScaleRows(inputs, slice.start, slice.stop);

			// Each add-on sees its own columns in place of this empty set.
			const std::map<std::string, Tensor> noColumns;
			const TrainingRows rows{
				.obs = slice.obs,
				.actions = actions,
				.actionMasks = slice.actionMasks,
				.advantages = advantages,
				.returns = returns,
				.valid = slice.valid,
				.validCount = inputs.validCount,
				.features = slice.features,
				.probs = slice.probs,
				.logProbs = slice.logProbs,
				.entropies = slice.entropies,
				.entropyScale = entropyScale,
				.rolloutLogProbs = rolloutLogProbs,
				.valueFeatures = _valueFeatures,
				.columns = noColumns,
				.networks = _networks
			};

			AutocastGuard autocast(
				_precision != TrainingPrecision::FP32,
				_precision == TrainingPrecision::FP16 ? at::kHalf : at::kBFloat16
			);
			job(rows);
		}
	};
}

std::vector<std::unique_ptr<UpdateAddOn>> PPOLearner::MakeUpdateAddOns(bool jointCritic) {
	std::vector<std::unique_ptr<UpdateAddOn>> result;

	if (entropyController)
		result.emplace_back(std::make_unique<EntropyProbe>(*this));
	if (_policyLearningRate != 0 && (_config.policyUpdate.useFisherPenalty || fisherController))
		result.emplace_back(std::make_unique<FisherUpdate>(*this));

	if (jointCritic && _config.PPO().useSelfImitation)
		result.emplace_back(std::make_unique<ImitationUpdate>(*this, _selfImitation.get()));
	if (_policyLearningRate != 0 && _config.policyUpdate.guidingPolicy)
		result.emplace_back(std::make_unique<GuidingUpdate>(_guidingPolicyNetworks, _config.policyUpdate.guidingPolicy->strength));

	if (_goal)
		result.emplace_back(std::make_unique<GoalUpdate>(*this, *_goal));
	if (reach)
		result.emplace_back(std::make_unique<ReachUpdate>(*this));

	// A bot's add-ons come last, which keeps the built-in losses in the order the golden updates record.
	if (_customAddOns)
		result.emplace_back(std::make_unique<CustomUpdate>(*_customAddOns, Networks(), _config.compute.trainingPrecision));

	return result;
}
