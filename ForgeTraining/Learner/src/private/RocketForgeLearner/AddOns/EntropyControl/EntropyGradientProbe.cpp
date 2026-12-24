#include "EntropyGradientProbe.h"
#include <RocketForgeLearner/Training/PolicyUpdateState.h>
#include <RocketForgeLearner/Training/PolicyObjective.h>
#include <RocketForgeLearner/Training/PerModeEntropy.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <torch/autograd.h>
#include <algorithm>
#include <bit>
#include <cmath>

namespace RocketForge {
	namespace {
		// Round relative to the group itself: even a large PPO microbatch pads a small probe by at most one eighth.
		constexpr int64_t BUCKET_DIVISOR = 8;

		struct ProbeContext {
			const RocketForge::NetworkSet& networks;
			int depth;
			const std::vector<torch::Tensor>& parameters;
			const std::vector<torch::Tensor>& trainable;
			const RocketForge::LearnerConfig& config;
			bool autocast, halfTrunk;
		};

		struct RowGradients {
			/** meanEntropies holds the training-normalized, share-of-maximum and all-actions mean entropies. */
			torch::Tensor policy, entropy, meanEntropies;
		};

		/** Per-row entropy on the two scales the gates and logs compare, from the same probabilities training uses. */
		torch::Tensor GateEntropies(const torch::Tensor& probs, const torch::Tensor& masks) {
			torch::NoGradGuard noGrad;
			const torch::Tensor raw = -((probs + ENTROPY_PROBABILITY_EPSILON).log() * probs).sum(-1);

			// The same clamp as masked training entropy, so the share matches it exactly when Mask Entropy is on.
			const torch::Tensor validActions = masks.to(torch::kFloat32).sum(-1).clamp_min(MIN_ENTROPY_NORMALIZING_ACTIONS);
			const torch::Tensor shareOfMax = raw / validActions.log();
			const double allActionsLog = std::log(static_cast<double>(std::max(MIN_ENTROPY_NORMALIZING_ACTIONS, probs.size(-1))));
			return torch::stack({shareOfMax, raw / allActionsLog}, -1);
		}

		torch::Tensor HeadGradient(const torch::Tensor& loss, const ProbeContext& probe, bool retainGraph) {
			auto grads = torch::autograd::grad({loss}, probe.trainable, {}, retainGraph);

			// Keep the window's parameter coordinates stable when part of the head is frozen.
			if (probe.parameters.size() != probe.trainable.size()) {
				std::vector<torch::Tensor> full;
				size_t active = 0;
				for (const auto& parameter : probe.parameters)
					full.push_back(parameter.requires_grad() ? grads[active++] : torch::zeros_like(parameter));
				grads = std::move(full);
			}

			for (auto& grad : grads)
				grad = grad.detach().flatten().to(torch::kFloat32);

			return torch::cat(grads);
		}

		RowGradients MeasureRows(
			const ProbeContext& probe,
			const EntropyProbeRows& rows,
			const torch::Tensor& valid = {},
			const torch::Tensor& rowCount = {}
		) {
			const RocketForge::LearnerConfig& config = probe.config;
			const NetworkInferenceSettings& inference = config.networks.inference;
			torch::Tensor probs;
			{
				// The controller measures unscaled gradients, including very small entropy derivatives.
				AutocastGuard guard(probe.autocast);
				torch::Tensor trunk;
				{
					// FP16 training runs the same forward in half precision; the trunk is never differentiated here.
					AutocastGuard trunkPrecision(probe.halfTrunk, at::kHalf);
					torch::NoGradGuard detachedPrefix;
					trunk = probe.networks.PolicyTrunk(probe.networks.SharedFeatures(rows.states), probe.depth);
				}

				if (probe.halfTrunk)
					trunk = trunk.to(torch::kFloat32);

				const torch::Tensor logits = probe.networks.PolicyHead(std::move(trunk), probe.depth);
				probs =
					PolicyProbsFromLogits(logits, rows.masks, inference.temperature, inference.minActionProbability).to(torch::kFloat32);
			}

			const PolicyActionEvaluation actions = EvaluatePolicyActions(probs, rows.actions, rows.masks, config.policyUpdate.maskEntropy);
			const torch::Tensor ratio = (actions.logProbs - rows.logProbs).exp();
			const torch::Tensor terms = PolicyLossTerms(
				actions.logProbs,
				ratio,
				rows.advantages,
				config.policyUpdate.policyObjective,
				config.policyUpdate.clipRange
			);

			const double paddingTerm = 0;
			const torch::Tensor loss = valid.defined() ? torch::where(valid, terms, paddingTerm).sum() / rowCount : terms.mean();
			const torch::Tensor meanEntropy =
				valid.defined() ? torch::where(valid, actions.entropy, paddingTerm).sum() / rowCount : actions.entropy.mean();

			const torch::Tensor gate = GateEntropies(probs, rows.masks);
			const torch::Tensor meanGate =
				valid.defined() ? torch::where(valid.unsqueeze(-1), gate, paddingTerm).sum(0) / rowCount : gate.mean(0);

			const bool retainGraph = true;
			torch::Tensor policyGradient = HeadGradient(loss, probe, retainGraph);
			torch::Tensor entropyGradient = HeadGradient(meanEntropy, probe, !retainGraph);
			return {std::move(policyGradient), std::move(entropyGradient), torch::cat({meanEntropy.detach().reshape({1}), meanGate})};
		}

		void GatherRows(EntropyProbeRows& target, const EntropyProbeRows& source, const torch::Tensor& indices) {
			torch::NoGradGuard noGrad;
			const auto gather = [&](torch::Tensor& out, const torch::Tensor& input) {
				if (out.defined())
					torch::index_select_out(out, input, 0, indices);
				else
					out = input.index_select(0, indices);
			};

			gather(target.states, source.states);
			gather(target.masks, source.masks);
			gather(target.actions, source.actions);
			gather(target.logProbs, source.logProbs);
			gather(target.advantages, source.advantages);
		}

		RowGradients MeasureChunk(
			const ProbeContext& probe,
			const EntropyProbeRows& source,
			torch::Tensor indices,
			int64_t limit,
			PolicyUpdateState* recordings
		) {
			const int64_t rows = indices.numel();
			const int64_t step = std::max<int64_t>(1, std::bit_floor(static_cast<uint64_t>(rows)) / BUCKET_DIVISOR);
			const int64_t padded = rows + std::min(limit - rows, (step - rows % step) % step);
			EntropyChunkBuffers* chunk = recordings ? recordings->EntropyChunkFor(padded) : nullptr;

			// PPO stages its first chunk after the probe, so an input type can change before the old recordings are reset.
			if (chunk && chunk->inputs.states.defined()) {
				const auto compatible = [&](const torch::Tensor& slot, const torch::Tensor& input) {
					return slot.scalar_type() == input.scalar_type() && slot.sizes().slice(1) == input.sizes().slice(1);
				};
				const auto& inputs = chunk->inputs;
				if (!compatible(inputs.states, source.states) || !compatible(inputs.masks, source.masks) ||
					!compatible(inputs.actions, source.actions) || !compatible(inputs.logProbs, source.logProbs) ||
					!compatible(inputs.advantages, source.advantages))
					chunk = nullptr;
			}

			if (!chunk) {
				EntropyProbeRows inputs;
				GatherRows(inputs, source, indices);
				return MeasureRows(probe, inputs);
			}

			// A zero upstream gradient still multiplies local derivatives. Never leave a rejected sample's NaNs in padding.
			if (rows < padded)
				indices = torch::cat({indices, indices.narrow(0, 0, 1).expand({padded - rows})});

			GatherRows(chunk->inputs, source, indices);

			if (!chunk->rowCount.defined()) {
				chunk->rowNumbers = torch::arange(padded, indices.options());
				chunk->rowCount = torch::empty({}, indices.options());
			}

			chunk->rowCount.fill_(rows);
			recordings->RunEntropyChunk(padded, [&] {
				const RowGradients gradients = MeasureRows(probe, chunk->inputs, chunk->rowNumbers < chunk->rowCount, chunk->rowCount);
				chunk->policyGradient = gradients.policy;
				chunk->entropyGradient = gradients.entropy;
				chunk->meanEntropies = gradients.meanEntropies;
			});

			// The caller accumulates these outputs before the next replay shares their storage.
			return {chunk->policyGradient, chunk->entropyGradient, chunk->meanEntropies};
		}
	}

	EntropyGradientSample MeasureEntropyGradients(
		const ExperienceTensors& rollout,
		const std::vector<ExperienceTensors>& batches,
		RocketForge::NetworkSet& models,
		const RocketForge::LearnerConfig& config,
		int arenaGroups,
		RocketForge::PolicyUpdateState* recordings,
		int players
	) {
		if (batches.empty())
			return {};

		const int depth = std::min(2, models.Policy().DenseLayerCount());
		const auto parameters = models.PolicyHeadParameters(depth);

		int64_t width = 0;
		std::vector<torch::Tensor> trainable;

		for (const auto& parameter : parameters) {
			width += parameter.numel();
			if (parameter.requires_grad())
				trainable.push_back(parameter);
		}

		if (trainable.empty())
			return {};

		auto options = rollout.states.options().dtype(torch::kFloat32);
		torch::Tensor sums = torch::zeros({arenaGroups, 2 * width + 1}, options);
		torch::Tensor entropySums = torch::zeros({3}, options);

		const bool autocast = config.compute.trainingPrecision == TrainingPrecision::BF16 && sums.is_cuda();
		const bool halfTrunk = config.compute.trainingPrecision == TrainingPrecision::FP16 && sums.is_cuda();
		const ProbeContext probe{models, depth, parameters, trainable, config, autocast, halfTrunk};

		// The probe observes one set of weights for the entire shuffle.
		// Group rollout rows across optimizer batches after each batch has normalized its own advantages.
		std::vector<torch::Tensor> selected, normalized;
		int64_t limit = config.rollout.microBatchSize == 0 ? config.rollout.batchSize : config.rollout.microBatchSize;

		for (const auto& batch : batches) {
			selected.push_back(batch.sourceRows.narrow(0, 0, batch.validRows));
			if (config.policyUpdate.normalizeAdvantages)
				normalized.push_back(batch.advantages.flatten().narrow(0, 0, batch.validRows));
			if (batch.chunkRows > 0)
				limit = std::min(limit, batch.chunkRows);
		}

		TORCH_CHECK(limit > 0, "Entropy measurements require a positive batch size");
		const auto join = [](const std::vector<torch::Tensor>& parts) { return parts.size() == 1 ? parts.front() : torch::cat(parts); };
		auto selectedRows = join(selected);
		if (selectedRows.numel() == 0)
			return {};

		auto advantages = rollout.advantages.flatten();

		if (!normalized.empty()) {
			advantages = torch::empty({advantages.numel()}, normalized.front().options());
			advantages.index_copy_(0, selectedRows, join(normalized));
		}

		// Each team size keeps the advantages its batches normalized together with the other team sizes, as PPO trains on them.
		// Uneven matchups are measured with the mode whose coefficient they train with (see EntropyModePlayers).
		if (players != 0) {
			TORCH_CHECK(rollout.playerCounts.defined(), "Measuring one team size requires each row's player count");
			const torch::Tensor modes = EntropyModePlayerCounts(rollout.playerCounts.index_select(0, selectedRows));
			selectedRows = selectedRows.masked_select(modes == players);
		}

		const int64_t rows = selectedRows.numel();
		if (rows == 0)
			return {};

		const EntropyProbeRows
			source{rollout.states, rollout.actionMasks, rollout.actions.flatten(), rollout.logProbs.flatten(), advantages};
		const auto ids = rollout.arenaIndices.index_select(0, selectedRows).remainder(arenaGroups);
		auto [sorted, order] = ids.sort();
		const auto groupRows = selectedRows.index_select(0, order);
		const auto offsets = torch::searchsorted(sorted, torch::arange(arenaGroups + 1, ids.options()));
		const auto boundaries = TENSOR_TO_VEC<int64_t>(offsets);
		sums.select(1, 2 * width).copy_(offsets.diff());

		for (int group = 0; group < arenaGroups; ++group) {
			for (int64_t start = boundaries[group]; start < boundaries[group + 1]; start += limit) {
				const int64_t count = std::min(limit, boundaries[group + 1] - start);
				const RowGradients gradients = MeasureChunk(probe, source, groupRows.narrow(0, start, count), limit, recordings);
				sums[group].narrow(0, 0, width).add_(gradients.policy, count);
				sums[group].narrow(0, width, width).add_(gradients.entropy, count);
				entropySums.add_(gradients.meanEntropies, count);
			}
		}

		// Transfer the entropies and the finiteness check together so the training thread waits for the GPU only once.
		const torch::Tensor checks = torch::cat({entropySums, sums.isfinite().all().to(torch::kFloat32).reshape({1})}).cpu();
		const float* values = checks.data_ptr<float>();
		if (!std::all_of(values, values + 3, [](float x) { return std::isfinite(x); }) || !values[3])
			return {};

		const auto mean = [&](int index) { return static_cast<double>(values[index]) / rows; };
		return {std::move(sums), rows, mean(0), mean(1), mean(2)};
	}

	EntropyGradientEstimate EstimatePooledEntropyGradients(const torch::Tensor& sums) {
		const int64_t width = (sums.size(1) - 1) / 2;
		const int groups = static_cast<int>(sums.size(0));
		auto counts = sums.select(1, 2 * width).unsqueeze(1);
		if (counts.min().item<float>() <= 0) return {};

		auto means = sums.narrow(1, 0, 2 * width) / counts;
		auto vectors = torch::cat({means.narrow(1, 0, width), means.narrow(1, width, width)}).to(torch::kFloat64);
		auto products = vectors.mm(vectors.t()).cpu().contiguous();
		const double* data = products.data_ptr<double>();
		EntropyGradientGram gram{groups};
		for (int i = 0; i < groups; ++i) {
			for (int j = 0; j < groups; ++j) {
				gram.policy.push_back(data[i * (2 * groups) + j]);
				gram.cross.push_back(data[i * (2 * groups) + groups + j]);
				gram.entropy.push_back(data[(i + groups) * (2 * groups) + groups + j]);
			}
		}

		return EstimateEntropyGradients(gram);
	}
}
