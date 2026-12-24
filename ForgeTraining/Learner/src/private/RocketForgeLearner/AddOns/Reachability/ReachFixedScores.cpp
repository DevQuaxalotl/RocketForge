#include "Reachability.h"

#include <ATen/CPUGeneratorImpl.h>
#include <ATen/core/DistributionsHelper.h>
#include <RLGymCPP/CommonValues.h>

#include <future>
#include <thread>

using namespace RocketForge;
using torch::Tensor;

namespace {
	// Actions sampled for each row a fixed query scores, and the rows a sampled chunk spans.
	constexpr int64_t FIXED_SAMPLES = 16;
	constexpr int64_t FIXED_CHUNK_ROWS = 1024;

	// Canonical attacked-net ball goal in ReachGoals' coordinate scale (x/4096, y/6000, z/2044, vel/6000).
	Tensor AttackedNetGoal(RocketSim::GameMode gameMode, torch::Device device) {
		if (gameMode == RocketSim::GameMode::HOOPS) {
			return torch::tensor(
					   {0.f,
						RLGC::CommonValues::GOAL_Y_OFFSET_HOOPS / 6000.f,
						RLGC::CommonValues::GOAL_HEIGHT_HOOPS / 2044.f,
						0.f,
						0.15f,
						-0.2f},
					   torch::kFloat
			)
				.reshape({1, 6})
				.to(device);
		}

		return torch::tensor(
				   {0.f, RLGC::CommonValues::BACK_WALL_Y / 6000.f, RLGC::CommonValues::GOAL_HEIGHT / 4088.f, 0.f, 0.25f, 0.f},
				   torch::kFloat
		)
			.reshape({1, 6})
			.to(device);
	}

	// https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cpu/MultinomialKernel.cpp
	// The CPU replacement sampler draws one double uniform per action and selects the first FP32 cumulative probability
	// that reaches it. A binary mask has equally spaced probabilities, so a rank lookup avoids searching the whole mask.
	void DrawBinaryActions(const Tensor& masks, Tensor& output, at::Generator& generator) {
		auto* engine = generator.get<at::CPUGeneratorImpl>();
		at::uniform_real_distribution<double> uniform(0, 1);
		std::lock_guard lock(engine->mutex_);
		int64_t* destination = output.data_ptr<int64_t>();
		const auto rows = masks.accessor<uint8_t, 2>();
		std::vector<int64_t> legal;
		legal.reserve(masks.size(1));

		for (int64_t row = 0; row < masks.size(0); ++row) {
			legal.clear();
			for (int64_t action = 0; action < masks.size(1); ++action)
				if (rows[row][action])
					legal.push_back(action);

			TORCH_CHECK(!legal.empty(), "Reachability action mask has no valid action");
			const int64_t count = static_cast<int64_t>(legal.size());

			for (int64_t sample = 0; sample < FIXED_SAMPLES; ++sample) {
				const double u = uniform(engine);
				int64_t rank = static_cast<int64_t>(u * count);

				// At a rounded CDF boundary the FP32 threshold can put the uniform in the neighboring interval.
				if (rank > 0 && u <= static_cast<float>(rank) / count)
					--rank;
				else if (rank + 1 < count && u > static_cast<float>(rank + 1) / count)
					++rank;

				// LibTorch returns column zero for an exact zero draw, even with a leading zero weight.
				*destination++ = u == 0.0 ? 0 : legal[rank];
			}
		}
	}

	// One generator per query preserves its seeded draw order while scoring overlaps later chunks.
	class ActionDraw {
	public:
		ActionDraw(Tensor weights, uint64_t seed, bool pinned) {
			_actions = torch::empty({weights.size(0), FIXED_SAMPLES}, torch::TensorOptions().dtype(torch::kLong).pinned_memory(pinned));

			_drawn.resize((weights.size(0) + FIXED_CHUNK_ROWS - 1) / FIXED_CHUNK_ROWS);
			for (std::promise<void>& drawn : _drawn)
				_ready.push_back(drawn.get_future());

			_thread = std::thread([this, weights = std::move(weights), seed] { Draw(weights, seed); });
		}

		// The draw can't be interrupted, so an early exit waits for it to finish.
		~ActionDraw() { _thread.join(); }

		int64_t Rows() const { return _actions.size(0); }

		// Propagates a failed draw before its storage can be read.
		Tensor Chunk(int64_t chunk) {
			_ready[chunk].get();
			const int64_t begin = chunk * FIXED_CHUNK_ROWS;
			return _actions.slice(0, begin, std::min(begin + FIXED_CHUNK_ROWS, Rows()));
		}

	private:
		void Draw(const Tensor& weights, uint64_t seed) {
			size_t chunk = 0;

			try {
				auto generator = at::detail::createCPUGenerator(seed);
				const bool withReplacement = true;

				// The cumulative valid-action count must be exactly representable in FP32 to match multinomial.
				constexpr int64_t MAX_EXACT_COUNT = int64_t{1} << std::numeric_limits<float>::digits;
				const bool binary = weights.numel() > 0 && weights.scalar_type() == torch::kUInt8 && weights.size(1) <= MAX_EXACT_COUNT &&
					weights.max().item<uint8_t>() <= 1;
				const Tensor probabilities = binary ? weights : weights.to(torch::kFloat);

				for (; chunk < _drawn.size(); ++chunk) {
					const int64_t begin = static_cast<int64_t>(chunk) * FIXED_CHUNK_ROWS;
					const int64_t end = std::min(begin + FIXED_CHUNK_ROWS, Rows());

					const Tensor chunkWeights = probabilities.slice(0, begin, end);
					Tensor output = _actions.slice(0, begin, end);
					if (binary)
						DrawBinaryActions(chunkWeights, output, generator);
					else
						at::multinomial_out(output, chunkWeights, FIXED_SAMPLES, withReplacement, generator);
					_drawn[chunk].set_value();
				}
			} catch (...) {
				for (; chunk < _drawn.size(); ++chunk)
					_drawn[chunk].set_exception(std::current_exception());
			}
		}

		Tensor _actions;
		std::vector<std::promise<void>> _drawn;
		std::vector<std::future<void>> _ready;
		std::thread _thread;
	};
}

Tensor RocketForge::Reachability::FixedScores(
	Model* shared,
	const Tensor& states,
	const Tensor& masks,
	bool scoring,
	uint64_t seed,
	const Tensor& rows
) {
	const FixedQuery query{rows, scoring, seed};
	return FixedScores(shared, states, masks, std::span(&query, 1)).front();
}

std::vector<Tensor> RocketForge::Reachability::FixedScores(
	Model* shared,
	const Tensor& states,
	const Tensor& masks,
	std::span<const FixedQuery> queries
) {
	RG_NO_GRAD;
	const torch::Device device = Find(REACH_PSI_CAR_MODEL_NAME)->device;
	TORCH_CHECK(masks.dim() == 2 && states.size(0) == masks.size(0) && masks.size(1) == _actions, "Reachability mask shape mismatch");

	const auto select = [&](const Tensor& field, const Tensor& rows, int64_t begin, int64_t end) {
		return rows.defined() ? field.index_select(0, rows.slice(0, begin, end)) : field.slice(0, begin, end);
	};

	// Every query's draw starts before any scoring, so the device scores one query's chunks while the host draws the rest.
	std::vector<std::unique_ptr<ActionDraw>> draws;

	for (const FixedQuery& query : queries) {
		const int64_t count = query.rows.defined() ? query.rows.numel() : states.size(0);
		const Tensor weights = select(masks, query.rows, 0, count).cpu();
		draws.push_back(std::make_unique<ActionDraw>(weights, query.seed, device.is_cuda()));
	}

	const Tensor contact = EncodeGoals(*Find(REACH_PSI_CAR_MODEL_NAME), torch::zeros({1, 6}, device));
	std::vector<Tensor> outputs;

	for (size_t i = 0; i < queries.size(); ++i) {
		const FixedQuery& query = queries[i];
		Tensor goals = contact;

		if (query.scoring) {
			const Tensor net = AttackedNetGoal(_gameMode, device);
			goals = torch::cat({contact, EncodeGoals(*Find(REACH_PSI_BALL_MODEL_NAME), net)}, 0);
		}

		// Keep only the reduced scores across chunks so CUDA needs a single host read.
		const int64_t count = draws[i]->Rows();
		Tensor& output = outputs.emplace_back(torch::empty({count, goals.size(0)}, goals.options()));

		for (int64_t begin = 0, chunk = 0; begin < count; begin += FIXED_CHUNK_ROWS, ++chunk) {
			const int64_t end = std::min(begin + FIXED_CHUNK_ROWS, count);
			constexpr bool NON_BLOCKING = true;
			const Tensor actions = draws[i]->Chunk(chunk).to(device, NON_BLOCKING);
			const Tensor obs = select(states, query.rows, begin, end).to(device);
			const Tensor features = Coupled() ? CoupledFeatures(obs, true).policy : (shared ? shared->Forward(obs) : obs);
			const Tensor sa = EncodeActions(features, actions);
			const Tensor scores = torch::matmul(sa, goals.t()).view({end - begin, FIXED_SAMPLES, goals.size(0)}) / REACH_TEMPERATURE;
			output.slice(0, begin, end).copy_(scores.mean(1));
		}
	}

	for (Tensor& output : outputs)
		output = output.cpu();

	return outputs;
}
