#pragma once
#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include "ReachGate.h"
#include <RocketForgeLearner/AddOns/Reachability/ReachabilityConfig.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeLearner/Training/TrainableGroup.h>
#include <RocketForgeInference/Networks/Model.h>
#include <RocketSim/GameMode.h>

#include <span>

namespace RocketForge {
	class TrainableNetworks;
}

namespace RocketForge {
	/** Shared by the contrastive logits and the corresponding diagnostic scores. */
	inline constexpr float REACH_TEMPERATURE = 0.02f;

	struct ReachTrainingState {
		uint64_t seed = 0, segments = 0, batches = 0;
		bool enabled = true, carStateHead = false;

		/** True when the saved action encoders read the policy's and critic's hidden layers. */
		bool encoderCoupling = false;

		/** Timesteps trained with the current action encoders; the encoder coupling's warmup and ramp count them. */
		uint64_t trainedTimesteps = 0;

		ReachGateState gate;
		void Serialize(JsonArchive& ar);
	};

	/** Owns the encoders for sampled actions and six-dimensional goals. */
	class Reachability {
	public:
		Reachability(
			const ReachabilityConfig& config,
			RocketForge::TrainableNetworks& training,
			int featureSize,
			int actions,
			torch::Device device,
			const ModelOptimizerSettings& optimizer,
			RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR
		);

		Reachability(const Reachability&) = delete;
		Reachability& operator=(const Reachability&) = delete;
		std::vector<Model*> Models() const;

		/** Returns the head model with this name, or null. */
		Model* Find(std::string_view name) const;

		void ClipGradients();
		void SetLearningRate(float learningRate);
		ReachTrainingState state;

		/**
		 * Returns a flat batch of unit embeddings for one action per feature row or a row of sampled actions per feature row.
		 * Null phi uses the action encoder the fixed-goal scores read.
		 */
		torch::Tensor EncodeActions(const torch::Tensor& features, const torch::Tensor& actions, Model* phi = nullptr);

		/** True when the action encoders read the policy's and critic's hidden layers. */
		bool Coupled() const { return _config.encoderCoupling.has_value(); }

		/** How far the coupled gradient share has ramped in, from zero to one; zero when the networks aren't coupled. */
		double CouplingScale() const { return Coupled() ? _config.encoderCoupling->Scale(state.trainedTimesteps) : 0; }

		/** Counts timesteps trained with the current action encoders, which advance the coupling's warmup and ramp. */
		void AddTrainedTimesteps(uint64_t timesteps) { state.trainedTimesteps += timesteps; }

		/**
		 * For a coupled batch whose microbatches have all run, differentiates the reachability loss again over the batch's
		 * sampled rows through the policy's and the critic's trunks, and adds that gradient to each trunk
		 * scaled to the ramped share of the trunk's existing gradient. Before the ramp starts it only measures.
		 * Call it eagerly, after unscaling and before clipping.
		 */
		void AddEncoderGradients(const ExperienceTensors& batch);

		/** Returns unit-length embeddings of goals through head. */
		torch::Tensor EncodeGoals(Model& head, const torch::Tensor& goals);

		/**
		 * Draws the rows each chunk of an optimizer batch trains on, from the seeded sampler, and copies them to the device once.
		 * Call it before the batch's first StageChunk, outside any CUDA graph recording.
		 */
		void SampleBatch(int64_t validRows, int64_t chunkRows, const torch::Device& device);

		/** Moves one chunk's sampled rows into the fixed buffer Loss reads, so a recorded loss sees each replay's rows. */
		void StageChunk(int64_t chunk);

		/**
		 * The loss on the staged chunk's sampled rows, whose indices start at `start` in `batch`.
		 * Every shape is fixed by the chunk size: rows that don't train are masked, so a CUDA graph can record it.
		 * A chunk with fewer than two training rows contributes zero loss and gradients.
		 * Coupled, it reads the policy's and critic's hidden layers detached, and ignores shared and sharedFeatures;
		 * AddEncoderGradients adds the networks' part.
		 */
		torch::Tensor Loss(Model* shared, const ExperienceTensors& batch, int64_t start, const torch::Tensor& sharedFeatures = {});

		/** The rows one set of fixed-query scores covers, whether it adds the attacked net, and the seed of its action draw. */
		struct FixedQuery {
			/** Maps learner rows to physical observations and masks. An undefined tensor selects all rows. */
			torch::Tensor rows;
			bool scoring = false;
			uint64_t seed = 0;
		};

		/**
		 * CPU float scores for contact and, when scoring, the attacked net, averaged over actions sampled from each row's mask.
		 * A seed always samples the same actions.
		 */
		torch::Tensor FixedScores(
			Model* shared,
			const torch::Tensor& states,
			const torch::Tensor& masks,
			bool scoring,
			uint64_t seed,
			const torch::Tensor& rows = {}
		);

		/** Scores each query as the single-query overload would. The queries' actions are drawn on host threads together. */
		std::vector<torch::Tensor> FixedScores(
			Model* shared,
			const torch::Tensor& states,
			const torch::Tensor& masks,
			std::span<const FixedQuery> queries
		);

		/**
		 * Writes the metrics accumulated by Loss into report, then clears them.
		 * Sets state.gate.lastAccuracy to -1 when there is no ball accuracy to report or acceptGateSample is false.
		 */
		void FinishUpdate(Report& report, bool acceptGateSample = true);

		/**
		 * Restores state from folder and removes from load every head whose weights must start fresh, resetting that head in place.
		 * Throws when the saved state or evidence is invalid, or a head the state expects has no file.
		 */
		void PrepareLoad(std::vector<Model*>& load, const std::filesystem::path& folder);

		/** Writes only the training state file, not the head weights. Throws when the write fails. */
		void Save(const std::filesystem::path& folder);

		static constexpr const char* STATE_FILE = "REACH_STATE.json";

	private:
		struct Head {
			std::unique_ptr<Model> model;
			RocketForge::TrainableGroup group;
		};

		/** The coupled action encoders' inputs: the policy's and the critic's middle hidden layers. */
		struct EncoderFeatures {
			torch::Tensor policy, critic;
		};

		struct ChunkLoss {
			torch::Tensor loss, measures;
		};

		/** Both networks' middle hidden layers for obs, detached or passing gradient back into the networks. */
		EncoderFeatures CoupledFeatures(const torch::Tensor& obs, bool detached);

		/** The policy's and critic's trunk parameters that coupled features pass gradient to. */
		std::vector<torch::Tensor> PolicyTrunkParameters() const;
		std::vector<torch::Tensor> CriticTrunkParameters() const;

		ChunkLoss StagedChunkLoss(
			Model* shared,
			const ExperienceTensors& batch,
			int64_t start,
			const torch::Tensor& sharedFeatures,
			bool detachedFeatures
		);

		std::map<std::string, Head, std::less<>> _heads;
		ReachabilityConfig _config;
		int _actions;
		RocketSim::GameMode _gameMode;
		RocketForge::TrainableNetworks& _training;

		// Head depths that put each coupled network's trunk at its middle hidden layer, as the goal critic splits the critic.
		int _policyHeadDepth = 0, _criticHeadDepth = 0;

		// Summed gradient-share measurements of the current update, read once in FinishUpdate.
		torch::Tensor _shareSums;

		// Recordings outlive each update, so the staged rows and metric sums keep their storage from one update to the next.
		torch::Tensor _batchSamples, _stagedSamples, _metrics;
	};
}
