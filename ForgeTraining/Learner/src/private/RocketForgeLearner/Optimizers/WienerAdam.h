#pragma once

#include "IModelOptimizer.h"
#include <RocketForgeLearner/Optimizers/ModelOptimizerSettings.h>

#include <c10/core/Stream.h>

#include <deque>
#include <future>
#include <memory>
#include <optional>
#include <span>

namespace RocketForge {
	/** Adam with a lagged, cross-validated estimate of persistent policy-gradient directions. */
	class WienerAdam final : public IModelOptimizer {
	public:
		WienerAdam(std::vector<torch::Tensor> parameters, const ModelOptimizerSettings& settings);

		/** Waits for a refresh still being prepared in the background. */
		~WienerAdam() override;

		void SetLearningRate(float learningRate) override;

		void BeginPass(int passIndex) override { _freshBatch = passIndex == 0; }

		bool NeedsGradientMeasurement() const override { return _freshBatch; }

		/** Feeds the current gradients to the filter statistics on the first pass of a batch, scaled by clipScale when it is defined. */
		void BetweenGraphs(const torch::Tensor& clipScale = {}) override;

		bool IsCaptureSafe() const override { return _deviceRate.defined(); }

		/** Applies the update in a form that a captured graph can replay. The caller measures gradients first through BetweenGraphs. */
		void Step() override;

		/** Measures gradients when due, then applies the update outside graph capture. */
		void StepEagerly() override;

		/** Chooses between the fused CUDA step and LibTorch's operations, which give identical results; tests compare the two. */
		void UseFusedStep(bool enabled) { _fusedStep = enabled; }

		void ReportMetrics(Report& report) const override;
		void Save(const std::filesystem::path& path) override;

		/** Returns true once restored; throws, naming the mismatch, when the archive doesn't fit these parameters or settings. */
		bool Load(const std::filesystem::path& path, const torch::Device& device) override;

	private:
		struct Basis {
			torch::Tensor leftFilter, rightFilter, gain;
			torch::Tensor Filter(const torch::Tensor& direction) const;
		};

		/** Copies that run as one batch. */
		struct Copies {
			std::vector<torch::Tensor> targets, sources;

			/** Copies into the target's storage when it is defined, so a captured graph sees the new value at its original address. */
			void Add(torch::Tensor& target, torch::Tensor source);

			/** Copies every source into its target in one batched call. */
			void Run();
		};

		/** A half's thin SVD directions. The half only changes when it takes a sample, so these are kept until then. */
		struct Directions {
			torch::Tensor left, right, valid;

			/** The half's sample count when these were computed. Zero means none have been. */
			int64_t count = 0;
		};

		/** The statistics a measurement replaces as a whole, so the next can be computed while the current filter is in use. */
		struct Statistics {
			int64_t samples = 0;
			torch::Tensor meanA, meanB, leftNoise, rightNoise, noiseEnergy, variance;
			Directions directionsA, directionsB;
		};

		struct State {
			torch::Tensor firstMoment, secondMoment;
			int64_t steps = 0;
			torch::Tensor filterReady;
			std::deque<torch::Tensor> pending;
			Statistics statistics;
			Basis basisA, basisB;
			torch::Tensor coordinateGain;
		};

		/** One parameter's share of a measurement: the sample it takes, the statistics that result, and the filter they give. */
		struct Refresh {
			size_t index = 0;
			bool matrix = false;

			/** Undefined when a restored checkpoint only needs its filter recomputed. */
			torch::Tensor sample;
			Statistics statistics;

			/** A matrix's new bases. Their gains stay undefined while its filter isn't ready. */
			Basis basisA, basisB;

			/** A vector's new gains, undefined while it warms up. */
			torch::Tensor coordinateGain;
		};

		/** A matrix's noise statistics in FP64, bias-corrected once for the estimates of both halves. */
		struct Noise {
			torch::Tensor left, right, energy;
		};

		void ApplyUpdate(bool replayable);

		/** Updates the active CUDA moments in batches and returns the per-parameter step counts for bias correction. */
		torch::Tensor UpdateDeviceMoments();

		/**
		 * Applies a device-step update with the fused kernels, which give the LibTorch path's exact values with far fewer launches.
		 * Returns false, having changed nothing, when the kernels can't take this step.
		 */
		bool TryFusedUpdate(bool replayable, const torch::Tensor& firstCorrection, const torch::Tensor& secondCorrection);

		void InitializeDeviceState(State& state, const torch::Tensor& parameter) const;
		static double BiasCorrection(double beta, int64_t count);
		static bool IsMatrix(const torch::Tensor& parameter);

		/** The dtype of the lagged gradient samples waiting to enter the statistics. */
		static torch::ScalarType PendingType(bool matrix);

		/**
		 * Queues a gradient behind the lag and returns the sample that leaves the queue, if any.
		 * Without a lag, that is the gradient itself.
		 * scaled means the gradient is already a fresh tensor, so the queue keeps it without a copy.
		 */
		std::optional<torch::Tensor> Release(State& state, torch::Tensor gradient, bool matrix, bool scaled) const;
		Refresh StartRefresh(size_t index, torch::Tensor sample) const;

		/** Takes each refresh's sample into a copy of its statistics and estimates the filters. The live states are left alone. */
		void Prepare(std::span<Refresh> refreshes) const;
		void Incorporate(Statistics& statistics, const torch::Tensor& sample, bool matrix) const;

		/**
		 * Re-estimates the matrix filters and the vector gains.
		 * The matrix halves that changed have their Gram matrices decomposed together on the host.
		 * The vectors are refreshed while those travel.
		 */
		void RefreshFilters(std::span<Refresh* const> matrices, std::span<Refresh* const> vectors) const;
		void RefreshVector(Refresh& refresh) const;

		/** Replaces a state's statistics and filter with a prepared refresh, adding the copies into storage that a captured graph reads. */
		static void Commit(State& state, Refresh& refresh, Copies& copies);
		static void ClearBasis(State& state);

		/**
		 * Prepares the next measurement's refresh on a background stream.
		 * Its samples already wait at the front of the lag queues, so the result is what preparing it then would give.
		 */
		void PrepareNextInBackground();
		Noise CorrectedNoise(const Statistics& statistics) const;

		/**
		 * Weighs a half's directions by the signal the other half's mean confirms in them and the noise the statistics expect.
		 * otherCount is the other half's effective sample count.
		 */
		Basis EstimateBasis(const Directions& half, const torch::Tensor& other, double otherCount, const Noise& noise) const;

		std::vector<torch::Tensor> _parameters;
		std::vector<State> _states;
		WienerConfig _config;
		double _epsilon, _beta, _halfBeta, _momentumCount;
		float _learningRate = 0;
		torch::Tensor _deviceRate, _deviceSteps;
		bool _freshBatch = false;
		bool _fusedStep = true;
		int64_t _measurements = 0;

		/** Set when the parameters are on a device with streams: the side stream for copies to the host. */
		std::optional<c10::Stream> _copyStream;

		/** Set when the parameters are on a device with streams and a lag lets the next refresh start early. */
		std::optional<c10::Stream> _backgroundStream;

		/** The next measurement's refresh. */
		std::future<std::vector<Refresh>> _next;

		/** The thread that prepares refreshes. Declared last, so destruction waits for its task before the members that task reads go. */
		class Worker;
		std::unique_ptr<Worker> _worker;
	};
}
