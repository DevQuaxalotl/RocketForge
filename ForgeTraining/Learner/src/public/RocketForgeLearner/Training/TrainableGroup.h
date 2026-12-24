#pragma once

#include <RocketForgeInference/Core/Framework.h>
#include <RocketForgeLearner/Optimizers/CustomOptimizerConfig.h>
#include <RocketForgeLearner/Optimizers/ModelOptimizerSettings.h>

#include <ATen/core/Tensor.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace c10 {
	struct Device;
}

namespace RocketForge {
	class Model;
	class IModelOptimizer;
	struct Report;
}

namespace RocketForge {
	struct GradientClipMetrics {
		at::Tensor norm, appliedScale;
	};

	struct ModelParameter;

	/** Whether an eager step checks its gradients itself, or a caller already checked every group stepping with it. */
	enum class GradientCheck { Check, AlreadyChecked };

	/** Parameters which share one optimizer, learning rate and gradient norm limit. */
	class TrainableGroup {
	public:
		enum class Kind { POLICY, CRITIC, SHARED_HEAD };

		/** An empty saveFileName saves under the group's name. customOptimizer, when set, replaces type and settings. */
		TrainableGroup(
			std::string name,
			std::vector<ModelParameter> parameters,
			RocketForge::ModelOptimType type,
			const RocketForge::ModelOptimizerSettings& settings,
			float gradClipNorm,
			std::filesystem::path saveFileName = {},
			std::optional<CustomOptimizerConfig> customOptimizer = {}
		);

		TrainableGroup(
			RocketForge::Model& model,
			RocketForge::ModelOptimType type,
			const RocketForge::ModelOptimizerSettings& settings,
			float gradClipNorm,
			std::optional<CustomOptimizerConfig> customOptimizer = {}
		);
		~TrainableGroup();
		TrainableGroup(TrainableGroup&&) noexcept;
		TrainableGroup& operator=(TrainableGroup&&) noexcept;

		const std::string& Name() const { return _name; }

		/** The rate last set; for tests, which check how a group's rate is resolved. */
		float LearningRate() const { return _learningRate; }

		/** False after ReleaseOptimizerState; for tests, which check which groups keep optimizer state. */
		bool HasOptimizer() const { return bool(_optimizer); }

		void SetLearningRate(float rate);

		/** Drops the gradient tensors instead of filling them with zeros. */
		void ZeroGradients();

		/**
		 * Measures the gradient norm and the scale that would limit it to maxNorm, which defaults to the group's limit.
		 * Changes no gradient. Returns undefined tensors when no parameter has a gradient.
		 */
		GradientClipMetrics GradientClip(std::optional<float> maxNorm = {}) const;
		void ApplyGradientClip(const GradientClipMetrics& clip);

		/** Measures and applies the clip in one call. Returns the pre-clip norm and the applied scale. */
		GradientClipMetrics ClipGradients(std::optional<float> maxNorm = {});
		void BeginPass(int passIndex);

		/** Supplies the scale when the measurement precedes clipping. */
		void BetweenGraphs(const at::Tensor& clipScale = {});

		/** Whether the active optimizer measures the gradient on this pass. */
		bool NeedsGradientMeasurement() const;

		/** Does nothing unless the optimizer needs the gradient measured, in which case it passes it the clip scale. */
		void PrepareCapturedStep();

		uint64_t OptimizerGeneration() const { return _optimizerGeneration; }

		const std::vector<ModelParameter>& Parameters() const { return _parameters; }

		/** Whether the optimizer can step inside a CUDA graph. False without an optimizer. */
		bool IsCaptureSafe() const;

		/** Replay uses the same gradient bindings and active parameters as capture. */
		void Step();

		/** A device flag, true when every gradient the group holds is finite; undefined when it holds none. */
		at::Tensor GradientsAreFinite() const;

		/**
		 * Steps outside a graph, then releases the gradients. An optimizer that measures gradients sees them already clipped.
		 * Unless a caller already checked them, a nonfinite gradient skips the step, so the weights and optimizer state stay usable.
		 */
		void StepEagerly(GradientCheck check = GradientCheck::Check);

		/** Replaces the optimizer with a fresh one, discarding its state, and advances OptimizerGeneration. */
		void ResetOptimizer();

		/** Frees the optimizer. Stepping or saving throws until ResetOptimizer or a successful Load. */
		void ReleaseOptimizerState();

		/** Adds the optimizer's metrics to the report; does nothing while the optimizer is released. */
		void ReportMetrics(RocketForge::Report& report) const;

		/** Writes the optimizer state into folder. Throws when the optimizer was released. */
		void Save(const std::filesystem::path& folder) const;

		/** Optional incompatible archives start fresh at the configured learning rate. A required archive must restore. */
		bool Load(const std::filesystem::path& folder, const c10::Device& device, bool required = false);

	private:
		RocketForge::IModelOptimizer& ActiveOptimizer() const;
		std::unique_ptr<RocketForge::IModelOptimizer> MakeOptimizer() const;

		std::string _name;
		std::filesystem::path _saveFileName;
		std::vector<ModelParameter> _parameters;
		RocketForge::ModelOptimType _type;
		RocketForge::ModelOptimizerSettings _settings;
		std::optional<CustomOptimizerConfig> _customOptimizer;
		float _gradClipNorm, _learningRate = 0;
		uint64_t _optimizerGeneration = 0;
		std::unique_ptr<RocketForge::IModelOptimizer> _optimizer;
	};

	/** Reads every group's gradient check back in one sync; true when no group holds a gradient. */
	bool AllGradientsAreFinite(const std::vector<TrainableGroup*>& groups);
}
