#pragma once

#include <RocketForgeInference/Networks/Model.h>

#include <RocketForgeLearner/Optimizers/ModelOptimizerSettings.h>

#include <torch/nn/modules/linear.h>
#include <torch/serialize/input-archive.h>
#include <torch/serialize/output-archive.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace RocketForge {

	inline std::vector<torch::Tensor> SelectMuonMatrices(const std::vector<RocketForge::ModelParameter>& parameters) {
		std::vector<torch::Tensor> matrices;
		for (const auto& parameter : parameters)
			if (parameter.role == RocketForge::ParameterRole::Hidden && parameter.tensor.dim() == 2)
				matrices.push_back(parameter.tensor);

		return matrices;
	}

	/**
	 * Momentum SGD whose update for each weight matrix is orthogonalized, so every direction of the update gets a similar step size.
	 * Only meant for 2D hidden weight matrices; ModelOptimType::MUON trains the remaining parameters with AdamW.
	 * Reference: https://kellerjordan.github.io/posts/muon/ (also torch.optim.Muon).
	 */
	class Muon {
	public:
		/**
		 * RMS of a typical AdamW update; Muon's orthogonalized step is rescaled to it so Adam-range learning rates carry over.
		 * From "Muon is Scalable for LLM Training" (Liu et al., 2025), as in torch.optim.Muon's match_rms_adamw.
		 */
		static constexpr float ADAMW_UPDATE_RMS = 0.2f;

		Muon(std::vector<torch::Tensor> matrices, MuonConfig config) : _matrices(std::move(matrices)), _config(config) {
			if (!_matrices.empty() && _matrices.front().is_cuda())
				_deviceRate = torch::zeros({}, _matrices.front().options().dtype(torch::kDouble));
			for (const torch::Tensor& matrix : _matrices)
				_momentumBuffers.push_back(torch::zeros_like(matrix, torch::MemoryFormat::Contiguous));
		}

		void SetLearningRate(float learningRate) {
			_learningRate = learningRate;
			if (_deviceRate.defined())
				_deviceRate.fill_(learningRate);
		}

		/**
		 * On CUDA the bound gradient tensors stay in place across updates, so a captured graph can replay them.
		 * On CPU each matrix's gradient is released after its step.
		 */
		void Step() {
			RG_NO_GRAD;

			for (size_t i = 0; i < _matrices.size(); i++) {
				torch::Tensor& matrix = _matrices[i];
				const torch::Tensor gradient = matrix.grad();
				if (!gradient.defined())
					continue;

				torch::Tensor& momentum = _momentumBuffers[i];
				momentum.lerp_(gradient, 1 - _config.momentum);
				const torch::Tensor update = _config.nesterov ? gradient.lerp(momentum, _config.momentum) : momentum;

				// An orthogonalized update has RMS 1/sqrt(max dimension), so this brings it to ADAMW_UPDATE_RMS.
				const float maxDimension = static_cast<float>(std::max(matrix.size(0), matrix.size(1)));
				const auto direction = Orthogonalize(update, _config.newtonSchulzSteps).to(matrix.dtype());

				if (_deviceRate.defined()) {
					if (_config.weightDecay)
						matrix.mul_(1 - _deviceRate * _config.weightDecay);
					matrix.sub_(direction * (_deviceRate * ADAMW_UPDATE_RMS * std::sqrt(maxDimension)));
				} else {
					if (_config.weightDecay)
						matrix.mul_(1 - _learningRate * _config.weightDecay);
					matrix.sub_(direction, _learningRate * ADAMW_UPDATE_RMS * std::sqrt(maxDimension));
					matrix.mutable_grad().reset();
				}
			}
		}

		void Save(torch::serialize::OutputArchive& archive) const {
			archive.write("matrix_count", torch::tensor(static_cast<int64_t>(_momentumBuffers.size())));
			for (size_t i = 0; i < _momentumBuffers.size(); i++)
				archive.write(MomentumKey(i), _momentumBuffers[i]);
		}

		/** Returns false, leaving the state untouched, when the archive's momentum buffers don't match the matrices. */
		bool Load(torch::serialize::InputArchive& archive) {
			torch::Tensor matrixCount;
			const auto expectedCount = static_cast<int64_t>(_momentumBuffers.size());
			if (!archive.try_read("matrix_count", matrixCount) || matrixCount.item<int64_t>() != expectedCount)
				return false;

			std::vector<torch::Tensor> loadedBuffers(expectedCount);

			for (size_t i = 0; i < loadedBuffers.size(); i++) {
				if (!archive.try_read(MomentumKey(i), loadedBuffers[i]) || !loadedBuffers[i].sizes().equals(_momentumBuffers[i].sizes()))
					return false;
			}

			RG_NO_GRAD;
			for (size_t i = 0; i < loadedBuffers.size(); i++)
				_momentumBuffers[i].copy_(loadedBuffers[i]);

			return true;
		}

		/** Approximates the nearest semi-orthogonal matrix by quintic Newton-Schulz iteration. */
		static torch::Tensor Orthogonalize(const torch::Tensor& matrix, int steps) {
			RG_NO_GRAD;

			// Coefficients of the quintic X ← a·X + b·(X Xᵀ)X + c·(X Xᵀ)²X, tuned to push every singular value toward 1 quickly.
			constexpr float A = 3.4445f;
			constexpr float B = -4.7750f;
			constexpr float C = 2.0315f;

			// Iterating on the wide orientation keeps X Xᵀ the smaller of the two Gram matrices.
			const bool transposed = matrix.size(0) > matrix.size(1);
			torch::Tensor x = transposed ? matrix.t().to(torch::kFloat) : matrix.to(torch::kFloat);
			x = x / torch::clamp_min(x.norm(), 1e-7);

			for (int step = 0; step < steps; step++) {
				const torch::Tensor gram = x.mm(x.t());
				const torch::Tensor polynomial = B * gram + C * gram.mm(gram);
				x = A * x + polynomial.mm(x);
			}

			return transposed ? x.t() : x;
		}

	private:
		static std::string MomentumKey(size_t index) {
			return "momentum/" + std::to_string(index);
		}

		std::vector<torch::Tensor> _matrices;
		std::vector<torch::Tensor> _momentumBuffers;
		MuonConfig _config;
		float _learningRate = 0;
		torch::Tensor _deviceRate;
	};
}
