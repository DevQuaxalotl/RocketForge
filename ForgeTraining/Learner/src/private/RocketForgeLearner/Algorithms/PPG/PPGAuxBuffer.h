#pragma once

#include <RocketForgeLearner/Training/ExperienceBuffer.h>

namespace RocketForge {
	/** CPU snapshots for one PPG cycle. Only the valid rows of each fixed phase slot occupy memory. */
	class PPGAuxBuffer {
	public:
		struct Rows {
			torch::Tensor states, masks, targets;
		};

		PPGAuxBuffer(int interval, int64_t maxPhaseRows);

		/** Copies the valid rows of data to the CPU as the next phase; throws when they exceed the rollout capacity. */
		void Append(const RocketForge::ExperienceTensors& data);

		/** Returns the rows at indices, which count across all phases in order; the result follows the order of indices. */
		Rows Gather(const torch::Tensor& indices) const;

		bool Full() const { return _phases.size() == _interval; }

		const std::vector<Rows>& Phases() const { return _phases; }

		int64_t Size() const { return _rows; }

		void Clear();

		/** Writes the phases into the folder, or deletes the saved file when there are none. */
		void Save(const std::filesystem::path& folder) const;

		/** Clears the buffer on a bootstrap or when no file was saved; throws when the saved cycle doesn't match this buffer's interval. */
		void Load(const std::filesystem::path& folder, int obsSize, int numActions, bool bootstrap);

	private:
		void Add(Rows rows);
		std::vector<Rows> _phases;
		int _interval;
		int64_t _maxPhaseRows;
		int64_t _rows = 0;
	};
}
