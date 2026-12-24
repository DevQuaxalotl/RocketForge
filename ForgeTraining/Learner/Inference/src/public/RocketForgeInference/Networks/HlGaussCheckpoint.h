#pragma once
#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketForgeInference/Core/Framework.h>

namespace RocketForge {
	struct HlGaussCheckpoint {
		int schemaVersion = 1;
		int bins = 0;
		float support = 0, sigmaRatio = 0;
		int64_t passes = 0;
		bool live = false;

		void Serialize(JsonArchive& ar);

		/** Whether the bins evenly spaced over [-support, support] and their smoothing width are usable, normal floats. */
		static bool IsValidHistogram(int64_t bins, float support, float sigmaRatio);

		/** Empty for scalar checkpoints. Throws for partial or contradictory histogram checkpoints. */
		static std::optional<HlGaussCheckpoint> Read(const std::filesystem::path& folder);

		/** A standalone weights save must preserve the layout declared by a full checkpoint. */
		static void CheckDeclaration(const std::filesystem::path& folder, bool enabled);

		/** Mark a multi-file save before modifying its weights or metadata. */
		static bool BeginWrite(const std::filesystem::path& folder, bool enabled);

		/** Clears the write marker, and removes the HL-Gauss files that the finished save doesn't include. */
		static void FinishWrite(const std::filesystem::path& folder, bool enabled, bool optimizer);
	};
}
