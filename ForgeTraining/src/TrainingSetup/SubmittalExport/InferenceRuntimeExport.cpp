#include "SubmittalExportInternal.h"

#include <sstream>
#include <vector>

namespace fs = std::filesystem;

namespace RocketForgeTraining::SubmittalExportInternal {
	namespace {
		// The inference sources an exported bot builds; RUNTIME_HEADERS holds every header they and the packaged RLBot runner include.
		const std::vector<fs::path> RUNTIME_SOURCES = {
			"private/RocketForgeInference/Agents/Agent.cpp",
			"private/RocketForgeInference/Agents/AgentSetupSnapshot.cpp",
			"private/RocketForgeInference/Agents/RLBotModelRouting.cpp",
			"private/RocketForgeInference/Core/SaveFormat.cpp",
			"private/RocketForgeInference/EntityObs/EntityObs.cpp",
			"private/RocketForgeInference/Inference/CudaCapture.cpp",
			"private/RocketForgeInference/Inference/InferUnit.cpp",
			"private/RocketForgeInference/Inference/ModelManager.cpp",
			"private/RocketForgeInference/Inference/ExclusiveCudaStream.cpp",
			"private/RocketForgeInference/Networks/CriticReadout.cpp",
			"private/RocketForgeInference/Networks/HlGaussCheckpoint.cpp",
			"private/RocketForgeInference/Networks/Model.cpp",
			"private/RocketForgeInference/Networks/NetworkSet.cpp",
			"private/RocketForgeInference/Networks/Encoders/BigPadToken.cpp",
			"private/RocketForgeInference/Networks/Encoders/CustomEncoderConfig.cpp",
			"private/RocketForgeInference/Networks/Encoders/EncoderPlan.cpp",
			"private/RocketForgeInference/Networks/Encoders/EncoderRegistry.cpp",
			"private/RocketForgeInference/Networks/Encoders/EntityEncoder.cpp",
			"private/RocketForgeInference/Networks/Layers/FusedEncoderLayers.cpp",
			"private/RocketForgeInference/Networks/Layers/ModelActivation.cpp",
			"private/RocketForgeInference/Networks/Layers/ProjectionBias.cpp",
			"private/RocketForgeInference/Networks/Layers/SingleQueryAttention.cpp",
			"private/RocketForgeInference/Networks/Layers/TwiceDifferentiableNorm.cpp",
		};

		const std::vector<fs::path> RUNTIME_HEADERS = {
			"private/RocketForgeInference/Inference/PolicySampleKernel.cuh",
			"public/RocketForgeInference/Kernels/CudaModelKernelSupport.h",
			"public/RocketForgeInference/Networks/ModelActivationType.h",
			"public/RocketForgeInference/Networks/CriticValueHeads.h",
			"public/RocketForgeInference/Networks/CriticReadout.h",
			"public/RocketForgeInference/Networks/HlGaussCheckpoint.h",
			"public/RocketForgeInference/Networks/Model.h",
			"public/RocketForgeInference/Networks/ModelConfig.h",
			"public/RocketForgeInference/Networks/ModelNames.h",
			"public/RocketForgeInference/Networks/NetworkSet.h",
			"public/RocketForgeInference/Networks/NetworkSetConfig.h",
			"private/RocketForgeInference/Networks/Encoders/BigPadToken.h",
			"private/RocketForgeInference/Networks/Encoders/EntityEncoder.h",
			"public/RocketForgeInference/Networks/Encoders/CustomEncoderConfig.h",
			"public/RocketForgeInference/Networks/Encoders/Encoder.h",
			"public/RocketForgeInference/Networks/Encoders/EncoderRegistry.h",
			"public/RocketForgeInference/Networks/Encoders/EncoderPlan.h",
			"public/RocketForgeInference/Networks/Layers/FusedEncoderLayers.h",
			"public/RocketForgeInference/Networks/Layers/SingleQueryAttention.h",
			"public/RocketForgeInference/Networks/Layers/LinearInitialization.h",
			"public/RocketForgeInference/Networks/Layers/ModelActivation.h",
			"public/RocketForgeInference/Networks/Layers/ProjectionBias.h",
			"public/RocketForgeInference/Networks/Layers/TwiceDifferentiableNorm.h",
			"public/RocketForgeInference/Agents/Agent.h",
			"public/RocketForgeInference/Agents/AgentComponentRegistry.h",
			"public/RocketForgeInference/Agents/AgentModelConfig.h",
			"public/RocketForgeInference/Agents/AgentRegistry.h",
			"public/RocketForgeInference/Agents/AgentSetupSnapshot.h",
			"public/RocketForgeInference/Agents/RLBotModelRouting.h",
			"public/RocketForgeInference/Agents/BehaviorVersion.h",
			"public/RocketForgeInference/Core/Framework.h",
			"public/RocketForgeInference/Core/FrameworkTorch.h",
			"public/RocketForgeInference/Core/JsonArchive.h",
			"public/RocketForgeInference/Core/NamedRegistry.h",
			"public/RocketForgeInference/Core/SaveFormat.h",
			"public/RocketForgeInference/EntityObs/EntityObs.h",
			"public/RocketForgeInference/EntityObs/EntityObsLayout.h",
			"public/RocketForgeInference/Inference/CudaCapture.h",
			"public/RocketForgeInference/Inference/InferUnit.h",
			"public/RocketForgeInference/Inference/ModelManager.h",
			"public/RocketForgeInference/Inference/ExclusiveCudaStream.h",
			"public/RocketForgeInference/Inference/PolicyProbsFromLogits.h",
		};

		std::string MakeMinimalInferenceCMake(const fs::path& sourcePath) {
			std::istringstream input(ReadTextFile(sourcePath));
			std::ostringstream output;
			std::string line;
			bool skippingTorch = false;

			while (std::getline(input, line)) {
				const std::string trimmed = Trim(line);

				// The source's libtorch lookup runs from its "Allow override" comment up to the C++ version block;
				// the package swaps it for its portable Torch setup.
				if (trimmed.starts_with("# Allow override:")) {
					output << "include(\"${CMAKE_SOURCE_DIR}/cmake/PortableTorch.cmake\")\n"
							  "rocketforge_link_portable_torch(RocketForgeInference)\n\n";
					skippingTorch = true;
				}

				if (trimmed == "# Set C++ version to 20")
					skippingTorch = false;
				if (skippingTorch)
					continue;

				if (trimmed.starts_with("file(GLOB_RECURSE FILES_SRC"))
					continue;

				if (trimmed.starts_with("add_library(RocketForgeInference")) {
					output << "set(FILES_SRC\n";
					for (const fs::path& source : RUNTIME_SOURCES)
						output << "    src/" << source.generic_string() << '\n';
					output << ")\n\n";
				}

				output << line << '\n';
			}

			return output.str();
		}
	}

	void CopyMinimalInference(const fs::path& projectRoot, const fs::path& destinationRoot) {
		const fs::path sourceRoot = projectRoot / "ForgeTraining" / "Learner" / "Inference";
		const fs::path inferenceDestination = destinationRoot / "Learner" / "Inference";
		WriteTextFile(inferenceDestination / "CMakeLists.txt", MakeMinimalInferenceCMake(sourceRoot / "CMakeLists.txt"));

		std::set<fs::path> runtimeFiles(RUNTIME_SOURCES.begin(), RUNTIME_SOURCES.end());
		runtimeFiles.insert(RUNTIME_HEADERS.begin(), RUNTIME_HEADERS.end());
		CopyExplicitFiles(sourceRoot / "src", inferenceDestination / "src", runtimeFiles);

		const fs::path jsonSource = projectRoot / "ForgeTraining" / "ThirdParty" / "nlohmann_json";
		const fs::path jsonDestination = destinationRoot / "ThirdParty" / "nlohmann_json";
		CopyFile(jsonSource / "LICENSE.MIT", jsonDestination / "LICENSE.MIT");
		CopyFile(jsonSource / "nlohmann" / "json.hpp", jsonDestination / "nlohmann" / "json.hpp");
	}
}
