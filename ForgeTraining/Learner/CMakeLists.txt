cmake_minimum_required (VERSION 3.10)

project(RocketForgeLearner)

# Add all headers and code files
file(GLOB_RECURSE FILES_SRC "src/*.cpp" "src/*.h" "src/*.hpp")

add_library(RocketForgeLearner STATIC ${FILES_SRC})

target_include_directories(RocketForgeLearner PUBLIC "src/public")
target_include_directories(RocketForgeLearner PRIVATE "src/private")

# Set C++ version to 20
set_target_properties(RocketForgeLearner PROPERTIES LINKER_LANGUAGE CXX)
set_target_properties(RocketForgeLearner PROPERTIES CXX_STANDARD 20)

# Include the inference library
add_subdirectory(Inference)
target_link_libraries(RocketForgeLearner PUBLIC RocketForgeInference)

rocketforge_add_cuda_kernels(ForgeCudaLearnerKernels
    src/private/RocketForgeLearner/Optimizers/DeviceAdamUpdate.cu
    src/private/RocketForgeLearner/Optimizers/WienerAdamStep.cu
    src/private/RocketForgeLearner/Rollout/DeviceByteCopy.cu
    src/private/RocketForgeLearner/Rollout/StepGate.cu)
if(TARGET ForgeCudaLearnerKernels)
    target_sources(RocketForgeLearner PRIVATE $<TARGET_OBJECTS:ForgeCudaLearnerKernels>)
endif()

# Include JSON
target_include_directories(RocketForgeLearner PUBLIC "${PROJECT_SOURCE_DIR}/../ThirdParty/nlohmann_json")

# Trainer applications share the build output directory with the static archive.
if(MSVC AND ROCKETFORGE_INFERENCE_TORCH_RUNTIME_DLLS)
    add_custom_command(TARGET RocketForgeLearner POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ROCKETFORGE_INFERENCE_TORCH_RUNTIME_DLLS} $<TARGET_FILE_DIR:RocketForgeLearner>
        COMMAND_EXPAND_LISTS VERBATIM)
endif()