cmake_minimum_required (VERSION 3.10)

project(RocketForgeInference)

# Add all headers and code files
file(GLOB_RECURSE FILES_SRC "src/*.cpp" "src/*.h")

add_library(RocketForgeInference STATIC ${FILES_SRC})
target_compile_definitions(RocketForgeInference PRIVATE PROJECT_ROOT="${CMAKE_SOURCE_DIR}")
target_include_directories(RocketForgeInference PUBLIC
    "src/public/"
    "../../ThirdParty/nlohmann_json")
target_include_directories(RocketForgeInference PRIVATE "src/private/")

# Allow override: -DLIBTORCH_ROOT="C:/path/to/libtorch"
if(NOT DEFINED LIBTORCH_ROOT)
    if(WIN32)
        set(
            LIBTORCH_ROOT
            "$ENV{LOCALAPPDATA}/libtorch"
            CACHE PATH
            "Root directory of the libtorch distribution")
    else()
        set(
            LIBTORCH_ROOT
            "/opt/libtorch"
            CACHE PATH
            "Root directory of the libtorch distribution")
    endif()
endif() 

# TorchConfig.cmake usually lives here in the official libtorch distribution:
set(Torch_DIR "${LIBTORCH_ROOT}/share/cmake/Torch")

if(NOT EXISTS "${Torch_DIR}/TorchConfig.cmake")
    if(WIN32)
        set(_TORCH_INSTALL_HINT
            "Install it with: powershell -ExecutionPolicy Bypass -File .\\tools\\setup\\install_libtorch.ps1\n"
            "or extract https://download.pytorch.org/libtorch/cu126/libtorch-win-shared-with-deps-2.13.0%2Bcu126.zip "
            "(or, without an NVIDIA GPU, https://download.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-2.13.0%2Bcpu.zip) "
            "so that its libtorch folder is at %LOCALAPPDATA%\\libtorch.")
    else()
        set(_TORCH_INSTALL_HINT
            "Extract https://download.pytorch.org/libtorch/cu129/libtorch-shared-with-deps-2.13.0%2Bcu129.zip "
            "into /opt (as the Dockerfile does).")
    endif()
    string(CONCAT _TORCH_INSTALL_HINT ${_TORCH_INSTALL_HINT})
    message(FATAL_ERROR
        "Could not find TorchConfig.cmake at: ${Torch_DIR}/TorchConfig.cmake\n"
        "Check LIBTORCH_ROOT='${LIBTORCH_ROOT}' (expected libtorch layout with share/cmake/Torch).\n"
        "${_TORCH_INSTALL_HINT}\n"
        "To use libtorch from another folder, configure with -DLIBTORCH_ROOT=<path>."
    )
endif()

# A CUDA build of libtorch enables the CUDA language from its own config, which fails obscurely
# (e.g. "CMAKE_CUDA_ARCHITECTURES must be non-empty if set") when the preset's nvcc is missing.
if(EXISTS "${LIBTORCH_ROOT}/build-version")
    file(READ "${LIBTORCH_ROOT}/build-version" _TORCH_BUILD_VERSION)
    string(STRIP "${_TORCH_BUILD_VERSION}" _TORCH_BUILD_VERSION)
    if(_TORCH_BUILD_VERSION MATCHES "\\+cu" AND DEFINED CMAKE_CUDA_COMPILER AND NOT EXISTS "${CMAKE_CUDA_COMPILER}")
        # The CUDA installer sets CUDA_PATH_V12_6 system-wide, but terminals opened before the install don't see it.
        if(WIN32 AND "$ENV{CUDA_PATH_V12_6}" STREQUAL "")
            message(FATAL_ERROR
                "libtorch ${_TORCH_BUILD_VERSION} at '${LIBTORCH_ROOT}' is a CUDA build, "
                "but the CUDA_PATH_V12_6 environment variable is not set, so the CUDA compiler can't be found.\n"
                "If you just installed the CUDA 12.6 toolkit, close this terminal (and your IDE), open a new one, and configure again.\n"
                "Otherwise, install the CUDA 12.6 toolkit (https://developer.nvidia.com/cuda-12-6-0-download-archive), "
                "or, to build without CUDA, replace libtorch with the CPU build: "
                "powershell -ExecutionPolicy Bypass -File .\\tools\\setup\\install_libtorch.ps1 -Variant Cpu"
            )
        endif()
        message(FATAL_ERROR
            "libtorch ${_TORCH_BUILD_VERSION} at '${LIBTORCH_ROOT}' is a CUDA build, "
            "but the CUDA compiler '${CMAKE_CUDA_COMPILER}' does not exist.\n"
            "Install the CUDA 12.6 toolkit (https://developer.nvidia.com/cuda-12-6-0-download-archive), "
            "or, to build without CUDA, replace libtorch with the CPU build: "
            "powershell -ExecutionPolicy Bypass -File .\\tools\\setup\\install_libtorch.ps1 -Variant Cpu"
        )
    endif()
endif()

# A configure that failed to detect a default CUDA architecture caches it empty, and every later
# configure then fails with "must be non-empty if set". libtorch ignores the value, so drop it.
if(DEFINED CACHE{CMAKE_CUDA_ARCHITECTURES} AND "$CACHE{CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    unset(CMAKE_CUDA_ARCHITECTURES CACHE)
endif()

find_package(Torch REQUIRED CONFIG)
 
if(TARGET Torch::Torch)
  set(_TORCH_LINK Torch::Torch)
elseif(TARGET torch)
  set(_TORCH_LINK torch)
else()
  set(_TORCH_LINK ${TORCH_LIBRARIES})
endif() 


option(ROCKETFORGE_CUDA_MODEL_KERNELS "Use the fused model kernels on supported CUDA devices" ON)

if (TORCH_CUDA_LIBRARIES)
	message("Enabling CUDA support...")
	target_compile_definitions(RocketForgeInference PUBLIC -DRG_CUDA_SUPPORT)

	if(ROCKETFORGE_CUDA_MODEL_KERNELS AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
			AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 11.0)
		execute_process(COMMAND "${CMAKE_CUDA_COMPILER}" --list-gpu-code
			RESULT_VARIABLE _model_arch_status OUTPUT_VARIABLE _model_gpu_codes ERROR_QUIET)
		set(_model_archs)
		if(_model_arch_status EQUAL 0)
			if(_model_gpu_codes MATCHES "sm_75" AND _model_gpu_codes MATCHES "sm_80")
				set(_model_archs 75-real 80)
			elseif(_model_gpu_codes MATCHES "sm_80")
				set(_model_archs 80)
			elseif(_model_gpu_codes MATCHES "sm_75")
				set(_model_archs 75)
			endif()
		endif()
		if(_model_archs)
			add_library(ForgeCudaModelKernels OBJECT
				src/private/RocketForgeInference/Inference/PolicySampleKernel.cu
				src/private/RocketForgeInference/Kernels/BiasAddKernel.cu
				src/private/RocketForgeInference/Kernels/BiasResidualKernel.cu
				src/private/RocketForgeInference/Kernels/CurvatureKernels.cu
				src/private/RocketForgeInference/Kernels/FeedForwardKernel.cu
				src/private/RocketForgeInference/Kernels/GatedProductKernel.cu
				src/private/RocketForgeInference/Kernels/NormGateKernel.cu
				src/private/RocketForgeInference/Kernels/PooledReadKernel.cu
				src/private/RocketForgeInference/Kernels/ReadLayerKernel.cu
				src/private/RocketForgeInference/Kernels/RowNormKernel.cu
				src/private/RocketForgeInference/Kernels/SingleQueryAttentionKernel.cu
				src/private/RocketForgeInference/Kernels/SwiGLUKernel.cu
				src/private/RocketForgeInference/Kernels/TokenInputKernel.cu
				src/private/RocketForgeInference/Kernels/WeightCopyKernel.cu)
			# Include PTX so newer GPUs can JIT the kernel even when the build host has a different device.
			set_target_properties(ForgeCudaModelKernels PROPERTIES
				CUDA_ARCHITECTURES "${_model_archs}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
			target_include_directories(ForgeCudaModelKernels PRIVATE "src/public/")
			target_sources(RocketForgeInference PRIVATE $<TARGET_OBJECTS:ForgeCudaModelKernels>)

			# Public, so a bot's code that launches its own kernels (rocketforge_add_cuda_kernels) compiles that code only in a build that has them.
			target_compile_definitions(RocketForgeInference PUBLIC RG_CUDA_MODEL_KERNELS)
			message(STATUS "Fused CUDA model kernels: on, for architectures ${_model_archs}")
		else()
			message(STATUS "Fused CUDA model kernels: off, because ${CMAKE_CUDA_COMPILER} cannot target sm_75 or sm_80")
		endif()
	elseif(ROCKETFORGE_CUDA_MODEL_KERNELS)
		message(STATUS "Fused CUDA model kernels: off, because they need NVIDIA nvcc 11 or newer")
	else()
		message(STATUS "Fused CUDA model kernels: off, by ROCKETFORGE_CUDA_MODEL_KERNELS")
	endif()
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

target_link_libraries(RocketForgeInference PUBLIC ${_TORCH_LINK})

if(WIN32)
  if(TORCH_LIBRARY)
    get_filename_component(_TORCH_RUNTIME_LIBRARY_DIR "${TORCH_LIBRARY}" DIRECTORY)
  else()
    set(_TORCH_RUNTIME_LIBRARY_DIR "${LIBTORCH_ROOT}/lib")
  endif()

  file(GLOB _TORCH_RUNTIME_DLLS "${_TORCH_RUNTIME_LIBRARY_DIR}/*.dll")
  # The native C++ frontend does not import the Python extension shipped in some LibTorch distributions.
  list(FILTER _TORCH_RUNTIME_DLLS EXCLUDE REGEX "/torch_python[.]dll$")

  if(_TORCH_RUNTIME_DLLS)
    set(ROCKETFORGE_INFERENCE_TORCH_RUNTIME_DIR "${_TORCH_RUNTIME_LIBRARY_DIR}" PARENT_SCOPE)
    set(ROCKETFORGE_INFERENCE_TORCH_RUNTIME_DLLS ${_TORCH_RUNTIME_DLLS} PARENT_SCOPE)
  else()
    message(WARNING "No Torch runtime DLLs found in ${_TORCH_RUNTIME_LIBRARY_DIR}")
  endif()
endif()

# Set C++ version to 20
set_target_properties(RocketForgeInference PROPERTIES LINKER_LANGUAGE CXX)
set_target_properties(RocketForgeInference PROPERTIES CXX_STANDARD 20)

target_link_libraries(RocketForgeInference PUBLIC RLGym)