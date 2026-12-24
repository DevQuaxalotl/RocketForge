# The headers a kernel source may include, such as <RocketForgeInference/Kernels/TensorCore.cuh>.
set(ROCKETFORGE_KERNEL_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/../ForgeTraining/Learner/Inference/src/public")

# Compiles a bot's or a tool's own CUDA kernel sources as RocketForge compiles its model kernels,
# into the OBJECT library NAME.
#
# The library exists only when this build has the model kernels:
# a CPU libtorch, ROCKETFORGE_CUDA_MODEL_KERNELS=OFF and the rlbot preset all build without them.
# So attach its objects under if(TARGET NAME), and guard the code that launches the kernels with
# RG_CUDA_SUPPORT and RG_CUDA_MODEL_KERNELS, which RocketForgeInference defines for everything that links it.
#
#   rocketforge_add_cuda_kernels(MyBotKernels src/Kernels/MyRead.cu)
#   if(TARGET MyBotKernels)
#       target_sources(Agents INTERFACE $<TARGET_OBJECTS:MyBotKernels>)
#   endif()
#
# A macro, because enable_language has to run in the calling file's scope.
macro(rocketforge_add_cuda_kernels _rf_kernels_name)
    if(TARGET ForgeCudaModelKernels)
        enable_language(CUDA)
        get_target_property(_rf_kernel_archs ForgeCudaModelKernels CUDA_ARCHITECTURES)
        add_library(${_rf_kernels_name} OBJECT ${ARGN})
        set_target_properties(${_rf_kernels_name} PROPERTIES
            CUDA_ARCHITECTURES "${_rf_kernel_archs}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
        target_include_directories(${_rf_kernels_name} PRIVATE "${ROCKETFORGE_KERNEL_INCLUDE_DIR}")
    endif()
endmacro()
