# Adds RocketGPU's CPU simulator (https://github.com/thecosmicskye/RocketGPU) as a simulation engine.
# RocketForge ships this adapter only; the engine is added by cloning it into upstream/.
# See README.md here.
set(ROCKETFORGE_ROCKETGPU_DIR "${CMAKE_CURRENT_SOURCE_DIR}/upstream" CACHE PATH
    "RocketGPU's source folder, for a clone kept somewhere other than Sims/RocketGPU/upstream")
option(ROCKETFORGE_ROCKETGPU_NATIVE_ARCH
    "Tune RocketGPU for this machine's CPU (GCC and Clang); leave OFF for a build that runs on other machines" OFF)

# A path typed with backslashes would otherwise reach the build files as written.
file(TO_CMAKE_PATH "${ROCKETFORGE_ROCKETGPU_DIR}" ROCKETFORGE_ROCKETGPU_DIR)

if(NOT EXISTS "${ROCKETFORGE_ROCKETGPU_DIR}/include/rocketgpu/rocketsim_compat.h")
    message(STATUS "RocketGPU engine: not added "
        "(to add it, clone RocketGPU into Sims/RocketGPU/upstream; see Sims/RocketGPU/README.md)")
    return()
endif()

# Each arena is its own one-game simulation on a RocketForge worker thread, which RocketGPU's CUDA build has no use for.
set(ROCKETGPU_USE_CUDA OFF CACHE BOOL "Build CUDA kernels" FORCE)

# RocketGPU's own default tunes for the build machine, and a trainer built into an image runs on other CPUs.
# With it off on x86, RocketGPU also leaves out its ISPC kernels, which it builds for one instruction set.
set(ROCKETGPU_NATIVE_ARCH ${ROCKETFORGE_ROCKETGPU_NATIVE_ARCH} CACHE BOOL "Set by ROCKETFORGE_ROCKETGPU_NATIVE_ARCH" FORCE)

# RocketGPU turns on ccache for the whole build tree when it finds one, unless a launcher is already chosen.
if(NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER)
    set(CMAKE_CXX_COMPILER_LAUNCHER "")
endif()

add_subdirectory("${ROCKETFORGE_ROCKETGPU_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/upstream" EXCLUDE_FROM_ALL)

# The engine's version and commit, recorded with benchmark results.
set(_rocketgpu_revision "unknown")
file(STRINGS "${ROCKETFORGE_ROCKETGPU_DIR}/CMakeLists.txt" _rocketgpu_project_line REGEX "^project\\(RocketGPU VERSION " LIMIT_COUNT 1)
if(_rocketgpu_project_line MATCHES "VERSION ([0-9.]+)")
    set(_rocketgpu_revision "${CMAKE_MATCH_1}")
endif()

# A folder that isn't its own repository would report the commit of the checkout around it.
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${ROCKETFORGE_ROCKETGPU_DIR}/.git")
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${ROCKETFORGE_ROCKETGPU_DIR}" rev-parse --short=12 HEAD
        RESULT_VARIABLE _rocketgpu_git_result OUTPUT_VARIABLE _rocketgpu_commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_rocketgpu_git_result EQUAL 0)
        string(APPEND _rocketgpu_revision " (${_rocketgpu_commit})")
    endif()
endif()

rocketforge_add_sim_engine(RocketGpuEngine
    SOURCES src/RocketGpuBackend.cpp
    LIBRARIES rocketgpu
    CONFORMANCE_ID 100)
target_compile_definitions(RocketGpuEngine PRIVATE ROCKETFORGE_ROCKETGPU_REVISION="${_rocketgpu_revision}")

message(STATUS "RocketGPU engine: added (${_rocketgpu_revision})")
