cmake_minimum_required (VERSION 3.10)

project("ForgeTraining")

option(ROCKETFORGE_WITH_PYTHON "Enable W&B metrics and RocketSimVis in training applications" ON)

# Add all headers and code files
file(GLOB_RECURSE FILES_SRC "src/*.cpp" "src/*.h")
add_library(ForgeTraining STATIC ${FILES_SRC})
target_include_directories(ForgeTraining PUBLIC "src/")

# Set C++ version to 20
set_target_properties(ForgeTraining PROPERTIES LINKER_LANGUAGE CXX)
set_target_properties(ForgeTraining PROPERTIES CXX_STANDARD 20)

# Include RLGym (must be before ForgeDebugger which depends on it)
add_subdirectory(RLGym)

# The submittal export vendors RocketSim v3's crates with the cargo that builds them (empty without v3).
get_property(_rocketsim_v3_cargo GLOBAL PROPERTY ROCKETSIM_V3_CARGO_EXECUTABLE)
target_compile_definitions(ForgeTraining PRIVATE ROCKETFORGE_CARGO_EXECUTABLE="${_rocketsim_v3_cargo}")

# Reward debugging and the viewer consume RLGym state.
add_subdirectory(ForgeDebugger)

add_subdirectory(Learner)
add_subdirectory(Python)

target_link_libraries(ForgeTraining PUBLIC RocketForgeLearner)
target_link_libraries(ForgeTraining PRIVATE ForgePython)
target_link_libraries(ForgeTraining PUBLIC ForgeDebugger)

target_compile_definitions(ForgeTraining PRIVATE PROJECT_ROOT="${CMAKE_SOURCE_DIR}")

# The run log's crash handler writes a stack trace through dbghelp.
if(WIN32)
    target_link_libraries(ForgeTraining PUBLIC dbghelp)
endif()
target_compile_definitions(ForgeTraining PUBLIC TRAINING_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")