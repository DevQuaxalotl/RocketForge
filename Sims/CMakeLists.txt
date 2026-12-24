cmake_minimum_required(VERSION 3.12)

project(Sims)

# Adds every folder here that holds a CMakeLists.txt.
# Each one builds a simulation engine with rocketforge_add_sim_engine; see Documentation/Features/CustomSimulators.md.
# To add an engine, drop its folder here and re-run cmake configure.
file(GLOB SIM_DIRS LIST_DIRECTORIES true "${CMAKE_CURRENT_SOURCE_DIR}/*")
foreach(SIM_DIR ${SIM_DIRS})
    if(IS_DIRECTORY "${SIM_DIR}" AND EXISTS "${SIM_DIR}/CMakeLists.txt")
        add_subdirectory("${SIM_DIR}")
    endif()
endforeach()

# An engine kept outside this checkout, such as in a repository of its own, is named here instead.
set(ROCKETFORGE_SIM_DIRS "" CACHE STRING
    "Folders outside the checkout that each build a simulation engine with rocketforge_add_sim_engine, separated by semicolons")
set(_rf_sim_dir_index 0)
foreach(SIM_DIR ${ROCKETFORGE_SIM_DIRS})
    # A relative entry is read from the checkout's root, not from this folder.
    get_filename_component(SIM_DIR "${SIM_DIR}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
    if(NOT EXISTS "${SIM_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "ROCKETFORGE_SIM_DIRS names ${SIM_DIR}, which has no CMakeLists.txt")
    endif()

    # A folder outside the source tree needs its build folder named; the number keeps two folders of one name apart.
    get_filename_component(_rf_sim_dir_name "${SIM_DIR}" NAME)
    add_subdirectory("${SIM_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/external/${_rf_sim_dir_index}-${_rf_sim_dir_name}")
    math(EXPR _rf_sim_dir_index "${_rf_sim_dir_index} + 1")
endforeach()
