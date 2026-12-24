# Every simulation engine that was added to this build.
# Agents links it, so each executable that holds the bots holds the engines too.
add_library(SimEngines INTERFACE)

# Builds a simulation engine's sources into the OBJECT library NAME and links them into every RocketForge executable,
# so the engine's REGISTER_SIM_ENGINE runs even though nothing refers to it.
# LIBRARIES are the simulator's own libraries; each is a target, or a library file given by its full path.
# CONFORMANCE_ID is the id the engine registers under; giving it runs RocketForge's engine tests on the engine
# (AddedEngines/SimConformance.* and Engines/AddedEngineTraining.*).
#
#   rocketforge_add_sim_engine(MySimEngine
#       SOURCES src/MySimBackend.cpp
#       LIBRARIES mysim
#       CONFORMANCE_ID 1000)
#
# Call it from a folder under Sims/, or from a bot's folder for an engine only that bot uses.
function(rocketforge_add_sim_engine _rf_sim_name)
    cmake_parse_arguments(PARSE_ARGV 1 _rf_sim "" "CONFORMANCE_ID" "SOURCES;LIBRARIES")

    # Lets the libraries be linked to SimEngines, which another folder made.
    # A function runs with the policies of the file that defined it, and that file leaves this one unset.
    cmake_policy(SET CMP0079 NEW)

    if(NOT _rf_sim_SOURCES)
        message(FATAL_ERROR "rocketforge_add_sim_engine(${_rf_sim_name}): list the engine's files after SOURCES")
    endif()

    if(_rf_sim_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "rocketforge_add_sim_engine(${_rf_sim_name}): unexpected arguments ${_rf_sim_UNPARSED_ARGUMENTS}; "
            "use SOURCES, LIBRARIES and CONFORMANCE_ID")
    endif()

    if("CONFORMANCE_ID" IN_LIST _rf_sim_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "rocketforge_add_sim_engine(${_rf_sim_name}): CONFORMANCE_ID needs the id the engine registers under")
    endif()

    add_library(${_rf_sim_name} OBJECT ${_rf_sim_SOURCES})
    set_target_properties(${_rf_sim_name} PROPERTIES
        CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(${_rf_sim_name} PUBLIC RocketForgeSim ${_rf_sim_LIBRARIES})

    # An OBJECT library's objects don't follow it through another library, so they are named here.
    # The executables only link the simulator; its include folders and definitions stay with the engine's own sources.
    target_sources(SimEngines INTERFACE $<TARGET_OBJECTS:${_rf_sim_name}>)
    foreach(_rf_sim_library ${_rf_sim_LIBRARIES})
        target_link_libraries(SimEngines INTERFACE $<LINK_ONLY:${_rf_sim_library}>)
    endforeach()

    set_property(GLOBAL APPEND PROPERTY ROCKETFORGE_ADDED_SIM_ENGINES ${_rf_sim_name})
    if(_rf_sim_CONFORMANCE_ID)
        set_property(GLOBAL APPEND PROPERTY ROCKETFORGE_CONFORMANCE_ENGINE_IDS ${_rf_sim_CONFORMANCE_ID})
    endif()
endfunction()
