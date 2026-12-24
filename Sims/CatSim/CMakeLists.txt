# Adds catSim (https://github.com/adventure-gpt/catsim-public) as a simulation engine.
# RocketForge ships this adapter only; the engine is added by cloning it into upstream/,
# and its game data comes from the user's own copy of the game.
# See README.md here.
set(ROCKETFORGE_CATSIM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/upstream" CACHE PATH
    "catSim's source folder, for a clone kept somewhere other than Sims/CatSim/upstream")
set(ROCKETFORGE_CATSIM_RUST_TOOLCHAIN "" CACHE STRING
    "Overrides the Rust toolchain for catSim; empty follows ROCKETSIM_V3_RUST_TOOLCHAIN, then Sims/CatSim/bindings/rust-toolchain.toml")

# The path goes into a Cargo manifest, where a backslash starts an escape.
file(TO_CMAKE_PATH "${ROCKETFORGE_CATSIM_DIR}" ROCKETFORGE_CATSIM_DIR)

set(_catsim_core_dir "${ROCKETFORGE_CATSIM_DIR}/engine/core")
if(NOT EXISTS "${_catsim_core_dir}/Cargo.toml")
    message(STATUS "catSim engine: not added (to add it, clone catSim into Sims/CatSim/upstream; see Sims/CatSim/README.md)")
    return()
endif()

find_program(_catsim_cargo cargo NO_CACHE HINTS "$ENV{USERPROFILE}/.cargo/bin" "$ENV{HOME}/.cargo/bin")
if(NOT _catsim_cargo)
    message(WARNING "catSim engine: not added, because Rust isn't installed. "
        "Run tools/setup/install_rust.ps1 (Windows) or tools/setup/install_rust.sh (Linux), then re-run CMake.")
    return()
endif()

# catSim and RocketSim v3's bindings link into the same programs only when one Rust toolchain built both,
# so an override for v3 applies here too, and bindings/rust-toolchain.toml carries the same pin as v3's file.
# Without an override, rustup picks the pin from that file;
# it looks for it from the working directory, not from --manifest-path.
set(_catsim_toolchain)
if(ROCKETFORGE_CATSIM_RUST_TOOLCHAIN)
    set(_catsim_toolchain "+${ROCKETFORGE_CATSIM_RUST_TOOLCHAIN}")
elseif(ROCKETSIM_V3_RUST_TOOLCHAIN)
    set(_catsim_toolchain "+${ROCKETSIM_V3_RUST_TOOLCHAIN}")
endif()

# The manifest names catSim's source by path, which is only known here.
set(_catsim_ffi_source "${CMAKE_CURRENT_SOURCE_DIR}/bindings/src/lib.rs")
set(_catsim_manifest "${CMAKE_CURRENT_BINARY_DIR}/catsim_ffi/Cargo.toml")
configure_file(bindings/Cargo.toml.in "${_catsim_manifest}" @ONLY)

# catSim's own lockfile, so its dependencies resolve to the versions that commit was tested with.
if(EXISTS "${ROCKETFORGE_CATSIM_DIR}/engine/Cargo.lock")
    configure_file("${ROCKETFORGE_CATSIM_DIR}/engine/Cargo.lock" "${CMAKE_CURRENT_BINARY_DIR}/catsim_ffi/Cargo.lock" COPYONLY)
endif()

# catSim's own build setting: SSE4.2 instructions, and no AVX encodings, which change one result's sign bit.
set(_catsim_cargo_env)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(_catsim_cargo_env "RUSTFLAGS=-C target-cpu=x86-64-v2")
endif()

# One cargo build serves every C++ configuration: Rust's release profile is always used.
set(_catsim_cargo_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo")
if(WIN32)
    set(_catsim_lib "${_catsim_cargo_dir}/release/catsim_ffi.lib")
else()
    set(_catsim_lib "${_catsim_cargo_dir}/release/libcatsim_ffi.a")
endif()

add_custom_target(CatSimCargo
    COMMAND "${CMAKE_COMMAND}" -E env ${_catsim_cargo_env}
        "${_catsim_cargo}" ${_catsim_toolchain} build --release --manifest-path "${_catsim_manifest}" --target-dir "${_catsim_cargo_dir}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bindings"
    BYPRODUCTS "${_catsim_lib}"
    VERBATIM)

add_library(CatSimFfi STATIC IMPORTED GLOBAL)
set_target_properties(CatSimFfi PROPERTIES IMPORTED_LOCATION "${_catsim_lib}")
target_include_directories(CatSimFfi INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/bindings/include")
add_dependencies(CatSimFfi CatSimCargo)

# What Rust's standard library needs from the system.
if(WIN32)
    target_link_libraries(CatSimFfi INTERFACE ntdll userenv ws2_32 dbghelp bcrypt)
elseif(APPLE)
    target_link_libraries(CatSimFfi INTERFACE "-framework CoreFoundation" "-framework Security")
elseif(UNIX)
    target_link_libraries(CatSimFfi INTERFACE pthread dl m)
endif()

# The engine's version and commit, recorded with benchmark results.
set(_catsim_revision "unknown")
file(STRINGS "${ROCKETFORGE_CATSIM_DIR}/engine/Cargo.toml" _catsim_version_line REGEX "^version[ \t]*=" LIMIT_COUNT 1)
if(_catsim_version_line MATCHES "\"([^\"]+)\"")
    set(_catsim_revision "${CMAKE_MATCH_1}")
endif()

# A folder that isn't its own repository would report the commit of the checkout around it.
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${ROCKETFORGE_CATSIM_DIR}/.git")
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${ROCKETFORGE_CATSIM_DIR}" rev-parse --short=12 HEAD
        RESULT_VARIABLE _catsim_git_result OUTPUT_VARIABLE _catsim_commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_catsim_git_result EQUAL 0)
        string(APPEND _catsim_revision " (${_catsim_commit})")
    endif()
endif()

rocketforge_add_sim_engine(CatSimEngine
    SOURCES src/CatSimBackend.cpp
    LIBRARIES CatSimFfi
    CONFORMANCE_ID 101)
target_compile_definitions(CatSimEngine PRIVATE
    ROCKETFORGE_CATSIM_REVISION="${_catsim_revision}"
    ROCKETFORGE_CATSIM_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")

message(STATUS "catSim engine: added (${_catsim_revision})")
