cmake_minimum_required(VERSION 3.19)
project(ForgePython)

add_library(ForgePython STATIC)
set_target_properties(ForgePython PROPERTIES LINKER_LANGUAGE CXX CXX_STANDARD 20)
target_include_directories(ForgePython PUBLIC src/public)
target_link_libraries(ForgePython PUBLIC RocketForgeLearner PRIVATE ForgeDebugger)

if(ROCKETFORGE_WITH_PYTHON)
    # The bundled pybind11 (2.12) doesn't support newer versions, and without an upper bound CMake picks the newest one installed.
    find_package(Python 3.9...<3.13 COMPONENTS Interpreter Development.Embed)
    if(NOT Python_FOUND)
        message(FATAL_ERROR
            "Python 3.9 to 3.12 with the embedding libraries wasn't found. "
            "Run tools/setup/install_python.ps1, or configure with -DROCKETFORGE_WITH_PYTHON=OFF to build without metrics and the render viewer.")
    endif()
    set(PYBIND11_FINDPYTHON ON)
    add_subdirectory(pybind11 pybind11 EXCLUDE_FROM_ALL)
    target_link_libraries(ForgePython PRIVATE pybind11::embed)
    target_sources(ForgePython PRIVATE src/private/PythonRuntime.cpp src/private/WandbMetricSink.cpp src/private/RenderSender.cpp)
    target_compile_definitions(ForgePython PRIVATE
        FORGE_PYTHON_EXECUTABLE="${Python_EXECUTABLE}"
        FORGE_PYTHON_SCRIPTS_ROOT="${CMAKE_BINARY_DIR}")

    if(WIN32)
        execute_process(COMMAND "${Python_EXECUTABLE}" -c "import sys; print(sys.base_prefix)"
            OUTPUT_VARIABLE _python_home OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
        file(TO_CMAKE_PATH "${_python_home}" _python_home)
        target_compile_definitions(ForgePython PRIVATE FORGE_PYTHON_HOME="${_python_home}")

        # The executables load the Python DLLs from their own folder, so PythonRuntime.cpp sets the home explicitly.
        # Packages built against the stable ABI (protobuf's _message.pyd, psutil) load python3.dll, which Python::Python doesn't name.
        add_custom_command(TARGET ForgePython POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:Python::Python>" "$<TARGET_FILE_DIR:ForgePython>"
            VERBATIM)

        if(EXISTS "${_python_home}/python3.dll")
            add_custom_command(TARGET ForgePython POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_python_home}/python3.dll" "$<TARGET_FILE_DIR:ForgePython>"
                VERBATIM)
        else()
            message(WARNING "${_python_home}/python3.dll doesn't exist; packages built against the stable ABI may fail to import.")
        endif()
    endif()

    foreach(receiver metric_receiver render_receiver)
        configure_file("python_scripts/${receiver}.py" "${CMAKE_BINARY_DIR}/python_scripts/${receiver}.py" COPYONLY)
    endforeach()
else()
    target_sources(ForgePython PRIVATE src/private/PythonUnavailable.cpp)
endif()
