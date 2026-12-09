cmake_minimum_required(VERSION 3.20)
project(traffic_ppo LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)   # for clangd / IDEs

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Put all executables in build/bin so DLL-free static linking "just works" on Windows
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

include(FetchContent)
set(FETCHCONTENT_QUIET OFF)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

# raylib: window + 2D/3D drawing of the street and cars
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_GAMES    OFF CACHE BOOL "" FORCE)
set(CUSTOMIZE_BUILD OFF CACHE BOOL "" FORCE)
FetchContent_Declare(raylib
    URL https://github.com/raysan5/raylib/archive/refs/tags/5.5.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

# Dear ImGui (docking branch): UI panels you can dock/arrange (hyperparams, stats)
FetchContent_Declare(imgui
    URL https://github.com/ocornut/imgui/archive/refs/tags/v1.92.9b-docking.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

# ImPlot: live training graphs (reward, losses, entropy, KL ...)
# (last tag v0.16 predates ImGui 1.92, so track master)
FetchContent_Declare(implot
    GIT_REPOSITORY https://github.com/epezent/implot.git
    GIT_TAG        master
    GIT_SHALLOW    TRUE)

# rlImGui: glue between raylib and ImGui
FetchContent_Declare(rlimgui
    GIT_REPOSITORY https://github.com/raylib-extras/rlImGui.git
    GIT_TAG        main
    GIT_SHALLOW    TRUE)

# nlohmann/json: parse street.json from Unity
FetchContent_Declare(json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

# Eigen: matrix math for your hand-written networks / PPO
FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

FetchContent_MakeAvailable(raylib json)

# Eigen / ImGui / ImPlot / rlImGui: only download, we define targets ourselves
# (avoids building Eigen's tests and the libs' own CMake setups)
foreach(dep eigen imgui implot rlimgui)
    FetchContent_GetProperties(${dep})
    if(NOT ${dep}_POPULATED)
        FetchContent_Populate(${dep})
    endif()
endforeach()

add_library(eigen INTERFACE)
target_include_directories(eigen SYSTEM INTERFACE ${eigen_SOURCE_DIR})
add_library(Eigen3::Eigen ALIAS eigen)

# One static lib with ImGui + ImPlot + rlImGui backend
add_library(gui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${implot_SOURCE_DIR}/implot.cpp
    ${implot_SOURCE_DIR}/implot_items.cpp
    ${implot_SOURCE_DIR}/implot_demo.cpp
    ${rlimgui_SOURCE_DIR}/rlImGui.cpp)
target_include_directories(gui SYSTEM PUBLIC
    ${imgui_SOURCE_DIR}
    ${implot_SOURCE_DIR}
    ${rlimgui_SOURCE_DIR})
target_link_libraries(gui PUBLIC raylib)
# 32-bit draw indices: rlImGui has no vertex-offset support, so a window with more than 65535
# vertices (e.g. the training dashboard's charts) would be cut off with 16-bit indices.
target_compile_definitions(gui PUBLIC "ImDrawIdx=unsigned int")

# ---------------------------------------------------------------------------
# Project targets
# ---------------------------------------------------------------------------
# Layout:
#   src/ppo/  -> your PPO / neural network code   (no graphics dependency)
#   src/env/  -> traffic environment + street.json loader (no graphics dependency)
#   src/control/ -> vehicle controllers (IDM, ...) plugged into env via perceive/setCommand
#   src/viz/  -> rendering + training graphs
#   src/main.cpp
# Keeping ppo/env free of raylib lets you train headless (fast) later.

file(GLOB_RECURSE PPO_SOURCES CONFIGURE_DEPENDS src/ppo/*.cpp)
file(GLOB_RECURSE ENV_SOURCES CONFIGURE_DEPENDS src/env/*.cpp src/control/*.cpp)
file(GLOB_RECURSE VIZ_SOURCES CONFIGURE_DEPENDS src/viz/*.cpp)

function(project_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

# Core lib: PPO + environment (header-only friendly: INTERFACE if no .cpp yet)
if(PPO_SOURCES OR ENV_SOURCES)
    add_library(core STATIC ${PPO_SOURCES} ${ENV_SOURCES})
    target_include_directories(core PUBLIC src)
    target_link_libraries(core PUBLIC Eigen3::Eigen nlohmann_json::nlohmann_json)
    project_warnings(core)
else()
    add_library(core INTERFACE)
    target_include_directories(core INTERFACE src)
    target_link_libraries(core INTERFACE Eigen3::Eigen nlohmann_json::nlohmann_json)
endif()

# Optimisation for the math-heavy code
if(NOT MSVC)
    target_compile_options(eigen INTERFACE $<$<CONFIG:Release>:-O3 -march=native>)
endif()
# MinGW GCC doesn't keep the stack 32-byte aligned, so AVX code from -march=native can
# segfault on aligned stack moves (vmovaps). Let the assembler emit unaligned moves instead
# (same speed on modern CPUs). Needs binutils >= 2.38.
if(MINGW)
    target_compile_options(eigen INTERFACE -Wa,-muse-unaligned-vector-move)
endif()

add_executable(traffic_ppo src/main.cpp ${VIZ_SOURCES})
target_link_libraries(traffic_ppo PRIVATE core gui)
if(WIN32)
    target_link_libraries(traffic_ppo PRIVATE comdlg32)  # the Spawner tab's Browse... dialog
endif()
project_warnings(traffic_ppo)

# Street file, choice-driver parameters, vehicle types and the default traffic (one video clip):
# paths baked in, plus copies next to the exe
target_compile_definitions(traffic_ppo PRIVATE
    STREET_JSON_PATH="${CMAKE_SOURCE_DIR}/street.json"
    FITCORE_JSON_PATH="${CMAKE_SOURCE_DIR}/fitcore.json"
    VEHICLES_JSON_PATH="${CMAKE_SOURCE_DIR}/vehicles.json"
    DEMAND_JSON_PATH="${CMAKE_SOURCE_DIR}/demand.json"
    TWOLANE_MODELS_PATH="${CMAKE_SOURCE_DIR}/models/twolane"
    TRAFFIC_JSON_PATH="${CMAKE_SOURCE_DIR}/traffic.json"
    TWIN_ROOT_PATH="${CMAKE_SOURCE_DIR}/..")
add_custom_command(TARGET traffic_ppo POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CMAKE_SOURCE_DIR}/street.json $<TARGET_FILE_DIR:traffic_ppo>/street.json
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CMAKE_SOURCE_DIR}/fitcore.json $<TARGET_FILE_DIR:traffic_ppo>/fitcore.json
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CMAKE_SOURCE_DIR}/vehicles.json $<TARGET_FILE_DIR:traffic_ppo>/vehicles.json
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CMAKE_SOURCE_DIR}/demand.json $<TARGET_FILE_DIR:traffic_ppo>/demand.json)

# MinGW: link the C++ runtime statically so the exe runs outside the MinGW shell
if(MINGW)
    target_link_options(traffic_ppo PRIVATE -static -static-libgcc -static-libstdc++)
endif()
