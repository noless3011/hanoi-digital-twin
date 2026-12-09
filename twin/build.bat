@echo off
rem Build traffic_ppo.
rem   build.bat            Release build  -> build\bin\traffic_ppo.exe
rem   build.bat Debug      Debug build    -> build-debug\bin\traffic_ppo.exe
rem   build.bat clean      delete both build folders (dependencies are re-downloaded next build)
rem
rem Override the compiler location with:  set MINGW_DIR=C:\path\to\mingw64\bin

setlocal
cd /d "%~dp0"

if /i "%~1"=="clean" (
    echo Removing build and build-debug ...
    if exist build rmdir /s /q build
    if exist build-debug rmdir /s /q build-debug
    exit /b 0
)

set "CONFIG=%~1"
if "%CONFIG%"=="" set "CONFIG=Release"
if /i "%CONFIG%"=="Release" (set "BUILD_DIR=build") else (set "BUILD_DIR=build-debug")

rem --- Toolchain: MinGW-w64 GCC first on PATH (another g++, e.g. Strawberry Perl's, may be installed)
if not defined MINGW_DIR set "MINGW_DIR=C:\ProgramData\mingw64\mingw64\bin"
if not exist "%MINGW_DIR%\g++.exe" (
    echo [build] g++ not found in "%MINGW_DIR%". Set MINGW_DIR to your MinGW-w64 bin folder.
    exit /b 1
)
set "PATH=%MINGW_DIR%;%PATH%"

where cmake >nul 2>nul || (echo [build] cmake not found on PATH. & exit /b 1)
where ninja >nul 2>nul || (echo [build] ninja not found on PATH. Install it with:  pip install ninja & exit /b 1)

rem --- Configure (first time only; CMake re-runs itself when CMakeLists.txt changes)
if not exist "%BUILD_DIR%\build.ninja" (
    echo [build] Configuring %CONFIG% in %BUILD_DIR% ^(first run downloads dependencies, takes a few minutes^) ...
    cmake -S . -B "%BUILD_DIR%" -G Ninja -DCMAKE_BUILD_TYPE=%CONFIG% ^
          -DCMAKE_C_COMPILER="%MINGW_DIR%\gcc.exe" -DCMAKE_CXX_COMPILER="%MINGW_DIR%\g++.exe"
    if errorlevel 1 (echo [build] Configure FAILED. & exit /b 1)
)

echo [build] Building %CONFIG% ...
cmake --build "%BUILD_DIR%"
if errorlevel 1 (echo [build] Build FAILED. & exit /b 1)

echo [build] OK: %BUILD_DIR%\bin\traffic_ppo.exe
exit /b 0
