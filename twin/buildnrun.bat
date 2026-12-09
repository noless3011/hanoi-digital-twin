@echo off
rem Build (Release) and run traffic_ppo. All arguments are passed to the program:
rem   buildnrun.bat                          open the viewer: demand.json (a video clip), choice drivers
rem   buildnrun.bat --seed 3                 other random draws of the drivers (same vehicles)
rem   buildnrun.bat --headless 600           no window: simulate 600 s and print stats
rem   buildnrun.bat other_street.json        use another street file

setlocal
cd /d "%~dp0"

call "%~dp0build.bat" Release
if errorlevel 1 exit /b 1

rem Run from the project root so the program picks up .\street.json (the file you edit).
echo [run] build\bin\traffic_ppo.exe %*
"build\bin\traffic_ppo.exe" %*
exit /b %errorlevel%
