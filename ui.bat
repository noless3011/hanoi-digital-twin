@echo off
rem Twin control panel: track clips, fit the simulator, keep results. Opens http://127.0.0.1:8765
cd /d "%~dp0"
.venv\Scripts\python.exe -m ui.server %*
