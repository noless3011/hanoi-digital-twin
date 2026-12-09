@echo off
rem Build (Release) and train the neural drivers with PPO. Arguments go to the program.
rem   train.bat                                  use train.json -> runs\baseline\
rem   train.bat experiments\fast.json            another config (copy train.json to start one)
rem   train.bat train.json --iterations 50       config plus command-line overrides:
rem                                                --iterations N  --seed N  --out DIR  --nn-load FILE
rem                                                --train-worlds N  --train-steps N  --train-rate R  --lr X
rem   train.bat 300                              built-in defaults (no config), 300 iterations
rem Each run folder gets policy.bin, train_log.csv and config.json (the full resolved config).
rem Watch a run:  buildnrun.bat --run runs\baseline

setlocal
cd /d "%~dp0"

call "%~dp0build.bat" Release
if errorlevel 1 exit /b 1

if "%~1"=="" (
    "build\bin\traffic_ppo.exe" --train train.json
) else (
    "build\bin\traffic_ppo.exe" --train %*
)
exit /b %errorlevel%
