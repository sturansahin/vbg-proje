@echo off
cd /d "%~dp0"
if not exist ".venv-carla\Scripts\pythonw.exe" (
    echo CARLA Python ortami bulunamadi. requirements-carla.txt ile Python 3.12 ortamini kurun.
    pause
    exit /b 1
)
start "" /D "%~dp0" ".venv-carla\Scripts\pythonw.exe" autonomy\dashboard.py --open --log-file logs\panel.log
