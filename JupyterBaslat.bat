@echo off
cd /d "%~dp0"
set "VIRTUAL_ENV=%~dp0.venv"
set "PATH=%~dp0.venv\Scripts;%PATH%"
set "JUPYTER_CONFIG_DIR=%~dp0.venv\jupyter-config"
set "JUPYTER_DATA_DIR=%~dp0.venv\jupyter-data"
set "JUPYTER_RUNTIME_DIR=%~dp0.venv\jupyter-runtime"
set "IPYTHONDIR=%~dp0.venv\ipython"
set "MPLCONFIGDIR=%~dp0.venv\matplotlib"
".venv\Scripts\python.exe" -m jupyterlab
if errorlevel 1 pause
