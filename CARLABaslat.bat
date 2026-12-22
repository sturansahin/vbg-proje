@echo off
cd /d "%~dp0"
if not defined CARLA_ROOT if exist "%USERPROFILE%\CARLA\0.9.16\CarlaUE4.exe" set "CARLA_ROOT=%USERPROFILE%\CARLA\0.9.16"
if not defined CARLA_ROOT set "CARLA_ROOT=%~dp0simulator\CARLA_0.9.16"
if not exist "%CARLA_ROOT%\CarlaUE4.exe" (
    echo CARLA 0.9.16 sunucu paketi bulunamadi.
    echo CARLA_ROOT degiskenini paket klasorune ayarlayin.
    echo Resmi paket: https://github.com/carla-simulator/carla/releases/tag/0.9.16
    pause
    exit /b 1
)
start "CARLA 0.9.16" /D "%CARLA_ROOT%" "%CARLA_ROOT%\CarlaUE4.exe" -quality-level=Low -ResX=960 -ResY=540 -windowed -carla-rpc-port=2000
