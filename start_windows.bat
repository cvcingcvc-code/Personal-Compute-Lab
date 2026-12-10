@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

rem GPU Lab one-click helper (Windows)
rem   start_windows.bat              -> install (minimal) then launch workbench
rem   start_windows.bat install      -> minimal install: torch + numpy/matplotlib/Pillow
rem   start_windows.bat install full -> full install: every verified v0.2 experiment
rem   start_windows.bat start        -> launch only (installs first if .venv is missing)
rem   start_windows.bat test         -> run the self-check suite
rem   start_windows.bat uninstall    -> remove .venv (asks before touching outputs)
rem   start_windows.bat help         -> this text
rem
rem Binds to 127.0.0.1 only. Never opens a public tunnel.

set "MODE=%~1"
set "ARG2=%~2"
if "%MODE%"=="" set "MODE=all"

if /i "%MODE%"=="install"   goto :install
if /i "%MODE%"=="start"     goto :start
if /i "%MODE%"=="test"      goto :test
if /i "%MODE%"=="uninstall" goto :uninstall
if /i "%MODE%"=="all"       goto :install_then_start
if /i "%MODE%"=="help"      goto :help
if /i "%MODE%"=="-h"        goto :help
if /i "%MODE%"=="/?"        goto :help

echo Unknown option: %MODE%
goto :help


:install_then_start
call :do_install minimal
if errorlevel 1 goto :error
goto :do_start


:install
if /i "%ARG2%"=="full" (
    call :do_install full
) else (
    call :do_install minimal
)
if errorlevel 1 goto :error
echo.
echo Install done. Next: start_windows.bat start
goto :eof


:start
if not exist ".venv\Scripts\python.exe" (
    echo No virtual environment found, installing minimal set first...
    call :do_install minimal
    if errorlevel 1 goto :error
)
goto :do_start


:test
if not exist ".venv\Scripts\python.exe" (
    echo No virtual environment found, installing minimal set first...
    call :do_install minimal
    if errorlevel 1 goto :error
)
echo Running self-check suite...
.venv\Scripts\python.exe -m unittest discover -s tests -v
if errorlevel 1 goto :error
echo.
echo All checks passed.
goto :eof


:do_install
set "PROFILE=%~1"
if exist ".venv\Scripts\python.exe" (
    echo [1/2] Virtual environment already exists, reusing it.
) else (
    echo [1/2] Creating virtual environment .venv ...
    python -m venv --system-site-packages .venv
    if errorlevel 1 exit /b 1
)

echo [2/2] Installing dependencies ^(profile: %PROFILE%^) ...
.venv\Scripts\python.exe -m pip install --upgrade pip >nul 2>&1
.venv\Scripts\python.exe -m pip install -r requirements\torch-cu130.txt
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe -m pip install -r requirements\base.txt
if errorlevel 1 exit /b 1

if /i "%PROFILE%"=="full" (
    echo Installing full experiment set ^(pulls rembg / whisper / diffusers / torchvision^) ...
    .venv\Scripts\python.exe -m pip install -r requirements\v02-all.txt
    if errorlevel 1 exit /b 1
) else (
    echo Minimal profile: matrix experiment, hash lab, cost model and workbench work.
    echo Image / speech / diffusion experiments need: start_windows.bat install full
)
exit /b 0


:do_start
echo.
echo Starting workbench on http://127.0.0.1:8765  ^(loopback only^)
echo Close this window or press Ctrl+C to stop.
start "" http://127.0.0.1:8765/
.venv\Scripts\python.exe workbench\server.py
goto :eof


:uninstall
echo This will delete the virtual environment .venv
echo ^(dependencies only - your source files and weights\ are kept^).
set /p "ANSWER=Continue? [y/N] "
if /i not "%ANSWER%"=="y" (
    echo Cancelled. Nothing was deleted.
    goto :eof
)
if exist ".venv" (
    rmdir /s /q ".venv"
    echo Removed .venv
) else (
    echo No .venv to remove.
)
echo.
echo Generated experiment outputs were NOT deleted ^(exp*_outputs, exp*_inputs^).
echo Delete them yourself only after checking they are not the only copy of a
echo measurement you still need.
echo Downloaded models you may also want to remove:
echo   weights\RealESRGAN_x4plus.pth, tools\ollama, %USERPROFILE%\.cache\whisper
goto :eof


:help
echo.
echo GPU Lab one-click helper
echo.
echo   start_windows.bat                install ^(minimal^) then launch workbench
echo   start_windows.bat install        minimal: torch + numpy / matplotlib / Pillow
echo   start_windows.bat install full   full: all verified v0.2 experiments
echo   start_windows.bat start          launch only
echo   start_windows.bat test           run self-check suite
echo   start_windows.bat uninstall      remove .venv
echo.
echo The workbench binds to 127.0.0.1:8765 only and uploads nothing.
goto :eof


:error
echo.
echo Something failed. See TROUBLESHOOTING.md
echo Common causes: no python on PATH, no network, stale proxy variables.
exit /b 1
