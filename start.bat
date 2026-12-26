@echo off
setlocal
title Titli (तितली) — Sarvam AI Pan-Indian Voice Agent
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch.ps1" -Show %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [Titli] Exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
