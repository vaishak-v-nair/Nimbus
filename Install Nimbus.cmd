@echo off
rem Double-click this in the unpacked download. It installs for you only, needs no
rem administrator rights, and everything it does is readable in install.ps1.
title Install Nimbus
if not exist "%~dp0install.ps1" (
  echo Unpack the whole zip first: right-click it and choose Extract All. Then try again.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"
if errorlevel 1 echo. & echo Nimbus was not installed. The reason is above.
pause
