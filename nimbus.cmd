@echo off
setlocal
set "APP=%~dp0"
set PYTHONUTF8=1
rem update and uninstall replace this very file while it runs. cmd reads a bracketed
rem block whole before running it, so nothing is read from the file afterwards.
if exist "%APP%.installed.json" (
  if /i "%~1"=="update" (powershell -NoProfile -ExecutionPolicy Bypass -File "%APP%install.ps1" -Dir "%APP%.." & exit /b)
  if /i "%~1"=="uninstall" (cd /d "%SystemRoot%" & powershell -NoProfile -ExecutionPolicy Bypass -File "%APP%install.ps1" -Uninstall -Dir "%APP%.." & pause & exit /b)
  cd /d "%APP%"
  ".venv\Scripts\python.exe" -m nimbus %*
  exit /b
)
rem A developer's checkout: uv keeps the libraries matched to the code - except where the
rem training libraries were added (scripts/setup_training.py). They need older versions of
rem some of the same libraries, so matching would break them without a word.
set "SYNC="
if exist "%APP%.venv\Lib\site-packages\trl" set "SYNC=--no-sync"
if /i "%~1"=="update" (git -C "%APP%." pull --ff-only & (if defined SYNC echo Libraries were left as they are, because the training ones are installed.) & exit /b)
if /i "%~1"=="uninstall" (echo This is a source checkout. Delete the folder to remove it. & exit /b 1)
cd /d "%APP%"
uv run --quiet %SYNC% python -m nimbus %*
