@echo off
rem TwinDetector launcher for Windows. Double-click this file.
rem First run: creates the Python environment .venv in this folder and installs the
rem packages of requirements.txt (about 2.5 GB, 5 to 15 minutes, internet needed once).
rem Every run: starts the interface and opens it in the browser.
setlocal
cd /d "%~dp0"
echo TwinDetector launcher
echo folder: %cd%

if exist ".venv\Scripts\python.exe" goto run

set "PY="
for %%V in (3.12 3.11 3.10 3.13 3.14 3.9) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if defined PY goto havepy
python -c "import sys; sys.exit(0 if (3,9) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>&1 && set "PY=python"
:havepy
if not defined PY (
  echo.
  echo No suitable Python found. Install Python 3.12 from https://www.python.org
  echo ^(tick "Add python.exe to PATH"^) and double-click this file again.
  pause
  exit /b 1
)
echo first run: creating the Python environment with %PY%
%PY% -m venv .venv || (echo could not create .venv & pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install --upgrade pip
echo installing the packages ^(about 2.5 GB; this happens only once^)...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo The installation failed; see the messages above and Section 11 of the tutorial.
  echo Remove the folder .venv before trying again.
  pause
  exit /b 1
)

:run
echo starting TwinDetector; your browser opens in a moment.
echo Keep this window open while you work. Close it to stop the tool.
".venv\Scripts\python.exe" twin_gui.py %*
pause
