@echo off
REM Install GenoLR into a local virtual environment and start the GUI.
cd /d "%~dp0"
where python >nul 2>nul || (echo Python 3.9+ is required: https://www.python.org/downloads/ & pause & exit /b 1)
if not exist .venv ( python -m venv .venv )
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -e .
if errorlevel 1 ( echo Installation failed & pause & exit /b 1 )
REM Desktop + Start-menu shortcut "GenoLR" (re-created on every install; remove with: genolr shortcut --remove)
python -m genolr.cli shortcut
python -m genolr.gui
