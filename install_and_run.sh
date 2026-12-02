#!/usr/bin/env bash
# Install GenoLR into a local virtual environment and start the GUI.
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
. .venv/bin/activate
python -m pip install --upgrade pip >/dev/null
python -m pip install -e . 
python -c "import tkinter" 2>/dev/null || { echo "tkinter missing: install it (e.g. 'sudo apt install python3-tk' or use python.org installer)"; exit 1; }
# Desktop + applications-menu shortcut "GenoLR" (remove with: genolr shortcut --remove)
python -m genolr.cli shortcut || echo "(desktop shortcut could not be created; start GenoLR with ./install_and_run.sh)"
python -m genolr.gui
