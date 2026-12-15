#!/bin/bash
# TwinDetector launcher for macOS and Linux.
# Double-click this file (macOS) or run "bash Start-TwinDetector.command" (Linux).
# First run: creates the Python environment .venv in this folder and installs the
# packages of requirements.txt (about 2.5 GB, 5 to 15 minutes, internet needed once).
# Every run: starts the interface and opens it in the browser.
cd "$(dirname "$0")" || exit 1
echo "TwinDetector launcher"
echo "folder: $(pwd)"

if [ ! -x .venv/bin/python ]; then
  PY=""
  for c in python3.12 python3.11 python3.10 python3.13 python3.14 python3.9 python3 /usr/bin/python3; do
    if command -v "$c" >/dev/null 2>&1; then
      v=$("$c" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null) || continue
      case "$v" in
        3.9|3.10|3.11|3.12) PY="$c"; break ;;
        3.13|3.14)
          # PyTorch has no build for Python 3.13+ on Intel Macs; prefer an older Python there
          if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "x86_64" ]; then continue; fi
          PY="$c"; break ;;
      esac
    fi
  done
  if [ -z "$PY" ]; then
    echo
    echo "No suitable Python found. Install Python 3.9 to 3.12 from https://www.python.org"
    echo "(or Python 3.13/3.14 on Apple silicon, Linux) and double-click this file again."
    read -r -p "Press Enter to close." _
    exit 1
  fi
  echo "first run: creating the Python environment with $PY ($("$PY" --version 2>&1))"
  "$PY" -m venv .venv || { echo "could not create .venv"; read -r -p "Press Enter to close." _; exit 1; }
  # keep the 2.5 GB environment out of cloud sync (Dropbox, iCloud); harmless elsewhere
  if [ "$(uname -s)" = "Darwin" ]; then
    xattr -w com.dropbox.ignored 1 .venv 2>/dev/null
    xattr -w 'com.apple.fileprovider.ignore#P' 1 .venv 2>/dev/null
  fi
  .venv/bin/python -m pip install --upgrade pip
  echo "installing the packages (about 2.5 GB; this happens only once)..."
  if ! .venv/bin/python -m pip install -r requirements.txt; then
    echo
    echo "The installation failed; see the messages above and Section 11 of the tutorial."
    echo "Remove the folder .venv before trying again."
    read -r -p "Press Enter to close." _
    exit 1
  fi
fi

echo "starting TwinDetector; your browser opens in a moment."
echo "Keep this window open while you work. Close it to stop the tool."
exec .venv/bin/python twin_gui.py "$@"
