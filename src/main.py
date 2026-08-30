"""
LocalAI Advisor - Main Entry Point
Configured with Windows freeze_support to prevent process spawning loops and ensure clean startup.
"""

import sys
import os
import multiprocessing

# 1. Add src folder to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# 2. Fix Turkish character console encoding if running via CLI
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from gui_app import launch_gui


def main():
    launch_gui()


if __name__ == "__main__":
    # CRITICAL for Windows PyInstaller single-file executables:
    # Prevents infinite child process spawning (fork bombs)
    multiprocessing.freeze_support()
    main()
