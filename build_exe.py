"""
Build Automation Script for LocalAI Advisor
Compiles LocalAI Advisor into a standalone, portable Windows .exe using PyInstaller.
"""

import os
import sys
import subprocess

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
ASSETS_DIR = os.path.join(PROJECT_DIR, "assets")
MAIN_PY = os.path.join(SRC_DIR, "main.py")
ICON_ICO = os.path.join(ASSETS_DIR, "app_icon.ico")


def build_executable():
    print("=" * 60)
    print(">> Starting LocalAI Advisor Standalone .EXE Compilation...")
    print("=" * 60)

    # Ensure icon exists
    if not os.path.exists(ICON_ICO):
        print(">> Generating application icons...")
        subprocess.run([sys.executable, os.path.join(PROJECT_DIR, "generate_logo.py")], check=True)

    VERSION_FILE = os.path.join(PROJECT_DIR, "version_info.txt")

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--noupx",
        "--name",
        "LocalAI-Advisor",
        "--icon",
        ICON_ICO,
        "--version-file",
        VERSION_FILE,
        "--add-data",
        f"{ASSETS_DIR};assets",
        "--paths",
        SRC_DIR,
        "--collect-all",
        "customtkinter",
        "--collect-all",
        "wmi",
        "--hidden-import",
        "pynvml",
        "--hidden-import",
        "win32api",
        "--hidden-import",
        "win32con",
        "--hidden-import",
        "win32gui",
        "--hidden-import",
        "PIL",
        "--hidden-import",
        "darkdetect",
        MAIN_PY,
    ]

    print("Executing command:")
    print(" ".join(cmd))
    print("\n")

    subprocess.run(cmd, cwd=PROJECT_DIR, check=True)

    dist_exe = os.path.join(PROJECT_DIR, "dist", "LocalAI-Advisor.exe")
    if os.path.exists(dist_exe):
        size_mb = os.path.getsize(dist_exe) / (1024 * 1024)
        print("\n" + "=" * 60)
        print(">> STANDALONE (PORTABLE) .EXE COMPILED SUCCESSFULLY!")
        print(f">> Executable Path: {dist_exe}")
        print(f">> Executable Size: {size_mb:.2f} MB")
        print("=" * 60)


if __name__ == "__main__":
    build_executable()
