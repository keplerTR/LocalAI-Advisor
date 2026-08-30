"""
Build script to compile LocalAI Advisor into a standalone Windows .EXE
Configures custom application logo, icon, and PyInstaller hooks.
"""

import os
import sys
import subprocess
import shutil

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
MAIN_SCRIPT = os.path.join(SRC_DIR, "main.py")
DIST_DIR = os.path.join(PROJECT_DIR, "dist")
BUILD_DIR = os.path.join(PROJECT_DIR, "build")
ASSETS_DIR = os.path.join(PROJECT_DIR, "assets")
ICON_PATH = os.path.join(ASSETS_DIR, "app_icon.ico")


def build_onefile():
    print("=" * 60)
    print(">> LocalAI Advisor Standalone .EXE Derlemesi Baslatiliyor...")
    print("=" * 60)

    # Ensure logo and icon exist
    if not os.path.exists(ICON_PATH):
        print(">> Logo ve ikon olusturuluyor...")
        subprocess.run([sys.executable, os.path.join(PROJECT_DIR, "generate_logo.py")], cwd=PROJECT_DIR)

    pyinstaller_args = [
        sys.executable,
        "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",                                   # Single standalone portable exe
        "--windowed",                                  # Pure GUI (no console flash)
        "--name", "LocalAI-Advisor",
        "--icon", ICON_PATH,                           # Embed Windows .ico icon
        "--add-data", f"{ASSETS_DIR};assets",          # Bundle assets (logo, icons)
        "--paths", SRC_DIR,
        "--collect-all", "customtkinter",
        "--collect-all", "wmi",
        "--hidden-import", "pynvml",
        "--hidden-import", "win32api",
        "--hidden-import", "win32con",
        "--hidden-import", "win32gui",
        "--hidden-import", "PIL",
        "--hidden-import", "darkdetect",
        "--hidden-import", "ctypes",
        MAIN_SCRIPT,
    ]

    print(f"Calistirilacak komut:\n{' '.join(pyinstaller_args)}\n")
    res = subprocess.run(pyinstaller_args, cwd=PROJECT_DIR)

    if res.returncode == 0:
        exe_path = os.path.join(DIST_DIR, "LocalAI-Advisor.exe")
        print("\n" + "=" * 60)
        print(">> TEK DOSYA (PORTABLE) .EXE BASARIYLA DERLENDI!")
        print(f">> Dosya Yolu: {exe_path}")
        print("=" * 60)
    else:
        print("\n>> Derleme sirasinda bir hata meydana geldi.")
        sys.exit(res.returncode)


if __name__ == "__main__":
    build_onefile()
