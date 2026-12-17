# -*- coding: utf-8 -*-
"""
Build ARGOS with PyInstaller — Windows, macOS and Linux.

The ARGOS source code is in the src/ folder; this script stays at the
root of the repository and writes build/, dist/ and package/ here.

Usage (from this folder, in the Python environment that runs ARGOS):
    python build.py                 build for the current system
    python build.py --console       keep a console window (debugging)
    python build.py --onedir        folder instead of a single file
    python build.py --package       also make a .zip / .tar.gz to share
                                    (used by GitHub Actions)

Result:
    Windows : dist/ARGOS.exe
    macOS   : dist/ARGOS.app
    Linux   : dist/ARGOS
"""

import argparse
import glob
import os
import platform
import shutil
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")          # ARGOS modules + logo
NAME = "ARGOS"
ICON = os.path.join(SRC, "ARGOS_logo.ico")
LOGO_PNG = os.path.join(SRC, "ARGOS_logo.png")

# Files of the src folder that are not ARGOS modules
NOT_MODULES = {"build", "check_libs"}

# Installed in the environment but not used by ARGOS. PyInstaller refuses
# to bundle two Qt bindings (PyQt5 + PySide6...) in the same application.
EXCLUDES = [
    "PySide6", "PySide2", "PyQt6", "shiboken6", "shiboken2",
    "tkinter", "_tkinter",
    "IPython", "ipykernel", "jupyter_client", "jupyter_core", "notebook",
    "jedi", "parso", "zmq",
    "pkg_resources",
    "build", "check_libs",
]

# Imported by pandas only when reading / writing Excel files
EXTRA_HIDDEN = ["openpyxl", "xlrd"]


def system_label():
    """'windows', 'mac-apple-silicon', 'mac-intel' or 'linux'."""
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return ("mac-apple-silicon" if platform.machine() == "arm64"
                else "mac-intel")
    return "linux"


def local_modules():
    """Every ARGOS .py module of the src folder (imported inside
    functions, so PyInstaller is told about them explicitly)."""
    names = []
    for path in sorted(glob.glob(os.path.join(SRC, "*.py"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if name not in NOT_MODULES and name != NAME:
            names.append(name)
    return names


def pyinstaller_args(onedir, console):
    sep = os.pathsep            # ';' on Windows, ':' elsewhere
    is_mac = sys.platform == "darwin"

    # macOS: an .app is a folder anyway, and --onefile + .app is
    # deprecated by PyInstaller -> always onedir there.
    mode = "--onedir" if (onedir or is_mac) else "--onefile"

    args = [
        "--noconfirm", "--clean", mode,
        "--console" if console else "--windowed",
        "--name", NAME,
        # build/dist stay at the root of the repository, not in src/
        "--distpath", os.path.join(HERE, "dist"),
        "--workpath", os.path.join(HERE, "build"),
        "--specpath", os.path.join(HERE, "build"),
        "--paths", SRC,
        "--add-data", f"{ICON}{sep}.",
    ]
    if os.path.exists(LOGO_PNG):
        args += ["--add-data", f"{LOGO_PNG}{sep}."]
    if not sys.platform.startswith("linux"):
        args += ["--icon", ICON]       # .ico converted to .icns on macOS
    if is_mac:
        args += ["--osx-bundle-identifier", "fr.argos.software"]

    for module in EXTRA_HIDDEN + local_modules():
        args += ["--hidden-import", module]
    for module in EXCLUDES:
        args += ["--exclude-module", module]

    args.append(os.path.join(SRC, "ARGOS.py"))
    return args


def package():
    """Put the result in package/ as one archive per system."""
    label = system_label()
    out = os.path.join(HERE, "package")
    os.makedirs(out, exist_ok=True)
    dist = os.path.join(HERE, "dist")

    if sys.platform == "darwin":
        # ditto keeps the links and permissions inside the .app
        target = os.path.join(out, f"{NAME}-{label}.zip")
        subprocess.check_call(["ditto", "-c", "-k", "--keepParent",
                               os.path.join(dist, f"{NAME}.app"), target])
    elif sys.platform.startswith("win"):
        target = shutil.make_archive(
            os.path.join(out, f"{NAME}-{label}"), "zip", dist)
    else:
        # tar.gz keeps the "executable" permission of the Linux program
        target = os.path.join(out, f"{NAME}-{label}.tar.gz")
        with tarfile.open(target, "w:gz") as tar:
            for entry in os.listdir(dist):
                tar.add(os.path.join(dist, entry), arcname=entry)
    print("Package:", target)


def main():
    parser = argparse.ArgumentParser(description="Build ARGOS")
    parser.add_argument("--onedir", action="store_true",
                        help="folder instead of a single file")
    parser.add_argument("--console", action="store_true",
                        help="keep a console window")
    parser.add_argument("--package", action="store_true",
                        help="make a .zip / .tar.gz in package/")
    opts = parser.parse_args()

    if not os.path.exists(os.path.join(SRC, "ARGOS.py")):
        sys.exit(f"ARGOS.py not found in {SRC}: the code must be in src/")
    os.chdir(HERE)
    args = pyinstaller_args(opts.onedir, opts.console)
    print("Building for:", system_label())
    subprocess.check_call([sys.executable, "-m", "PyInstaller", *args])

    if opts.package:
        package()
    print("Done: see the dist folder.")


if __name__ == "__main__":
    main()
