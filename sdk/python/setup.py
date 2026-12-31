# SPDX-License-Identifier: MIT
"""Builds a wheel around a libvein that is already compiled:

    blood build vein.native --emit cdylib -o build/libvein.so       # libvein.dylib on macOS
    pip wheel --no-deps -w build/wheels sdk/python

`VEIN_LIB` names a library elsewhere. `VEIN_DIST_NAME=vein-cv` gives the same package that name,
for an index on which `vein` belongs to somebody else; the import stays `vein`. The wheel works with
every Python 3 from 3.9 on, because the library doesn't use Python's own interface.
"""
import os
import platform
import re
import shutil
import struct
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parents[2]
NAME = "libvein.dylib" if sys.platform == "darwin" else "libvein.so"
DIST = os.environ.get("VEIN_DIST_NAME") or "vein"
if DIST not in ("vein", "vein-cv"):
    raise SystemExit("VEIN_DIST_NAME must be vein or vein-cv")
LIBRARY = Path(os.environ.get("VEIN_LIB") or ROOT / "build" / NAME)


def oldest_glibc(library: bytes) -> "tuple[int, int]":
    """The newest version of a symbol the library asks glibc for."""
    found = [(int(a), int(b)) for a, b in re.findall(rb"GLIBC_(\d+)\.(\d+)", library)]
    # Before 2.17 there are no manylinux names of this form.
    return max(found + [(2, 17)])


def oldest_macos(library: bytes) -> "tuple[int, int]":
    """The oldest system that a 64-bit Mach-O file says it runs on."""
    magic, _, _, _, commands = struct.unpack_from("<5I", library)
    if magic != 0xFEEDFACF:
        raise SystemExit("the library must be a 64-bit Mach-O file for one processor")
    at = 32
    for _ in range(commands):
        command, size = struct.unpack_from("<2I", library, at)
        if command == 0x32:  # LC_BUILD_VERSION
            version = struct.unpack_from("<I", library, at + 12)[0]
            return version >> 16, version >> 8 & 255
        at += size
    raise SystemExit("the library doesn't say which macOS it needs")


def platform_tag() -> str:
    library = LIBRARY.read_bytes()
    if sys.platform == "darwin":
        major, minor = oldest_macos(library)
        # From 11 on, pip only knows whole versions. Rounding down would promise too much.
        if major >= 11:
            major, minor = major + (minor > 0), 0
        return f"macosx_{major}_{minor}_{platform.machine()}"
    return "manylinux_{}_{}_{}".format(*oldest_glibc(library), platform.machine())


def notices() -> "list[Path]":
    """Licence files that must go with the library, those of the compiler's runtime included."""
    compiler = shutil.which("blood")
    if not compiler:
        raise SystemExit("needs `blood` on the PATH, for the licence files that come with it")
    home = next((d for d in Path(compiler).resolve().parents if (d / "THIRD-PARTY-NOTICES.md").is_file()), None)
    if home is None:
        raise SystemExit("can't find the licence files of Blood next to the compiler")
    return [ROOT / "LICENSE", ROOT / "THIRD_PARTY_LICENSES.md"] + [
        home / n for n in ("LICENSE", "THIRD-PARTY-NOTICES.md", "UNICODE-LICENSE.txt")]


class Build(build_py):
    def run(self) -> None:
        super().run()
        if self.editable_mode:
            return
        if not LIBRARY.is_file():
            raise SystemExit(f"{LIBRARY} is missing; build it first, as setup.py says")
        package = Path(self.build_lib) / "vein"
        shutil.copy(LIBRARY, package / NAME)
        (package / "licenses").mkdir(exist_ok=True)
        for f in notices():
            shutil.copy(f, package / "licenses" / (f.name if f.parent == ROOT else f"blood-{f.name}"))


class Compiled(Distribution):
    def parse_config_files(self, *args, **kwargs) -> None:
        super().parse_config_files(*args, **kwargs)
        self.metadata.name = DIST

    def has_ext_modules(self) -> bool:
        return True


class Wheel(bdist_wheel):
    def get_tag(self):
        return "py3", "none", platform_tag()


setup(
    distclass=Compiled,
    cmdclass={"build_py": Build, "bdist_wheel": Wheel},
    options={"build": {"build_base": str(ROOT / "build" / "python")}},
)
