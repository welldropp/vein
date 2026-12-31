# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fails when a component is missing from THIRD_PARTY_LICENSES.md or a file lacks its licence line.

It checks that components are recorded, not that the record is right: read each licence yourself.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTICES = (ROOT / "THIRD_PARTY_LICENSES.md").read_text()
problems = []


def recorded(name: str, where: str) -> None:
    name = {"torch": "PyTorch"}.get(name, name)
    if not re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", NOTICES, re.I):
        problems.append(f"{where}: {name} is not in THIRD_PARTY_LICENSES.md")


for name in re.findall(r'^\s+name: "([^"]+)"', (ROOT / "package.lock").read_text(), re.M):
    recorded(name, "package.lock")
for name in re.findall(r"path = third_party/(\S+)", (ROOT / ".gitmodules").read_text()):
    recorded(name, ".gitmodules")
text = (ROOT / "sdk/python/pyproject.toml").read_text()
for name in re.findall(r'"([A-Za-z][\w-]*)>=', text) + re.findall(r'"([a-z]+)"(?=[,\]])', text.split("[project.optional-dependencies]")[1].split("[tool")[0]):
    if name != "setuptools":
        recorded(name, "pyproject.toml")

files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
for name in files:
    if not name or name.startswith(("third_party/", "image/")) or not (ROOT / name).is_file():
        continue
    path = ROOT / name
    if path.suffix in (".py", ".h", ".c", ".mjs", ".js", ".ts") and not name.startswith("tests/") and not name.endswith(".d.ts"):
        if "SPDX-License-Identifier: MIT OR Apache-2.0" not in path.read_text()[:300]:
            problems.append(f"{name}: no SPDX line")
for name in ("LICENSE-MIT", "LICENSE-APACHE", "image/LICENSE"):
    if not (ROOT / name).is_file():
        problems.append(f"{name} is missing")

print("\n".join(problems) or "licences: every component is recorded")
sys.exit(bool(problems))
