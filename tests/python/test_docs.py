# SPDX-License-Identifier: MIT
"""Follows the manual like a reader: every block of code runs, and prints what the page says.

The pages keep to these rules:

- `sh` blocks run one after the other in one terminal, so `cd` and `activate` last.
- `python` blocks of a page run one after the other in one interpreter.
- A block whose first line is a comment with nothing but a file name is saved under that name.
- A `text` block right after a block that runs is what it prints. `...` stands for anything.
- `<!-- not run: REASON -->` before a block leaves it out. The reasons are listed below.
- An `html` block is opened in Chromium. The next "choose `PHOTO`" says which picture to give it, and
  the next `text` block what its `#answer` then shows.

Nothing is downloaded: git is told that the project's address means this working copy, and pip uses
the packages of the test run.
"""
import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from conftest import ROOT
from test_demo import Quiet, modules  # noqa: F401

PAGES = sorted((ROOT / "docs/manual").glob("*.md"))
REASONS = {"needs PyPI's name", "needs a download", "needs a camera", "needs a GPU", "stays running", "another system", "a pattern"}
FILE = re.compile(r"(?:#|//+|/\*|<!--) ([\w./-]+\.\w+)(?: \*/| -->)?")
NEEDED = ("blood", "clang", "node", "wasm-ld", "git")
DRIVER = """
import contextlib, io, json, sys, traceback
space, real = {"__name__": "__main__"}, sys.stdout
for line in sys.stdin:
    said, failed = io.StringIO(), ""
    with contextlib.redirect_stdout(said):
        try:
            exec(compile(json.loads(line), "<manual>", "exec"), space)
        except BaseException:
            failed = traceback.format_exc()
    print(json.dumps([said.getvalue(), failed]), file=real, flush=True)
"""

BROWSER = """
import { createRequire } from "node:module";
const { chromium } = createRequire(process.env.NODE_PATH + "/")("playwright");
const [address, photo] = process.argv.slice(1);
const browser = await chromium.launch(), page = await browser.newPage(), troubles = [];
page.on("pageerror", (e) => troubles.push(String(e)));
await page.goto(address, { waitUntil: "networkidle" });
await page.setInputFiles("#photo", photo);
await page.waitForFunction(() => document.getElementById("answer").textContent, null, { timeout: 20000 }).catch((e) => troubles.push(String(e)));
if (troubles.length) throw new Error(troubles.join("\\n"));
console.log(await page.locator("#answer").textContent());
await browser.close();
"""


def blocks(page):
    """(language, text, reason it is left out, line) of every block."""
    lines, out, i, before = page.read_text(encoding="utf-8").split("\n"), [], 0, ""
    while i < len(lines):
        if lines[i].startswith("```"):
            start, language = i + 1, lines[i][3:].strip()
            i = lines.index("```", start)
            skip = re.fullmatch(r"<!-- not run: (.+) -->", before)
            out.append((language, "\n".join(lines[start:i]), skip and skip[1], start))
        if lines[i].strip():
            before = lines[i]
        i += 1
    return out


def fits(want, got):
    """Whether `got` is `want`, in which `...` stands for anything."""
    parts = [re.escape(p) for p in want.strip().split("...")]
    return re.fullmatch(".*?".join(parts), got.strip(), re.S) is not None


class Terminal:
    def __init__(self, folder, env):
        self.folder, self.env, self.python = Path(folder), env, None
        self.state = Path(env["DOCS_STATE"])

    def shell(self, text):
        script = f"set -eo pipefail\n{text}\nset +e\npwd > '{self.state}.cwd'\nenv -0 > '{self.state}.env'\n"
        done = subprocess.run(["bash", "-c", script], cwd=self.folder, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert done.returncode == 0, f"{text}\n{done.stdout}{done.stderr}"
        self.folder = Path(Path(f"{self.state}.cwd").read_text().strip())
        self.env = dict(v.split("=", 1) for v in Path(f"{self.state}.env").read_text().split("\0") if "=" in v)
        for home in self.folder.glob(".venv/pyvenv.cfg"):  # torch and numpy come from the test run
            home.write_text(home.read_text().replace("system-site-packages = false", "system-site-packages = true"))
        return done.stdout

    def run_python(self, text):
        if self.python is None:
            self.python = subprocess.Popen(["python", "-c", DRIVER], cwd=self.folder, env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        print(json.dumps(text), file=self.python.stdin, flush=True)
        said, failed = json.loads(self.python.stdout.readline())
        assert not failed, f"{text}\n{failed}"
        return said

    def browse(self, name, photo):
        """What a page shows once it has got a photo."""
        served = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(self.folder)))
        threading.Thread(target=served.serve_forever, daemon=True).start()
        try:
            address = f"http://127.0.0.1:{served.server_port}/{name}"
            done = subprocess.run(["node", "--input-type=module", "-e", BROWSER, address, str(self.folder / photo)], env=self.env, capture_output=True, text=True, timeout=90)
        finally:
            served.shutdown()
        assert done.returncode == 0, done.stderr
        return done.stdout

    def follow(self, page):
        said, opened = None, None
        try:
            for language, text, skipped, line in blocks(page):
                where = f"{page.name}:{line}"
                if skipped:
                    said = None
                    continue
                if language == "text" and opened:
                    after = "\n".join(page.read_text(encoding="utf-8").split("\n")[opened[1]:line])
                    try:
                        said, opened = self.browse(opened[0], re.search(r"choose `([^`]+)`", after)[1]), None
                    except AssertionError as e:
                        raise AssertionError(f"{where}: {e}") from None
                if language == "text":
                    if said is not None:
                        assert fits(text, said), f"{where} says\n{text}\nbut it printed\n{said}"
                    said = None
                    continue
                name = FILE.fullmatch(text.split("\n")[0])
                try:
                    if name:
                        path = self.folder / name[1]
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(text + "\n")
                        said, opened = None, (name[1], line) if language == "html" else opened
                    elif language == "sh":
                        said = self.shell(text)
                    else:
                        assert language == "python", f"a block of {language!r} needs a file name in its first line"
                        said = self.run_python(text)
                except AssertionError as e:
                    raise AssertionError(f"{where}: {e}") from None
            assert opened is None, f"{page.name} doesn't say what {opened[0]} shows"
        finally:
            if self.python:
                self.python.stdin.close()
                self.python.wait()


@pytest.fixture(scope="session")
def installed(modules, tmp_path_factory):  # noqa: F811
    """The terminal of a reader who has followed the page about installing."""
    if missing := [n for n in NEEDED if not shutil.which(n)]:
        pytest.skip(f"needs {', '.join(missing)}")
    home = tmp_path_factory.mktemp("docs")
    origin = home / "origin"

    def git(*args, at=ROOT):
        return subprocess.run(["git", "-C", str(at), *args], check=True, capture_output=True, text=True).stdout

    # What a clone would give if the working copy were committed as it is.
    git("init", "-q", str(origin))
    for name in git("ls-files", "-co", "--exclude-standard").splitlines():
        if (ROOT / name).is_file():
            (origin / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, origin / name)
    git("add", "-A", at=origin)
    heme = git("rev-parse", "HEAD", at=ROOT / "third_party/heme").strip()
    git("update-index", "--add", "--cacheinfo", f"160000,{heme},third_party/heme", at=origin)
    git("-c", "user.name=docs", "-c", "user.email=docs@localhost", "-c", "commit.gpgsign=false", "commit", "-qm", "copy", "--no-verify", at=origin)
    address = re.search(r"url = (\S+)", (ROOT / ".gitmodules").read_text())[1]
    settings = {f"url.{origin}.insteadOf": "https://github.com/welldropp/vein.git",
                f"url.{git('rev-parse', '--absolute-git-dir', at=ROOT / 'third_party/heme').strip()}.insteadOf": address,
                "protocol.file.allow": "always", "advice.detachedHead": "false"}
    env = {k: v for k, v in os.environ.items() if k not in ("VEIN_LIB", "PYTHONPATH", "VIRTUAL_ENV")}
    env |= {"PATH": f"{Path(sys.executable).parent}:{env['PATH']}", "DOCS_STATE": str(home / "state"), "XDG_CACHE_HOME": env.get("XDG_CACHE_HOME") or str(Path.home() / ".cache"),
            "PIP_NO_INDEX": "1", "PIP_NO_BUILD_ISOLATION": "0", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONWARNINGS": "ignore", "NODE_PATH": modules,
            "GIT_CONFIG_COUNT": str(len(settings))}
    for i, (k, v) in enumerate(settings.items()):
        env |= {f"GIT_CONFIG_KEY_{i}": k, f"GIT_CONFIG_VALUE_{i}": v}
    start = Terminal(home, env)
    start.follow(ROOT / "docs/manual/01-installation.md")
    assert start.folder == home / "vein"
    return start


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page(installed, tmp_path, page):
    if page.stem == "01-installation":
        return  # the fixture has just followed it
    Terminal(installed.folder, {**installed.env, "DOCS_STATE": str(tmp_path / "state")}).follow(page)


def test_every_block_is_one_the_tests_understand():
    pages = [*PAGES, ROOT / "docs/SKILL.md"]
    assert len(PAGES) == 9
    for page in pages:
        for language, text, skipped, line in blocks(page):
            assert language in ("sh", "python", "c", "js", "html", "blood", "text"), f"{page.name}:{line}"
            assert skipped is None or skipped in REASONS, f"{page.name}:{line}: {skipped}"


def test_links_lead_somewhere():
    for page in [ROOT / "README.md", *ROOT.glob("docs/**/*.md"), *ROOT.glob("examples/**/*.md"), *ROOT.glob("sdk/**/*.md"), ROOT / "docs/llms.txt"]:
        text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
        for target in re.findall(r"\]\(([^)#\s]+)", text) + re.findall(r'(?:src|href)="([^"#]+)"', text):
            if "://" not in target:
                assert (page.parent / target).exists(), f"{page.relative_to(ROOT)}: {target}"
        for target, title in re.findall(r"\]\(([^)#\s]*)#([^)\s]+)\)", text):
            if "://" not in target:
                other = page.parent / target if target else page
                titles = [re.sub(r"[^\w\- ]", "", t.lower()).strip().replace(" ", "-") for t in re.findall(r"^#+ (.+)$", other.read_text(encoding="utf-8"), re.M)]
                assert title in titles, f"{page.relative_to(ROOT)}: {target}#{title}"


def test_the_reference_is_complete():
    import vein

    page = (ROOT / "docs/manual/07-api-reference.md").read_text(encoding="utf-8")
    functions = set(re.findall(r"^(?:int32_t|uint32_t) (vein_\w+)\(", (ROOT / "sdk/include/vein.h").read_text(), re.M))
    assert len(functions) == 33
    assert set(re.findall(r"^\| `(vein_\w+)`", page, re.M)) == functions
    exported = (ROOT / "sdk/wasm/exports.blood").read_text()
    assert set(re.findall(r"`(vein_\w+)` ●", page)) == set(re.findall(r'@export\("(vein_\w+)"\)', exported))
    for name in vein.__all__:
        assert re.search(rf"`(?:\w+\.)?{name}\b", page), name
    for verb in re.findall(r"^    (\w+) \{$", (ROOT / "sdk/cli/main.blood").read_text(), re.M):
        assert f"`vein {verb.lower()} " in page, verb


def test_the_guides_name_every_page():
    text = (ROOT / "docs/llms.txt").read_text(encoding="utf-8")
    for page in PAGES:
        assert f"(manual/{page.name})" in text
        assert f"({page.name})" in (ROOT / "docs/manual/00-index.md").read_text(encoding="utf-8") or page.name.startswith("00")
