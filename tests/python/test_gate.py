# SPDX-License-Identifier: MIT
"""One photo gives the same detections from C, Python, WebAssembly and the command line."""
import json
import shutil
import subprocess

import numpy as np
import pytest
import vein
from conftest import ROOT
from tiny import KINDS, png, scene

SCRIPT = """
import { readFileSync } from "node:fs";
import { instantiate } from "%s";
const [wasm, model, pixels] = process.argv.slice(2, 5).map((p) => readFileSync(p));
const [width, height] = process.argv.slice(5).map(Number);
const net = (await instantiate(wasm)).load(model);
console.log(JSON.stringify(net.predict({ data: pixels, width, height })));
"""


@pytest.fixture(scope="module")
def answers(lib, built, wasm, cli, detector, tmp_path_factory):
    """Rows of score, class and box for one photo, from each of the four."""
    out = tmp_path_factory.mktemp("gate")
    model, photo = out / "m.safetensors", out / "photo.png"
    rgb, truth = scene(3)
    model.write_bytes(detector)
    photo.write_bytes(png(rgb))
    rows = {}

    with lib.load(model) as m:
        found = m.predict(photo)
        rows["python"] = [(a.score, a.class_id, *a.box) for a in found]

    program = out / "detect"
    subprocess.run([shutil.which("clang") or "cc", "-Wall", "-Wextra", "-Werror", "-std=c99", f"-I{ROOT}/sdk/include",
                    ROOT / "examples/c/detect.c", built[1], f"-Wl,-rpath,{built[1].parent}", "-o", program], check=True)
    said = subprocess.run([program, model, photo], check=True, capture_output=True, text=True).stdout
    rows["c"] = [tuple(map(float, line.split())) for line in said.splitlines()]
    assert subprocess.run([program, photo, photo], capture_output=True).returncode == 1

    (out / "pixels").write_bytes(rgb.tobytes())
    (out / "t.mjs").write_text(SCRIPT % (ROOT / "sdk/wasm/vein.mjs"))
    said = subprocess.run(["node", out / "t.mjs", wasm, model, out / "pixels", str(rgb.shape[1]), str(rgb.shape[0])],
                          check=True, capture_output=True, text=True).stdout
    rows["wasm"] = [(a["score"], a["classId"], *a["box"]) for a in json.loads(said)]

    said = json.loads(cli("predict", "--json", model, photo))
    assert [a["label"] for a in said["answers"]] == [KINDS[a["class"]] for a in said["answers"]]
    rows["cli"] = [(a["score"], a["class"], *a["box"]) for a in said["answers"]]
    return rows, truth


def test_the_answers_are_right(answers):
    rows, truth = answers
    best = {c: next(r for r in rows["python"] if r[1] == c) for c in range(len(KINDS))}
    for *box, c in truth:
        assert np.abs(np.array(best[int(c)][2:]) - box).max() < 8


@pytest.mark.parametrize("other", ["c", "wasm", "cli"])
def test_every_way_gives_the_same(answers, other):
    ours, theirs = np.array(answers[0]["python"]), np.array(answers[0][other])
    assert len(ours) >= 2 and ours.shape == theirs.shape
    assert np.array_equal(ours[:, 1], theirs[:, 1])
    assert np.abs(ours[:, 0] - theirs[:, 0]).max() < 1e-5
    # Boxes are in pixels; float32 holds a coordinate near 160 to about 1e-5.
    assert np.abs(ours[:, 2:] - theirs[:, 2:]).max() < 1e-4
    if other in ("c", "cli"):  # the same machine code
        assert np.array_equal(ours.astype(np.float32), theirs.astype(np.float32))
