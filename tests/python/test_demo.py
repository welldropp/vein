# SPDX-License-Identifier: MIT
"""The browser demo, in Chromium with a made-up camera."""
import functools
import http.server
import json
import os
import shutil
import subprocess
import threading

import numpy as np
import pytest
from conftest import ROOT
from tiny import KINDS, png, scene

SCRIPT = """
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
const { chromium } = createRequire(process.env.NODE_PATH + "/")("playwright");
const [port, model, photo, camera, picture] = process.argv.slice(2);
const browser = await chromium.launch({ args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-video-capture=${camera}`] });
const context = await browser.newContext({ viewport: { width: 420, height: 900 } });
await context.grantPermissions(["camera"]);
const page = await context.newPage();
const troubles = [], elsewhere = [];
page.on("pageerror", (e) => troubles.push(String(e)));
page.on("console", (m) => m.type() === "error" && troubles.push(m.text()));
page.on("request", (r) => { if (!r.url().startsWith(`http://127.0.0.1:${port}/`) || r.method() !== "GET") elsewhere.push(r.url()); });
await page.goto(`http://127.0.0.1:${port}/sdk/wasm/demo/`);
const state = page.locator("#state"), names = () => page.locator("#answers li").allInnerTexts();
await page.setInputFiles("#model", { name: "bad.safetensors", mimeType: "", buffer: Buffer.from("not a model") });
await page.waitForFunction(() => document.getElementById("state").textContent.includes("didn't work"));
await page.setInputFiles("#model", model);
await page.waitForFunction(() => document.getElementById("state").textContent.startsWith("Ready"));
const ready = await state.textContent();
await page.setInputFiles("#photo", photo);
await page.waitForFunction(() => document.querySelectorAll("#answers li").length > 0);
const still = await names();
await page.click("#camera");
await page.waitForFunction(() => /#\\d/.test(document.getElementById("answers").textContent));
const moving = await names();
await page.screenshot({ path: picture });
const wide = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
await page.click("#camera");
const button = await page.locator("#camera").textContent();
await browser.close();
console.log(JSON.stringify({ ready, still, moving, wide, button, troubles, elsewhere }));
"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript"}

    def log_message(self, *_):
        pass


def camera(rgb, path):
    """The same frame over and over, as the YUV4MPEG file Chromium's fake camera reads."""
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    y = 16 + 0.257 * r + 0.504 * g + 0.098 * b
    u = 128 - 0.148 * r - 0.291 * g + 0.439 * b
    v = 128 + 0.439 * r - 0.368 * g - 0.071 * b
    planes = [y, *(p.reshape(p.shape[0] // 2, 2, -1, 2).mean((1, 3)) for p in (u, v))]
    frame = b"FRAME\n" + b"".join(p.round().astype(np.uint8).tobytes() for p in planes)
    path.write_bytes(b"YUV4MPEG2 W%d H%d F30:1 Ip A1:1 C420jpeg\n" % (rgb.shape[1], rgb.shape[0]) + frame * 10)


@pytest.fixture(scope="session")
def modules():
    """Where Node finds Playwright."""
    path = os.environ.get("NODE_PATH") or subprocess.run(["npm", "root", "-g"], capture_output=True, text=True).stdout.strip()
    if not path or not os.path.isdir(os.path.join(path, "playwright")):
        pytest.skip("needs Playwright")
    return path


def test_demo(wasm, detector, modules, tmp_path):
    shutil.copytree(ROOT / "sdk/wasm", tmp_path / "sdk/wasm")
    (tmp_path / "build").mkdir()
    shutil.copy(wasm, tmp_path / "build/vein.wasm")
    rgb, _ = scene(3)
    (tmp_path / "m.safetensors").write_bytes(detector)
    (tmp_path / "photo.png").write_bytes(png(rgb))
    camera(rgb, tmp_path / "camera.y4m")
    (tmp_path / "t.mjs").write_text(SCRIPT)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=tmp_path))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        run = subprocess.run(["node", tmp_path / "t.mjs", str(server.server_port), *(tmp_path / f for f in ("m.safetensors", "photo.png", "camera.y4m", "page.png"))],
                             capture_output=True, text=True, timeout=120, env={**os.environ, "NODE_PATH": modules})
    finally:
        server.shutdown()
    assert run.returncode == 0, run.stderr
    said = json.loads(run.stdout)
    assert said["ready"] == "Ready: finds objects, 128 x 128 input, 2 classes."
    for name in KINDS:
        assert any(row.startswith(name) for row in said["still"]) and any(row.startswith(name + " #") for row in said["moving"])
    assert not said["wide"] and said["button"] == "Start camera"
    assert said["troubles"] == [] and said["elsewhere"] == []
