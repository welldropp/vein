// SPDX-License-Identifier: MIT
// Runs the model away from the page, so that the page never stands still.
import { instantiate } from "../vein.mjs";

const WASM = new URL("../../../build/vein.wasm", import.meta.url);
let vein, model, video;

async function load(file) {
  if (!vein) {
    const answer = await fetch(WASM);
    if (!answer.ok) throw new Error("build/vein.wasm is missing; README.md says how to build it");
    vein = await instantiate(await answer.arrayBuffer());
  }
  const next = vein.load(new Uint8Array(file));
  video?.free();
  model?.free();
  model = next;
  video = model.video({ follow: true });
  return { input: model.inputShape, labels: model.labels.length, detects: model.postprocess.startsWith("fcos") };
}

function look({ data, width, height, lowest, moving }) {
  const start = performance.now();
  const picture = { data: new Uint8ClampedArray(data), width, height };
  const items = moving ? video.next(picture, lowest) : model.predict(picture, { minScore: lowest });
  return { items, ms: performance.now() - start };
}

onmessage = async ({ data: { id, kind, ...rest } }) => {
  try {
    postMessage({ id, value: kind === "load" ? await load(rest.file) : look(rest) });
  } catch (e) {
    postMessage({ id, error: e.message });
  }
};
