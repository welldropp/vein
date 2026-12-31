# 6. WebAssembly

`vein.wasm` runs models in browsers and in Node.js. It is under 500,000 bytes, detection and tracking included, needs no other files than `vein.mjs`, and sends nothing anywhere.

You need `build/vein.wasm` from [step 7 of the installation](01-installation.md#7-build-the-webassembly-module).

## 1. A model

The module reads safetensors and `.vein` files. Turn others into one of these first with `build/vein export`.

```sh
python examples/shapes.py build/shapes
build/vein train build/shapes/sorted build/kinds.safetensors --net mobilenet_v2 --size 64 --epochs 25 --batch 8 --rate 0.003
```

This makes pictures of red boxes and blue bars, and a small network that tells them apart.

## 2. In Node.js

JavaScript has to decode the picture; a browser does that by itself. Here we make the pixels: a blue bar on grey.

```js
// build/node.mjs
import { readFileSync } from "node:fs";
import { instantiate } from "../sdk/wasm/vein.mjs";

const vein = await instantiate(readFileSync("build/vein.wasm"));
const net = vein.load(readFileSync("build/kinds.safetensors"));
console.log(net.inputShape, net.labels);

const width = 160, height = 120, data = new Uint8Array(width * height * 3).fill(110);
for (let y = 50; y < 72; y++)
  for (let x = 40; x < 96; x++) data.set([30, 60, 230], (y * width + x) * 3);

const [best] = net.predict({ data, width, height });
console.log(best.label);
net.free();
```

```sh
node build/node.mjs
```

```text
[ 64, 64, 3 ] [ 'bar', 'box' ]
bar
```

`data` may hold RGB or RGBA. For a detector, `best.box` is `[left, top, right, bottom]` in pixels of the picture.

## 3. In a web page

```html
<!-- build/page.html -->
<!doctype html>
<meta charset="utf-8">
<input type="file" id="photo" accept="image/*">
<p id="answer"></p>
<script type="module">
  import { instantiate } from "../sdk/wasm/vein.mjs";

  const bytes = async (url) => new Uint8Array(await (await fetch(url)).arrayBuffer());
  const vein = await instantiate(await bytes("vein.wasm"));
  const net = vein.load(await bytes("kinds.safetensors"));

  photo.onchange = async () => {
    const picture = await createImageBitmap(photo.files[0]);
    const canvas = new OffscreenCanvas(picture.width, picture.height).getContext("2d");
    canvas.drawImage(picture, 0, 0);
    const [best] = net.predict(canvas.getImageData(0, 0, picture.width, picture.height));
    answer.textContent = `${best.label} ${best.score.toFixed(2)}`;
  };
</script>
```

Pages opened as files can't load modules, so serve the folder:

<!-- not run: stays running -->
```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

Open <http://127.0.0.1:8000/build/page.html> and choose `build/shapes/sorted/box/000.png`. The page shows:

```text
box ...
```

[Page 2](02-quickstart.md#5-in-the-browser) has the same for a detector, with frames around the objects.

## 4. Video from a camera

A video keeps its buffers from frame to frame and can number the objects:

<!-- not run: needs a camera -->
```js
const video = net.video({ follow: true });
function frame() {
  canvas.drawImage(camera, 0, 0);
  for (const { track, label, box } of video.next(canvas.getImageData(0, 0, width, height), 0.4)) draw(track, label, box);
  requestAnimationFrame(frame);
}
```

[`sdk/wasm/demo`](../../sdk/wasm/demo/README.md) is the whole program: camera, drawing, and a worker that keeps the page responsive.

## 5. Put it on your site

Copy three files: `vein.wasm`, `sdk/wasm/vein.mjs` and your model. Then:

- **Compress** `vein.wasm` with gzip or Brotli on the server.
- **Security policy**: a page with a Content-Security-Policy needs `script-src 'self' 'wasm-unsafe-eval'`.
- **Run it in a worker.** `predict` blocks the thread it runs on. One picture takes from 20 ms to over a second, depending on the network; see [BENCHMARKS.md](../BENCHMARKS.md).
- **Store the model as `f16`** to halve the download: `build/vein export m.safetensors small.safetensors --kind f16`.

## Limits

- One thread, 128-bit SIMD. Any browser from 2023 on has that. Only Chromium is tested.
- No training, no ONNX or GGUF files, and no decoding of picture files.
- A model needs about twice its file size in memory while it loads.

## If something goes wrong

| You see | Do this |
|---|---|
| `CompileError` in the browser | The server sent an error page instead of the module; look at the network tab |
| `VeinError` with status -4 | The model file has no `vein.graph` or no `vein.pre`. Export it with `preprocess` |
| `VeinError` with status -7 | Not safetensors or `.vein`. Use `build/vein export` |
| A page that freezes | Use a worker, or a smaller network |

Next: [Reference](07-api-reference.md)
