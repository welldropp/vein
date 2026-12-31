// SPDX-License-Identifier: MIT
const get = (id) => document.getElementById(id);
const canvas = get("view"), state = get("state"), answers = get("answers"), button = get("camera");
const pen = canvas.getContext("2d", { willReadFrequently: true });
const worker = new Worker(new URL("worker.mjs", import.meta.url), { type: "module" });
const waiting = new Map();
let last = 0, detects = false, stream = null;

worker.onmessage = ({ data: { id, value, error } }) => {
  const { resolve, reject } = waiting.get(id);
  waiting.delete(id);
  if (error) reject(new Error(error));
  else resolve(value);
};
const ask = (message, moved) => new Promise((resolve, reject) => {
  waiting.set(++last, { resolve, reject });
  worker.postMessage({ id: last, ...message }, moved);
});

const lowest = () => Number(get("lowest").value);
const colour = (n) => `hsl(${(n * 137) % 360} 90% 60%)`;

function draw(items) {
  const size = Math.max(14, canvas.width / 40);
  pen.lineWidth = size / 6;
  pen.font = `${size}px system-ui, sans-serif`;
  pen.textBaseline = "top";
  answers.replaceChildren(...items.slice(0, detects ? 10 : 5).map((a) => {
    const row = document.createElement("li"), name = document.createElement("span"), score = document.createElement("span");
    name.textContent = (a.label || `class ${a.classId}`) + (a.track ? ` #${a.track}` : "");
    score.textContent = a.score.toFixed(2);
    row.append(name, score);
    return row;
  }));
  if (!detects) return;
  for (const a of items) {
    const [x0, y0, x1, y1] = a.box, name = a.label || `class ${a.classId}`;
    pen.strokeStyle = pen.fillStyle = colour(a.classId);
    pen.strokeRect(x0, y0, x1 - x0, y1 - y0);
    pen.fillRect(x0, y0, pen.measureText(name).width + size / 2, size * 1.25);
    pen.fillStyle = "#000";
    pen.fillText(name, x0 + size / 4, y0 + size / 8);
  }
}

/** Shows one picture of `source` with what is on it. */
async function show(source, width, height, moving) {
  const own = document.createElement("canvas");
  own.width = width;
  own.height = height;
  const at = own.getContext("2d", { willReadFrequently: true });
  at.drawImage(source, 0, 0, width, height);
  const { data } = at.getImageData(0, 0, width, height);
  const { items, ms } = await ask({ kind: "look", data: data.buffer, width, height, lowest: lowest(), moving }, [data.buffer]);
  canvas.width = width;
  canvas.height = height;
  canvas.style.aspectRatio = `${width} / ${height}`;
  pen.drawImage(own, 0, 0);
  draw(items);
  state.textContent = `${ms.toFixed(0)} ms for each picture`;
}

function stop() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  button.textContent = "Start camera";
}

async function film() {
  if (stream) return stop();
  stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: 640, height: 480 } });
  button.textContent = "Stop camera";
  const video = document.createElement("video");
  video.srcObject = stream;
  video.muted = video.playsInline = true;
  await video.play();
  const mine = stream;
  while (stream === mine) {
    await show(video, video.videoWidth, video.videoHeight, true);
    await new Promise(requestAnimationFrame);
  }
}

const guard = (work) => async (event) => {
  try {
    await work(event);
  } catch (e) {
    stop();
    state.textContent = e.name === "NotAllowedError" ? "The browser may not use the camera. Allow it, or choose a photo." : `That didn't work: ${e.message}`;
  }
};

async function useModel(file) {
  state.textContent = "Loading the model...";
  const { input, labels, detects: finds } = await ask({ kind: "load", file }, [file]);
  detects = finds;
  button.disabled = get("photo").disabled = false;
  state.textContent = `Ready: ${detects ? "finds objects" : "names the picture"}, ${input[0]} x ${input[1]} input${labels ? `, ${labels} classes` : ""}.`;
}

get("form").onsubmit = (e) => e.preventDefault();
get("model").onchange = guard(async ({ target }) => target.files[0] && useModel(await target.files[0].arrayBuffer()));
button.onclick = guard(film);
get("photo").onchange = guard(async ({ target }) => {
  if (!target.files[0]) return;
  stop();
  const picture = await createImageBitmap(target.files[0]);
  const part = Math.min(1, 1280 / Math.max(picture.width, picture.height));
  await show(picture, Math.round(picture.width * part), Math.round(picture.height * part), false);
});
