// SPDX-License-Identifier: MIT
// Runs Vein models in browsers and Node.js. Needs vein.wasm; see README.md for the build command.

const OK = 1; // 0 means the module trapped, so it is never success
const E_BUFFER = -3;
const ITEM = 32; // bytes in a vein_item
const ERRORS = {
  0: "trapped", [-1]: "size or count does not fit the model or the limits", [-2]: "unknown or freed handle",
  [-3]: "output buffer too small", [-4]: "the file says too little about the network, or in words not understood",
  [-5]: "a tensor's shape does not fit its layer", [-6]: "the graph names a missing tensor",
  [-7]: "not a valid safetensors file, or unsupported dtype", [-10]: "limit reached",
};

export class VeinError extends Error {
  constructor(call, status) {
    super(`${call}: ${ERRORS[status] ?? "unknown error"} (status ${status})`);
    this.status = status;
  }
}

/** Instantiates vein.wasm from its bytes or a compiled WebAssembly.Module. */
export async function instantiate(source) {
  const result = await WebAssembly.instantiate(source, {});
  const e = (result.instance ?? result).exports;
  e.__wasm_call_ctors?.();
  return new Vein(new Module(e));
}

/** The module's functions and memory. */
class Module {
  constructor(e) { this.e = e; }

  alloc(bytes) {
    const p = this.e.blood_alloc(bytes || 1, 16) >>> 0;
    if (p === 0) throw new RangeError("vein.wasm is out of memory");
    return p;
  }

  free(p, bytes) { this.e.blood_free(p, bytes || 1); }

  // Take a new view each time: allocating can replace the memory buffer.
  write(p, a) { new Uint8Array(this.e.memory.buffer).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), p); }

  read(Type, at, length) { return new Type(this.e.memory.buffer.slice(at, at + length * Type.BYTES_PER_ELEMENT)); }

  /** Copies `arrays` into module memory, calls `body` with their addresses, then frees them. */
  with(arrays, body) {
    const at = [];
    try {
      for (const a of arrays) { at.push(this.alloc(a.byteLength)); this.write(at.at(-1), a); }
      return body(...at);
    } finally {
      at.forEach((p, i) => this.free(p, arrays[i].byteLength));
    }
  }

  check(call, status) { if (status !== OK) throw new VeinError(call, status); }

  call(name, ...args) { this.check(name, this.e[name](...args)); }

  /** Calls `name` with room for one number of `Type` at the end, and returns that number. */
  number(Type, name, ...args) {
    return this.with([new Type(1)], (out) => { this.call(name, ...args, out); return this.read(Type, out, 1)[0]; });
  }

  text(model, which) {
    const size = this.with([new BigUint64Array(1)], (n) => {
      const status = this.e.vein_model_note(model, which, 0, 0, n);
      if (status !== E_BUFFER) this.check("vein_model_note", status);
      return Number(this.read(BigUint64Array, n, 1)[0]);
    });
    return this.with([new Uint8Array(size), new BigUint64Array(1)], (p, n) => {
      this.call("vein_model_note", model, which, p, size, n);
      return new TextDecoder().decode(this.read(Uint8Array, p, size));
    });
  }

  items(at, count, labels) {
    const v = new DataView(this.e.memory.buffer, at, count * ITEM);
    return Array.from({ length: count }, (_, i) => {
      const f = (k) => v.getFloat32(i * ITEM + k * 4, true);
      const classId = v.getUint32(i * ITEM + 20, true);
      return {
        box: [f(0), f(1), f(2), f(3)], score: f(4), classId, label: labels[classId] ?? "",
        track: Number(v.getBigUint64(i * ITEM + 24, true)),
      };
    });
  }
}

/** The bytes for each pixel of an ImageData, or of anything like it. */
function channels({ data, width, height }) {
  const c = data.length / (width * height);
  if (c !== 3 && c !== 4) throw new RangeError("data must hold width * height RGB or RGBA pixels");
  return c;
}

class Vein {
  #m;
  constructor(m) { this.#m = m; }

  /** Loads a safetensors or .vein file (Uint8Array), such as export_model in Python writes. */
  load(file) {
    const m = this.#m;
    const handle = m.with([file], (f) => m.number(BigUint64Array, "vein_model_load", f, file.length));
    const shapes = [];
    let count = 1;
    while (shapes.length < count) {
      m.with([new Uint32Array(4)], (d) => {
        m.call("vein_model_output_shape", handle, shapes.length, d, d + 4, 3);
        const [n, ...shape] = m.read(Uint32Array, d, 4);
        count = n;
        shapes.push(shape);
      });
    }
    const inputShape = m.with([new Uint32Array(6)], (d) => {
      m.call("vein_model_shape", handle, d, 6);
      return [...m.read(Uint32Array, d, 3)];
    });
    const [preprocess, postprocess, names] = [1, 2, 3].map((k) => m.text(handle, k));
    const labels = names ? names.split("\n") : [];
    const size = (s) => s[0] * s[1] * s[2];
    const run = (input, batch, body) => m.with([input, new Float32Array(batch * size(shapes[0]))], (x, y) => {
      m.call("vein_model_run", handle, x, input.length, batch, y, batch * size(shapes[0]));
      return body(m.read(Float32Array, y, batch * size(shapes[0])));
    });
    return {
      inputShape, outputShape: shapes[0], outputShapes: shapes, preprocess, postprocess, labels,
      run: (input, batch = 1) => run(input, batch, (y) => y),
      runAll: (input, batch = 1) => run(input, batch, (first) => shapes.map((s, i) => i === 0 ? first
        : m.with([new Float32Array(batch * size(s))], (y) => {
          m.call("vein_model_output", handle, i, y, batch * size(s));
          return m.read(Float32Array, y, batch * size(s));
        }))),
      predict: (image, { minScore = -1, limit = 300 } = {}) => {
        const c = channels(image);
        return m.with([image.data, new Uint8Array(limit * ITEM)], (p, items) => {
          const n = m.number(Uint32Array, "vein_model_predict", handle, p, image.data.length, image.width, image.height, c, minScore, items, limit);
          return m.items(items, n, labels);
        });
      },
      video: (options) => new Video(m, handle, labels, options),
      free: () => m.call("vein_model_free", handle),
    };
  }
}

/** The frames of a camera or a video. Keeps its memory from frame to frame. */
class Video {
  #m; #handle; #labels; #limit; #items; #count; #frame = 0; #size = 0;

  constructor(m, model, labels, { follow = false, limit = 300 } = {}) {
    this.#handle = m.number(BigUint64Array, "vein_video_open", model, follow ? 1 : 0);
    this.#m = m;
    this.#labels = labels;
    this.#limit = limit;
    this.#items = m.alloc(limit * ITEM);
    this.#count = m.alloc(4);
  }

  next(image, minScore = -1) {
    const m = this.#m, c = channels(image), size = image.data.length;
    if (size !== this.#size) {
      if (this.#size) m.free(this.#frame, this.#size);
      this.#size = 0;
      this.#frame = m.alloc(size);
      this.#size = size;
    }
    m.write(this.#frame, image.data);
    m.call("vein_video_next", this.#handle, this.#frame, size, image.width, image.height, c, minScore, this.#items, this.#limit, this.#count);
    return m.items(this.#items, m.read(Uint32Array, this.#count, 1)[0], this.#labels);
  }

  free() {
    const m = this.#m;
    m.call("vein_video_free", this.#handle);
    m.free(this.#items, this.#limit * ITEM);
    m.free(this.#count, 4);
    if (this.#size) m.free(this.#frame, this.#size);
    this.#size = 0;
  }
}
