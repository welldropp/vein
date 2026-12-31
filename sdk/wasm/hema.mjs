// SPDX-License-Identifier: MIT OR Apache-2.0
// Runs Hema models in browsers and Node.js. Needs hema.wasm; see README.md for the build command.

const OK = 1; // 0 means the module trapped, so it is never success
const ERRORS = {
  0: "trapped", [-1]: "size or count does not fit the model", [-2]: "unknown or freed model",
  [-3]: "output buffer too small", [-4]: "graph metadata missing or not understood",
  [-5]: "a tensor's shape does not fit its layer", [-6]: "the graph names a missing tensor",
  [-7]: "not a valid safetensors file, or unsupported dtype", [-10]: "limit reached",
};

export class HemaError extends Error {
  constructor(call, status) {
    super(`${call}: ${ERRORS[status] ?? "unknown error"} (status ${status})`);
    this.status = status;
  }
}

/** Instantiates hema.wasm from its bytes or a compiled WebAssembly.Module. */
export async function instantiate(source) {
  const result = await WebAssembly.instantiate(source, {});
  const e = (result.instance ?? result).exports;
  e.__wasm_call_ctors?.();
  return new Hema(e);
}

class Hema {
  #e;
  constructor(e) { this.#e = e; }

  /** Copies `arrays` into module memory, calls `body` with their addresses, then frees them. */
  #with(arrays, body) {
    const at = [];
    try {
      for (const a of arrays) {
        const p = this.#e.blood_alloc(a.byteLength || 1, 16) >>> 0;
        if (p === 0) throw new RangeError("hema.wasm is out of memory");
        at.push(p);
        // Take a new view each time: allocating can replace the memory buffer.
        new Uint8Array(this.#e.memory.buffer).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), p);
      }
      return body(...at);
    } finally {
      at.forEach((p, i) => this.#e.blood_free(p, arrays[i].byteLength || 1));
    }
  }

  #check(call, status) { if (status !== OK) throw new HemaError(call, status); }

  #read(Type, at, length) { return new Type(this.#e.memory.buffer.slice(at, at + length * Type.BYTES_PER_ELEMENT)); }

  /** Loads a safetensors file (Uint8Array) written by hema.bridge.export_sequential. */
  load(file) {
    const handle = this.#with([file, new BigUint64Array(1)], (f, out) => {
      this.#check("hema_model_load", this.#e.hema_model_load(f, file.length, out));
      return this.#read(BigUint64Array, out, 1)[0];
    });
    const dims = this.#with([new Uint32Array(6)], (d) => {
      this.#check("hema_model_shape", this.#e.hema_model_shape(handle, d, 6));
      return [...this.#read(Uint32Array, d, 6)];
    });
    const size = dims[3] * dims[4] * dims[5];
    return {
      inputShape: dims.slice(0, 3),
      outputShape: dims.slice(3),
      /** `input` is a Float32Array in NHWC order holding `batch` images. */
      run: (input, batch = 1) => this.#with([input, new Float32Array(batch * size)], (x, y) => {
        this.#check("hema_model_run", this.#e.hema_model_run(handle, x, input.length, batch, y, batch * size));
        return this.#read(Float32Array, y, batch * size);
      }),
      free: () => this.#check("hema_model_free", this.#e.hema_model_free(handle)),
    };
  }
}
