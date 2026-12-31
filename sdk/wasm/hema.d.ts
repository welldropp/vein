export class HemaError extends Error {
  readonly status: number;
}
export interface Model {
  /** Height, width, channels. */
  readonly inputShape: [number, number, number];
  readonly outputShape: [number, number, number];
  /** `input` holds `batch` images in NHWC order. Returns `batch` flattened outputs. */
  run(input: Float32Array, batch?: number): Float32Array;
  free(): void;
}
export interface Hema {
  load(safetensors: Uint8Array): Model;
}
export function instantiate(source: BufferSource | WebAssembly.Module): Promise<Hema>;
