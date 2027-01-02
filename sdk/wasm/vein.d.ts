// SPDX-License-Identifier: MIT
export class VeinError extends Error {
  /** A vein_status from vein.h. */
  readonly status: number;
}
/** Height, width, channels. */
export type Shape = [number, number, number];
/** An ImageData, or RGB or RGBA pixels from elsewhere. */
export interface Pixels {
  readonly data: Uint8Array | Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
}
/** One class or one object. */
export interface Item {
  /** Left, top, right, bottom in pixels of the picture; all of it for a class. */
  box: [number, number, number, number];
  score: number;
  classId: number;
  /** "" if the model file names no classes. */
  label: string;
  /** The object's number in a followed video, or 0. */
  track: number;
}
export interface Video {
  /** Best first. Without `minScore`, the limit in the model file holds. */
  next(frame: Pixels, minScore?: number): Item[];
  free(): void;
}
export interface Model {
  readonly inputShape: Shape;
  /** The first output's shape. */
  readonly outputShape: Shape;
  readonly outputShapes: Shape[];
  readonly preprocess: string;
  readonly postprocess: string;
  readonly labels: string[];
  /** `input` holds `batch` images in NHWC order. Returns `batch` flattened first outputs. */
  run(input: Float32Array, batch?: number): Float32Array;
  /** Every output. */
  runAll(input: Float32Array, batch?: number): Float32Array[];
  predict(picture: Pixels, options?: { minScore?: number; limit?: number }): Item[];
  video(options?: { follow?: boolean; limit?: number }): Video;
  free(): void;
}
export interface Vein {
  /** Loads a safetensors or .vein file. */
  load(file: Uint8Array): Model;
}
export function instantiate(source: BufferSource | WebAssembly.Module): Promise<Vein>;

export interface Instance {
  query: number;
  classId: number;
  score: number;
  box: [number, number, number, number];
  mask?: Float32Array;
  keypoints?: Float32Array;
}
export function decodeInstances(scores: Float32Array, boxes: Float32Array, options: {
  width: number; height: number; classes: number; topK?: number; minScore?: number;
  probabilities?: boolean; masks?: Float32Array; keypoints?: Float32Array;
}): Instance[];
