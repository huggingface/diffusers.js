// FLiTo's image preparation: frame the object in a square crop about the image center, and build the
// box filter that averages that crop down to the encoder's resolution. The pixels themselves are
// premultiplied, filtered and normalized on the GPU.
import { uint32Words } from "../../utils/io/bytes.ts";
import type { FilterAxis, FLiToImageSource } from "../../models/image_encoders/flito_patch_encoder.ts";
import type { ImageLike } from "../../utils/raw-image.ts";

const f32 = Math.fround;
/** Pixels whose alpha byte is above this (80% of 255) are the object when framing it. */
const FOREGROUND_ALPHA = 204;

export interface FLiToImageOptions {
  /** How much of the crop's side the object spans (default 0.8). */
  fill_ratio?: number;
  /** Default true: crop a square around the object, centered on the image. False keeps the whole image. */
  crop?: boolean;
}

/**
 * The box filter that averages `length` samples, starting `offset` samples into a source of `limit`,
 * down to `size`, with fractional edge samples, in PyTorch's float32 arithmetic. Samples outside the
 * source are left out, which makes them transparent.
 */
export function areaFilterAxis(offset: number, length: number, limit: number, size: number): FilterAxis {
  const step = f32(length / size), scale = f32(size / length);
  const edge = (i: number) => i === size ? length : f32(i * step);
  const left = (i: number) => Math.min(Math.floor(edge(i)), length - 1);
  const windows = Array.from({ length: size }, (_, i) => {
    const from = left(i), to = left(i + 1), enter = f32(edge(i) - from), leave = f32(edge(i + 1) - to);
    const weights: number[] = [];
    let start = 0;
    for (let sample = Math.max(from, -offset); sample <= to && sample < limit - offset; ++sample) {
      // The share of this sample between the two edges: all of it, less what lies before the first
      // edge, and only what lies before the second one.
      const share = f32((sample < to ? 1 : leave) - (sample === from ? enter : 0));
      if (share === 0) continue;
      if (!weights.length) start = offset + sample;
      weights.push(f32(share * scale));
    }
    return { start, weights };
  });
  const taps = Math.max(1, ...windows.map(window => window.weights.length));
  const bounds = new Int32Array(2 * size), weights = new Float32Array(size * taps);
  windows.forEach((window, i) => {
    bounds.set([window.start, window.weights.length], 2 * i);
    weights.set(window.weights, i * taps);
  });
  return { bounds, weights, taps };
}

/**
 * The square crop FLiTo takes of a straight-alpha RGBA image: `side` pixels from (`x`, `y`), which may
 * lie outside the image. It keeps the image center, and with it the optical axis. The image must have a
 * transparent background: nothing is segmented here.
 */
export function flitoCrop({ data, width: w, height: h, channels = 4 }: ImageLike,
  { fill_ratio = 0.8, crop = true }: FLiToImageOptions = {}): { x: number; y: number; side: number } {
  if (channels !== 4) throw new Error("FLiTo takes an RGBA image whose alpha separates the object from a transparent background");
  if (data.length !== 4 * w * h) throw new Error(`FLiTo image data must hold ${h} x ${w} RGBA pixels`);
  if (!(fill_ratio > 0 && fill_ratio <= 1)) throw new Error("fill_ratio must be in (0, 1]");
  let side = Math.max(w, h);
  if (crop) {
    // The largest distance of an object pixel from the center column or row. In a row closer to the
    // center than the radius found so far, only the pixels beyond that radius can extend it.
    const center = w / 2;
    let radius = -1;
    for (let y = 0; y < h; ++y) {
      const alpha = 4 * y * w + 3, dy = Math.abs(y - h / 2), within = dy > radius ? -1 : radius;
      let first = 0, last = w - 1;
      while (first < w && Math.abs(first - center) > within && data[alpha + 4 * first]! <= FOREGROUND_ALPHA) ++first;
      if (first < w && Math.abs(first - center) > within) radius = Math.max(radius, Math.abs(first - center), dy);
      while (last > first && Math.abs(last - center) > within && data[alpha + 4 * last]! <= FOREGROUND_ALPHA) --last;
      if (last > first && Math.abs(last - center) > within) radius = Math.max(radius, Math.abs(last - center), dy);
    }
    if (radius < 0) throw new Error("The image has no foreground above 80% alpha");
    side = Math.max(1, Math.trunc(2 * radius / fill_ratio));
  } else {
    let opaque = false;
    for (let i = 3; i < data.length && !opaque; i += 4) opaque = data[i]! > 0;
    if (!opaque) throw new Error("The image is fully transparent");
  }
  // Truncation toward zero, as the reference rounds: a crop one pixel larger than the image starts at its first pixel.
  return { x: Math.trunc((w - side) / 2) + 0, y: Math.trunc((h - side) / 2) + 0, side }; // + 0: never -0
}

/** What turns `image` into FLiTo's `size` x `size` encoder input: the image rows its crop covers, and the crop's filters. */
export function flitoImageSource(image: ImageLike, size: number, options: FLiToImageOptions = {}): FLiToImageSource {
  const crop = flitoCrop(image, options), { width, height, data } = image;
  const top = Math.max(crop.y, 0), rows = Math.min(crop.y + crop.side, height) - top;
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  return {
    words: uint32Words(bytes.subarray(4 * top * width, 4 * (top + rows) * width)), rows, width,
    x: areaFilterAxis(crop.x, crop.side, width, size),
    y: areaFilterAxis(crop.y - top, crop.side, rows, size),
  };
}
