/** Condition-image preprocessing for Qwen-Image 2.1 editing, reproducing the
 *  Diffusers pipeline's PIL path byte for byte.
 *
 * Diffusers converts every condition image to RGBA and resizes it once with PIL's
 * Lanczos filter (`VaeImageProcessor.resize`) to the size `calculate_dimensions`
 * picks. The VAE reads that RGBA copy scaled to [-1, 1]; the vision encoder reads it
 * composited over white (`Image.paste` with the alpha as mask) and normalized by the
 * processor's mean and std.
 */
import { pilResize } from "../../utils/pil-resize.ts";

/** An 8-bit RGBA image, row-major: the pipeline converts each condition image to this. */
export interface QwenImage21ImageInput {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
}

/** Python's `round`: halves go to the even neighbour. */
export function roundHalfEven(x: number): number {
  const floor = Math.floor(x), diff = x - floor;
  if (diff !== 0.5) return Math.round(x);
  return floor % 2 === 0 ? floor : floor + 1;
}

/** Diffusers' `calculate_dimensions(target_area, ratio)`: round to the nearest grid of
 *  2×2 latent patches for the requested area and aspect ratio. */
export function qwenImage21ConditionSize(image: Pick<QwenImage21ImageInput, "width" | "height">, resolution: number, multiple: number) {
  const ratio = image.width / image.height, side = Math.sqrt(resolution ** 2 * ratio);
  const width = roundHalfEven(side / multiple) * multiple, height = roundHalfEven(side / ratio / multiple) * multiple;
  if (!width || !height) throw new Error(`Condition image ${image.width}x${image.height} is too elongated for output_resolution ${resolution}`);
  return { width, height };
}

function validateQwenImage21Image(image: QwenImage21ImageInput): void {
  const { width, height, rgba } = image;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0 || rgba.length !== width * height * 4) {
    throw new Error("A condition image must be { width, height, rgba } with width * height * 4 RGBA bytes");
  }
}

/** PIL `Image.resize(size, Resampling.LANCZOS)` on an RGBA image: premultiply
 *  (`RGBA -> RGBa`), resample horizontally then vertically in 8 bits, unpremultiply. */
export function resizeQwenImage21Rgba(image: QwenImage21ImageInput, width: number, height: number): QwenImage21ImageInput {
  validateQwenImage21Image(image);
  if (image.width === width && image.height === height) return { width, height, rgba: image.rgba.slice() };
  const src = new Uint8Array(image.rgba.length);
  for (let i = 0; i < src.length; i += 4) {
    const alpha = image.rgba[i + 3];
    for (let c = 0; c < 3; ++c) {
      const tmp = image.rgba[i + c] * alpha + 128;
      src[i + c] = ((tmp >> 8) + tmp) >> 8;
    }
    src[i + 3] = alpha;
  }
  const out = pilResize(src, image.width, image.height, width, height, "lanczos");
  for (let i = 0; i < out.length; i += 4) {
    const alpha = out[i + 3];
    if (alpha === 0 || alpha === 255) continue;
    for (let c = 0; c < 3; ++c) out[i + c] = Math.min(255, Math.floor((255 * out[i + c]) / alpha));
  }
  return { width, height, rgba: out };
}

/** The vision encoder's view of a condition image: composited over white exactly as
 *  `Image.paste(img, mask=alpha)` blends, then normalized on the 0-255 levels as the fast
 *  processor fuses rescale and normalize, `(x - 255 * mean) / (255 * std)` in f32,
 *  planar `[3, height, width]`. */
export function qwenImage21VisionPixels(image: QwenImage21ImageInput, mean: readonly number[], std: readonly number[]): Float32Array {
  const { width, height, rgba } = image;
  const plane = width * height, out = new Float32Array(3 * plane);
  const shift = mean.map((m) => Math.fround(m * 255)), scale = std.map((s) => Math.fround(s * 255));
  for (let i = 0; i < plane; ++i) {
    const alpha = rgba[4 * i + 3];
    for (let c = 0; c < 3; ++c) {
      const tmp = 255 * (255 - alpha) + rgba[4 * i + c] * alpha + 128;
      const level = ((tmp >> 8) + tmp) >> 8;
      out[c * plane + i] = Math.fround((level - shift[c]) / scale[c]);
    }
  }
  return out;
}

export function qwenImage21VaeLevel(byte: number): number {
  return Math.fround(Math.fround(2 * Math.fround(byte / 255)) - 1);
}

/** The VAE's view: all four RGBA channels as `2 * (x / 255) - 1` in f32 (NumPy's
 *  `/ 255.0`, then `VaeImageProcessor.normalize`), planar `[4, height, width]`. */
export function qwenImage21VaePixels(image: QwenImage21ImageInput): Float32Array {
  const { width, height, rgba } = image;
  const plane = width * height, out = new Float32Array(4 * plane);
  for (let i = 0; i < plane; ++i) {
    for (let c = 0; c < 4; ++c) out[c * plane + i] = qwenImage21VaeLevel(rgba[4 * i + c]);
  }
  return out;
}
