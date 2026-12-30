/** Pillow's 8-bit `Image.resize` (libImaging/Resample.c), byte for byte. */

/** Fraction bits of the integer weights. */
export const PIL_RESIZE_SHIFT = 32 - 8 - 2;

const sinc = (x: number): number => x === 0 ? 1 : Math.sin(x * Math.PI) / (x * Math.PI);

const FILTERS = {
  bicubic: { support: 2, weight(x: number): number {
    const a = -0.5, v = Math.abs(x);
    return v < 1 ? ((a + 2) * v - (a + 3)) * v * v + 1 : v < 2 ? (((v - 5) * v + 8) * v - 4) * a : 0;
  } },
  lanczos: { support: 3, weight: (x: number): number => x >= -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0 },
};
export type PilFilter = keyof typeof FILTERS;

/** One axis: output pixel i reads `bounds[2i + 1]` inputs from `bounds[2i]`, weighted by `kernel` from `i * size`. */
export function pilResizeCoefficients(inSize: number, outSize: number, filter: PilFilter): { bounds: Int32Array; kernel: Int32Array; size: number } {
  const { support: radius, weight } = FILTERS[filter];
  const scale = inSize / outSize;
  const filterScale = Math.max(scale, 1);
  const support = radius * filterScale;
  const size = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kernel = new Int32Array(outSize * size);
  const weights = new Float64Array(size);
  for (let xx = 0; xx < outSize; ++xx) {
    const center = (xx + 0.5) * scale;
    const xmin = Math.max(0, Math.trunc(center - support + 0.5));
    const xmax = Math.min(inSize, Math.trunc(center + support + 0.5)) - xmin;
    let total = 0;
    for (let x = 0; x < xmax; ++x) {
      weights[x] = weight((x + xmin - center + 0.5) / filterScale);
      total += weights[x]!;
    }
    for (let x = 0; x < xmax; ++x) {
      const w = total !== 0 ? weights[x]! / total : weights[x]!;
      kernel[xx * size + x] = Math.trunc(w * (1 << PIL_RESIZE_SHIFT) + (w < 0 ? -0.5 : 0.5));
    }
    bounds[2 * xx] = xmin;
    bounds[2 * xx + 1] = xmax;
  }
  return { bounds, kernel, size };
}

/** Resample the middle axis of 8-bit values shaped `[outer, inSize, inner]`. */
function resample(src: Uint8Array, outer: number, inSize: number, inner: number, outSize: number, filter: PilFilter): Uint8Array {
  if (inSize === outSize) return src;
  const { bounds, kernel, size } = pilResizeCoefficients(inSize, outSize, filter);
  const out = new Uint8Array(outer * outSize * inner);
  for (let o = 0; o < outer; ++o) {
    for (let i = 0; i < outSize; ++i) {
      const start = (o * inSize + bounds[2 * i]!) * inner, count = bounds[2 * i + 1]!, k = i * size;
      for (let c = 0; c < inner; ++c) {
        let sum = 1 << (PIL_RESIZE_SHIFT - 1);
        for (let j = 0; j < count; ++j) sum += src[start + j * inner + c]! * kernel[k + j]!;
        const value = sum >> PIL_RESIZE_SHIFT;
        out[(o * outSize + i) * inner + c] = value < 0 ? 0 : value > 255 ? 255 : value;
      }
    }
  }
  return out;
}

/** Resize interleaved 8-bit channels, rows then columns; at the same size this is `data` itself.
 *  PIL resamples RGBA premultiplied, which is left to the caller. */
export function pilResize(data: Uint8Array, inWidth: number, inHeight: number, width: number, height: number, filter: PilFilter): Uint8Array {
  const channels = data.length / (inWidth * inHeight);
  return resample(resample(data, inHeight, inWidth, channels, width, filter), 1, inHeight, width * channels, height, filter);
}
