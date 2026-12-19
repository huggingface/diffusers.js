import { float16ToFloat32Lut, float32ToFloat16Bits } from "../utils/dtypes/float.ts";

/** Split nearest 2× upsampling followed by a padded 3×3 convolution into four 2×2 filters.
 * Output pixel (2y + a, 2x + b) uses filter 2a + b. Taps that sample the same input
 * pixel are summed before rounding to the weights' original precision. */
export function upsampleParityFilters(weights: Float32Array | Uint16Array, outC: number, inC: number) {
  const count = outC * inC;
  const lut = weights instanceof Uint16Array ? float16ToFloat32Lut() : undefined;
  const taps = [[[0], [1, 2]], [[0, 1], [2]]];
  return [0, 1, 2, 3].map(parity => {
    const rows = taps[parity >> 1], cols = taps[parity & 1];
    const filter = lut ? new Uint16Array(count * 4) : new Float32Array(count * 4);
    let dst = 0;
    for (let f = 0; f < count; ++f) {
      for (const row of rows) for (const col of cols) {
        let sum = 0;
        for (const i of row) for (const j of col) {
          const value = weights[f * 9 + i * 3 + j];
          sum += lut ? lut[value] : value;
        }
        filter[dst++] = lut ? float32ToFloat16Bits(sum) : sum;
      }
    }
    return filter;
  });
}
