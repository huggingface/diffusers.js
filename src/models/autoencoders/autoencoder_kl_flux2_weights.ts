export function padF16ForWriteBuffer(values: Uint16Array): Uint16Array {
  if (values.byteLength % 4 === 0) return values;
  const out = new Uint16Array(values.length + 1);
  out.set(values);
  return out;
}

/** Pack [out, in, 3, 3] as [out, 3, 3, in] for the convolution kernel. */
export function makeTapIcConv3x3Weights(weightF16: Uint16Array, outC: number, inC: number): Uint16Array {
  const packed = new Uint16Array(outC * 9 * inC);
  let dst = 0;
  for (let oc = 0; oc < outC; ++oc) {
    for (let tap = 0; tap < 9; ++tap) {
      for (let ic = 0; ic < inC; ++ic) {
        packed[dst++] = weightF16[(oc * inC + ic) * 9 + tap];
      }
    }
  }
  return packed;
}
