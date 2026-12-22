// MLX `packed-affine` quantization utilities.
//
// Wire format (verified against mlx.core.dequantize for bits ∈ {1, 2, 4} and
// the Bonsai-4B checkpoints):
//   weight : uint32  shape [out_features, in_features * bits / 32]   LSB-first packing
//            (32 values/word at 1-bit, 16 values/word at 2-bit, 8 values/word at 4-bit)
//   scales : bf16    shape [out_features, in_features / group_size]
//   biases : bf16    shape [out_features, in_features / group_size]
// Dequantization: value = scales[g] * q + biases[g], where q ∈ {0..2^bits-1}.
// For ternary weights the transformer derives biases[g] = -scales[g].
// The 4-bit text encoder uses the stored scale and bias pairs.

import {
  bf16BytesToFloat16BitsStrided,
  bf16BytesToFloat32Into,
  type ConvertedBytes,
  validateDestinationRange,
} from "../../utils/dtypes/float.ts";

interface ScaleBiasOptions {
  scalesBytes: Uint8Array;
  biasesBytes: Uint8Array;
  outFeatures: number;
  inFeatures: number;
  groupSize: number;
  dtype?: "f32" | "f16";
  out?: ConvertedBytes;
  dstElementOffset?: number;
}

export function valuesPerWord(bits: number): number {
  return Math.floor(32 / bits);
}

export function groupsPerRow(inFeatures: number, groupSize: number): number {
  if (inFeatures % groupSize !== 0) {
    throw new Error(`inFeatures (${inFeatures}) must be divisible by groupSize (${groupSize})`);
  }
  return Math.floor(inFeatures / groupSize);
}

/** Interleave BF16 scales and biases as [out_features, num_groups, 2], optionally into existing storage. */
export function interleaveScalesBiases({
  scalesBytes, biasesBytes, outFeatures, inFeatures, groupSize, dtype = "f32", out, dstElementOffset = 0,
}: ScaleBiasOptions): ConvertedBytes {
  const count = outFeatures * groupsPerRow(inFeatures, groupSize);
  if (scalesBytes.byteLength !== count * 2 || biasesBytes.byteLength !== count * 2) {
    throw new Error(`scale/bias length mismatch (expected ${count})`);
  }
  const ArrayType = dtype === "f16" ? Uint16Array : Float32Array;
  out ??= new ArrayType(count * 2);
  if (!(out instanceof ArrayType)) throw new TypeError(`${dtype} scale/bias output must be a ${ArrayType.name}`);
  validateDestinationRange(out.length, dstElementOffset, count * 2, "scale/bias");
  if (!count) return out;
  if (out instanceof Uint16Array) {
    bf16BytesToFloat16BitsStrided(scalesBytes, out, dstElementOffset, 2);
    bf16BytesToFloat16BitsStrided(biasesBytes, out, dstElementOffset + 1, 2);
  } else {
    bf16BytesToFloat32Into(scalesBytes, out, dstElementOffset, 2);
    bf16BytesToFloat32Into(biasesBytes, out, dstElementOffset + 1, 2);
  }
  return out;
}
