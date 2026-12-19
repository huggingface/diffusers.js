export interface Flux2QuantizationConfig {
  bits: number | string;
  group_size: number | string;
  solver?: unknown;
}

interface TensorInfoReader {
  info(name: string): { shape: readonly number[] };
}

export interface Flux2Quantization {
  bits: number;
  groupSize: number;
  quantSolver?: string;
}

export function resolveTransformerQuantization(
  q: Flux2QuantizationConfig | undefined,
  safeTensors: TensorInfoReader,
  inner: number,
): Flux2Quantization {
  if (!q) throw new Error("Flux2 transformer config is missing quantization_config");
  const inferredBits = inferQuantBitsFromWeight(safeTensors, "transformer_blocks.0.attn.to_q.weight", inner);
  const bits = Number(q.bits);
  const groupSize = Number(q.group_size);
  if (![1, 2].includes(bits)) {
    throw new Error(`Flux2 transformer MLX weights require 1-bit or 2-bit quantization, got bits=${bits}`);
  }
  if (groupSize !== 128) {
    throw new Error(`Flux2 transformer MLX weights require group_size=128, got ${groupSize}`);
  }
  if (inferredBits !== bits) {
    throw new Error(`Flux2 transformer weight shape implies ${inferredBits}-bit packing, but quantization_config says ${bits}-bit`);
  }
  return { bits, groupSize, quantSolver: typeof q.solver === "string" ? q.solver : undefined };
}

export function bf16BiasIsNegHalfScale(scalesBytes: Uint8Array, biasesBytes: Uint8Array): boolean {
  const length = scalesBytes.byteLength;
  if (length !== biasesBytes.byteLength || length % 2 !== 0) return false;
  // A tensor slice can start on an odd byte boundary.
  const scales = new DataView(scalesBytes.buffer, scalesBytes.byteOffset, length);
  const biases = new DataView(biasesBytes.buffer, biasesBytes.byteOffset, length);
  for (let i = 0; i < length; i += 2) {
    const scale = scales.getUint16(i, true);
    const exponent = scale & 0x7f80;
    // Decrement the exponent and flip the sign only when both values are normal.
    if (exponent <= 0x0080 || exponent === 0x7f80) return false;
    if (biases.getUint16(i, true) !== ((scale - 0x0080) ^ 0x8000)) return false;
  }
  return true;
}

function inferQuantBitsFromWeight(safeTensors: TensorInfoReader, name: string, inFeatures: number): number {
  const shape = safeTensors.info(name).shape;
  if (shape.length !== 2) throw new Error(`${name} must be a rank-2 tensor`);
  const wordsPerRow = shape[1];
  const packedBitsPerRow = wordsPerRow * 32;
  if (packedBitsPerRow % inFeatures !== 0) {
    throw new Error(`${name} packed width ${wordsPerRow} is not compatible with inFeatures=${inFeatures}`);
  }
  return packedBitsPerRow / inFeatures;
}
