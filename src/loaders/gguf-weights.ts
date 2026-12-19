import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { convertBytes } from "../utils/dtypes/float.ts";
import { canWidenToF32, dequantizeOrWidenGGUF, GGML_TYPE, type GGUFTensorIndex } from "../utils/gguf/reader.ts";
import type { GGUFRangeReader } from "../utils/gguf/range-reader.ts";
import { uint32Words } from "../utils/io/bytes.ts";
import type { ReadCounter } from "../utils/io/counted-reads.ts";
import { sameShape } from "../utils/tensor.ts";
import { rollbackAndRethrow } from "../utils/cleanup-errors.ts";
import type { PinnedKernelContracts } from "../kernels/revisions.ts";
import { openGguf } from "./checkpoints.ts";
import { GgufPackBatch, packLayout, packKernelGgufWeight } from "./gguf-pack.ts";

export interface GgufQuantWeight {
  bits: KernelGpuTensor;
  scales: KernelGpuTensor;
  format: "q4_k_native_compact" | "q5_k" | "q6_k" | "q3_k" | "q2_k" | "q8_0" | "q4_0" | "lut32" | "lut16";
  blockOffset: number;
  /** A LUT pack's code table, as the projection kernel numbers it. */
  lut?: PinnedKernelContracts["com.xenova.GgufLinear"]["args"]["lut"];
}

export interface GgufWeights {
  dense: Record<string, KernelGpuTensor>;
  quant: Record<string, GgufQuantWeight>;
}

/** Each GGUF tensor fills one GPU weight or several equal projections in row order. */
export type GgufWeightMap = Map<string, readonly string[]>;
export type GgufWeightMapper = (source: GGUFRangeReader) => GgufWeightMap;

export const GGUF_EMBEDDING = "token_embd.weight";

export function checkGgufEntry(
  source: GGUFTensorIndex,
  name: string,
  shape: readonly number[],
  label: string,
  usage: "embedding" | "weight" = "weight",
) {
  if (!source.has(name)) throw new Error(`${label} GGUF is missing ${name}`);
  const info = source.info(name);
  if (!sameShape(shape, info.shape)) {
    throw new Error(`${label} GGUF ${name}: expected [${shape}], got [${info.shape}]`);
  }
  // Embedding rows are decoded on the host. A projection can instead use a device pack.
  const gpuPack = usage === "weight" && packLayout(info.type)?.pack;
  if (!gpuPack && !canWidenToF32(info.type)) {
    throw new Error(`${label} GGUF ${name}: unsupported GGML type ${info.typeName}`);
  }
  return info;
}

/** Validate the whole checkpoint, leaving the host embedding table out of the GPU upload. */
export function identityGgufMap(
  source: GGUFTensorIndex,
  shapes: Readonly<Record<string, readonly number[]>>,
  label: string,
  embedding?: string,
): GgufWeightMap {
  const mapped: GgufWeightMap = new Map();
  for (const [name, shape] of Object.entries(shapes)) {
    checkGgufEntry(source, name, shape, label, name === embedding ? "embedding" : "weight");
    if (name !== embedding) mapped.set(name, [name]);
  }
  return mapped;
}

/** The caller takes the uploaded weights only once the file has closed successfully. */
export async function loadKernelGgufFile(context: KernelContext, path: string, mapWeights: GgufWeightMapper,
  { reads, halfAsFloat32 }: { reads?: ReadCounter; halfAsFloat32?: boolean } = {}) {
  const source = await openGguf(path, reads);
  let weights: GgufWeights;
  try {
    weights = await loadKernelGgufWeightMap(context, source, mapWeights(source), { halfAsFloat32, signal: reads?.signal });
  } catch (error) {
    try { await source.close(); } catch { /* Preserve the load error. */ }
    throw error;
  }
  try {
    await source.close();
    return weights;
  } catch (error) {
    rollbackAndRethrow(error, [...ggufWeightTensors(weights)], tensor => tensor.destroy());
  }
}

/** Keep quantized matrices in projection packs, BF16 in pairs of half words, and
 *  F16 in half precision when supported. Other weights widen to float32. */
export async function loadKernelGgufWeightMap(context: KernelContext, source: GGUFRangeReader, mapped: GgufWeightMap,
  { halfAsFloat32 = false, signal }: { halfAsFloat32?: boolean; signal?: AbortSignal } = {}): Promise<GgufWeights> {
  const batch = new GgufPackBatch(context.device.queue);
  const shaderF16 = !halfAsFloat32 && context.device.features.has("shader-f16");
  const weights: GgufWeights = { dense: {}, quant: {} };
  const owned: KernelGpuTensor[] = [];
  source.planSequentialReads([...mapped.keys()]);
  try {
    for (const [name, targets] of mapped) {
      signal?.throwIfAborted();
      const { type, elementCount } = source.info(name);
      const layout = packLayout(type);
      if (layout) {
        const blocksPerTarget = elementCount / (32 * targets.length);
        if (!Number.isInteger(blocksPerTarget)) throw new Error(`GGUF ${name}: projections must span whole blocks`);
        const pack = await packKernelGgufWeight(context, batch, source, name, layout, signal);
        owned.push(pack.bits, pack.scales);
        for (const [i, target] of targets.entries()) {
          weights.quant[target] = { ...pack, blockOffset: i * blocksPerTarget };
        }
        continue;
      }
      if (targets.length !== 1) throw new Error(`GGUF ${name}: a dense fused tensor is not supported`);
      const raw = await source.tensorBytes(name, { signal });
      let tensor: KernelGpuTensor;
      if (type === GGML_TYPE.BF16) {
        const data = uint32Words(raw);
        tensor = context.constant({ dtype: "uint32", shape: [data.length], data });
      } else if (type === GGML_TYPE.F16 && shaderF16) {
        tensor = context.constant({ dtype: "float16", shape: [elementCount], data: convertBytes("F16", "float16", raw) });
      } else {
        tensor = context.constant({ dtype: "float32", shape: [elementCount], data: dequantizeOrWidenGGUF(type, raw) });
      }
      owned.push(tensor);
      weights.dense[targets[0]] = tensor;
    }
    await batch.finish();
    return weights;
  } catch (error) {
    // Drain submitted ranges without hiding the original read or dispatch failure.
    await batch.finish().catch(() => {});
    rollbackAndRethrow(error, owned, tensor => tensor.destroy());
  }
}

/** Fused gate and up projections share both the packed bits and their scales. */
function ggufWeightTensors(weights: GgufWeights) {
  const tensors = new Set(Object.values(weights.dense));
  for (const { bits, scales } of Object.values(weights.quant)) tensors.add(bits).add(scales);
  return tensors;
}

export function destroyGgufWeights(weights: GgufWeights): void {
  for (const tensor of ggufWeightTensors(weights)) tensor.destroy();
}
