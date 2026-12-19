/** The Qwen3-VL vision tower of Qwen-Image 2.1's text encoder, for condition images.
 *
 * The tower shares its block topology with Qwen3.5 and adds Qwen3-VL's deepstack
 * mergers, read from the snapshot's `text_encoder` safetensors. Linears keep their BF16
 * words and widen exactly inside the matmul; norms, biases and the folded patch
 * embedding are f32. The merged features replace the prompt's `<|image_pad|>`
 * embedding rows, and deepstack feature `i` is added to those rows after decoder
 * layer `i` (transformers' `Qwen3VLTextModel._deepstack_process`).
 */

import { bf16BytesToFloat32 } from "../../utils/dtypes/float.ts";
import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { loadKernels } from "../../kernels/pinned-kernel.ts";
import { WeightStream } from "../../utils/weights/stream.ts";
import { packedBf16 } from "../../loaders/bf16.ts";
import { checkedWeightDtype } from "../../loaders/component-weights.ts";
import { loadWithKernels, withComponentContext } from "../../loaders/weight-plan.ts";
import { validateQwen35VisionConfig, type Qwen35VisionConfig } from "../qwen35-vision/qwen35-vision-geometry.ts";
import { foldPatchEmbedding, type Qwen35VisionParameters } from "../qwen35-vision/qwen35-vision-parameters.ts";
import type { Qwen3VLVisionJson } from "../text_encoders/qwen3_vl.ts";
import { QwenImage21VisionEncoder, visionOps } from "./qwen-image21-vision-kernels.ts";
import type { ShardedSafeTensors } from "../../utils/safetensors/sharded-reader.ts";

export type { QwenImage21VisionEncoding } from "./qwen-image21-vision-kernels.ts";

interface VisionLinear {
  readonly weight: KernelGpuTensor;
  readonly bias: KernelGpuTensor;
  readonly inFeatures: number;
  readonly outFeatures: number;
}

export type VisionParameters = Qwen35VisionParameters<KernelGpuTensor, VisionLinear>;

export function loadQwenImage21VisionEncoder(context: KernelContext, source: ShardedSafeTensors, config: QwenImage21VisionConfig) {
  return withComponentContext(context, async () => {
    const [parameters, ops] = await loadWithKernels(readVisionParameters(context, source, config), () => loadKernels(visionOps));
    return new QwenImage21VisionEncoder(context, config, parameters, ops);
  });
}

export interface QwenImage21VisionConfig extends Qwen35VisionConfig {
  readonly deepstackLayers: readonly number[];
}

/** The tower's config; mean and std come from the processor (both 0.5 for Qwen-Image). */
export function qwenImage21VisionConfig(vision: Qwen3VLVisionJson, imageMean: readonly number[], imageStd: readonly number[]): QwenImage21VisionConfig {
  if (vision.hidden_act !== "gelu_pytorch_tanh") throw new Error(`Unsupported Qwen3-VL vision activation ${vision.hidden_act}`);
  if (vision.in_channels !== 3 || imageMean.length !== 3 || imageStd.length !== 3) throw new Error("Qwen3-VL vision expects RGB inputs");
  const config: QwenImage21VisionConfig = {
    depth: vision.depth,
    hiddenSize: vision.hidden_size,
    numHeads: vision.num_heads,
    headDim: vision.hidden_size / vision.num_heads,
    intermediateSize: vision.intermediate_size,
    patchSize: vision.patch_size,
    temporalPatchSize: vision.temporal_patch_size,
    spatialMergeSize: vision.spatial_merge_size,
    outHiddenSize: vision.out_hidden_size,
    numPositionEmbeddings: vision.num_position_embeddings,
    positionGridSide: Math.round(Math.sqrt(vision.num_position_embeddings)),
    // Qwen3VLVisionBlock and Qwen3VLVisionPatchMerger hard-code their LayerNorm epsilon.
    layerNormEps: 1e-6,
    ropeTheta: 10000,
    inChannels: vision.in_channels,
    imageMean: [imageMean[0], imageMean[1], imageMean[2]],
    imageStd: [imageStd[0], imageStd[1], imageStd[2]],
    deepstackLayers: [...vision.deepstack_visual_indexes],
  };
  validateQwen35VisionConfig(config);
  return config;
}

type VisionContext = Pick<KernelContext, "constant">;

/** The snapshot selection and the streamed uploads use the same tensor declarations. */
function visionPlan(config: QwenImage21VisionConfig, source?: ShardedSafeTensors) {
  const { hiddenSize: hidden, intermediateSize: inter, patchSize: p, inChannels: C, temporalPatchSize: T } = config;
  const merged = hidden * config.spatialMergeSize ** 2;
  const stream = new WeightStream<VisionContext>();
  function tensor<T>(path: string, shape: number[], upload: (bytes: Uint8Array, ctx: VisionContext) => T) {
    const name = `model.visual.${path}`;
    if (source) checkedWeightDtype(source, name, shape, ["BF16"]);
    let value: T;
    stream.register(name, (bytes, ctx) => { value = upload(bytes, ctx); });
    return () => value;
  }
  const vector = (name: string, size: number) => tensor(name, [size], (bytes, ctx) =>
    ctx.constant({ shape: [size], data: bf16BytesToFloat32(bytes) }));
  // Fused QKV stores three equal row ranges in both the matrix and its bias.
  function linear(name: string, outFeatures: number, inFeatures: number, parts = 1) {
    const rows = outFeatures * parts;
    const weight = tensor(`${name}.weight`, [rows, inFeatures], (bytes, ctx) =>
      split(bytes, parts, slice => ctx.constant(packedBf16(slice))));
    const bias = tensor(`${name}.bias`, [rows], (bytes, ctx) =>
      split(bytes, parts, slice => ctx.constant({ shape: [outFeatures], data: bf16BytesToFloat32(slice) })));
    return (part = 0): VisionLinear => ({ inFeatures, outFeatures, weight: weight()[part], bias: bias()[part] });
  }
  const patchWeight = tensor("patch_embed.proj.weight", [hidden, C, T, p, p], (bytes, ctx) => {
    // Fold the two temporal slices of [out, channel, time, y, x] for a still image.
    const patch = bf16BytesToFloat32(bytes), area = p * p;
    const slices = Array.from({ length: T }, (_, t) => {
      const slice = new Float32Array(hidden * C * area);
      for (let i = 0; i < slice.length; i += area) {
        const start = i * T + t * area;
        slice.set(patch.subarray(start, start + area), i);
      }
      return slice;
    });
    return ctx.constant({ shape: [hidden, C * area], data: foldPatchEmbedding(slices[0], slices[1]) });
  });
  const patchBias = vector("patch_embed.proj.bias", hidden);
  const positionTable = tensor("pos_embed.weight", [config.numPositionEmbeddings, hidden], bf16BytesToFloat32);
  const blocks = Array.from({ length: config.depth }, (_, i) => {
    const b = `blocks.${i}`;
    const norm1Weight = vector(`${b}.norm1.weight`, hidden), norm1Bias = vector(`${b}.norm1.bias`, hidden);
    const norm2Weight = vector(`${b}.norm2.weight`, hidden), norm2Bias = vector(`${b}.norm2.bias`, hidden);
    const qkv = linear(`${b}.attn.qkv`, hidden, hidden, 3), proj = linear(`${b}.attn.proj`, hidden, hidden);
    const fc1 = linear(`${b}.mlp.linear_fc1`, inter, hidden), fc2 = linear(`${b}.mlp.linear_fc2`, hidden, inter);
    return () => ({
      norm1Weight: norm1Weight(), norm1Bias: norm1Bias(), norm2Weight: norm2Weight(), norm2Bias: norm2Bias(),
      qkv: [qkv(0), qkv(1), qkv(2)] as const, proj: proj(), fc1: fc1(), fc2: fc2(),
    });
  });
  function merger(name: string, normWidth: number) {
    const scale = vector(`${name}.norm.weight`, normWidth), bias = vector(`${name}.norm.bias`, normWidth);
    const fc1 = linear(`${name}.linear_fc1`, merged, merged), fc2 = linear(`${name}.linear_fc2`, config.outHiddenSize, merged);
    return { scale, bias, fc1, fc2 };
  }
  const post = merger("merger", hidden);
  const deepstack = config.deepstackLayers.map((layer, index) => {
    const { scale, bias, fc1, fc2 } = merger(`deepstack_merger_list.${index}`, merged);
    return () => ({ layer, normWeight: scale(), normBias: bias(), fc1: fc1(), fc2: fc2() });
  });
  return { stream, parameters: (): VisionParameters => ({
    patchWeight: patchWeight(), patchBias: patchBias(), positionTable: positionTable(),
    blocks: blocks.map(block => block()), deepstack: deepstack.map(merge => merge()),
    postNormWeight: post.scale(), postNormBias: post.bias(), mergerFc1: post.fc1(), mergerFc2: post.fc2(),
  }) };
}

function split(bytes: Uint8Array, parts: number, upload: (slice: Uint8Array) => KernelGpuTensor) {
  const size = bytes.length / parts;
  return Array.from({ length: parts }, (_, i) => upload(bytes.subarray(i * size, (i + 1) * size)));
}

export function visionWeightNames(config: QwenImage21VisionConfig) {
  return visionPlan(config).stream.names();
}

export async function readVisionParameters(context: VisionContext, source: ShardedSafeTensors, config: QwenImage21VisionConfig) {
  const { stream, parameters } = visionPlan(config, source);
  await stream.load(source, context, {});
  return parameters();
}
