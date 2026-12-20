/** Kernels and resident weights for the Qwen-Image VAE and Wan's causal video VAE, and the layers they share. */
import type { KernelContext, KernelGpuTensor, KernelGraphBuilder, KernelSymbolicTensor } from "@huggingface/kernels";
import type { ShardedSafeTensors } from "../../utils/safetensors/sharded-reader.ts";
import { uploadWeights } from "../../loaders/upload-weights.ts";
import { loadWithKernels, withComponentContext } from "../../loaders/weight-plan.ts";
import { requireWeight } from "../../loaders/component-weights.ts";
import { loadKernels, pinnedKernel, type KernelGroup, type PinnedKernel } from "../../kernels/pinned-kernel.ts";

/** Record weight shapes for one VAE encoder or decoder in traversal order. */
export function vaeWeightInventory(convolutionRank: 2 | 3) {
  const shapes: Record<string, readonly number[]> = {};
  const defaultKernel = new Array<number>(convolutionRank).fill(3);
  const pointwiseKernel = new Array<number>(convolutionRank).fill(1);
  const conv = (name: string, from: number, to: number, kernel: readonly number[] = defaultKernel): void => {
    shapes[`${name}.weight`] = [to, from, ...kernel];
    shapes[`${name}.bias`] = [to];
  };
  const pointwise = (name: string, from: number, to: number) => conv(name, from, to, pointwiseKernel);
  const norm = (name: string, channels: number): void => { shapes[`${name}.gamma`] = [channels, 1, 1, 1]; };
  const resnet = (name: string, from: number, to: number): void => {
    norm(`${name}.norm1`, from);
    conv(`${name}.conv1`, from, to);
    norm(`${name}.norm2`, to);
    conv(`${name}.conv2`, to, to);
    if (from !== to) pointwise(`${name}.conv_shortcut`, from, to);
  };
  const midBlock = (name: string, channels: number): void => {
    resnet(`${name}.resnets.0`, channels, channels);
    // Mid-block attention is spatial even when the surrounding convolutions span time.
    const attention = `${name}.attentions.0`;
    shapes[`${attention}.norm.gamma`] = [channels, 1, 1];
    conv(`${attention}.to_qkv`, channels, 3 * channels, [1, 1]);
    conv(`${attention}.proj`, channels, channels, [1, 1]);
    resnet(`${name}.resnets.1`, channels, channels);
  };
  return { shapes, conv, pointwise, norm, resnet, midBlock };
}

const sharedOps = {
  add: "ai.onnx.Add", attention: "ai.onnx.Attention", conv: "ai.onnx.Conv",
  reduceL2: "ai.onnx.ReduceL2", resize: "ai.onnx.Resize",
  transpose: "ai.onnx.Transpose", norm: "com.xenova.ChannelL2NormScale",
} satisfies KernelGroup;

/** Each QKV plane starts one channel-major feature map after the previous one. */
export function alignedPlane(context: KernelContext, elements: number) {
  return (elements * Float32Array.BYTES_PER_ELEMENT) % context.device.limits.minStorageBufferOffsetAlignment === 0;
}

export async function vaeOps(dtype: "F32" | "BF16") {
  const [ops, widen] = await Promise.all([loadKernels(sharedOps), dtype === "BF16" ? pinnedKernel("com.xenova.FloatWiden") : undefined]);
  return { ...ops, widen };
}

export interface VaeKernels {
  readonly context: KernelContext;
  readonly weights: Readonly<Record<string, KernelGpuTensor>>;
  readonly shapes: Readonly<Record<string, readonly number[]>>;
  readonly ops: Awaited<ReturnType<typeof vaeOps>>;
}

export function loadVaeKernels(context: KernelContext, source: ShardedSafeTensors, shapes: VaeKernels["shapes"]): Promise<VaeKernels> {
  return withComponentContext(context, async () => {
    const dtype = source.info(Object.keys(shapes)[0]!).dtype;
    if (dtype !== "BF16" && dtype !== "F32") throw new Error(`Unsupported VAE dtype ${dtype}`);
    // Bias and normalization vectors are small. Widening them once avoids a
    // graph dispatch at every layer, while BF16 convolution filters stay packed.
    const upload = uploadWeights(context, source, shapes, {
      dtypes: [dtype],
      convert: (name) => dtype === "F32" || !name.endsWith(".weight") ? "float32" : undefined,
    });
    const [weights, ops] = await loadWithKernels(upload, () => vaeOps(dtype));
    return { context, weights, shapes, ops };
  });
}

type Tensor = KernelSymbolicTensor;

export function vaeLayers(g: KernelGraphBuilder, { ops, weights, shapes, context }: VaeKernels) {
  const raw = requireWeight(weights, "VAE");
  const weight = (name: string) => {
    const tensor = raw(name);
    if (tensor.dtype === "float32") return tensor;
    const shape = shapes[name];
    const count = shape.reduce((a, b) => a * b, 1);
    return g.op(ops.widen!, { bitsT: tensor }, { args: { count } }).yT.view({ shape });
  };
  const add = (a: Tensor, b: Tensor) => g.op(ops.add, { a, b }).c;
  const conv = (name: string, x: Tensor, kernel: number,
    options: { downsample?: boolean; y?: KernelGpuTensor } = {}) => {
    const pad = Math.floor(kernel / 2);
    return g.op(ops.conv, { x, w: weight(`${name}.weight`), b: weight(`${name}.bias`) }, {
      attrs: options.downsample ? { pads: [0, 0, 1, 1], strides: [2, 2] } : { pads: [pad, pad, pad, pad] },
      ...(options.y && { outputs: { y: options.y } }),
    }).y;
  };
  const norm = (name: string, x: Tensor, applySilu = false) => {
    const channels = x.shape[1];
    const l2 = g.op(ops.reduceL2, { data: x }, { attrs: { axes: [1], keepdims: 1 } }).reduced;
    const gamma = weight(`${name}.gamma`).view({ shape: [channels] });
    return g.op(ops.norm, { xT: x, l2T: l2, gammaT: gamma }, { args: { eps: 1e-12, channelScale: Math.sqrt(channels), applySilu } }).yT;
  };
  const resnet = (name: string, x: Tensor, outC: number) => {
    const shortcut = x.shape[1] === outC ? x : conv(`${name}.conv_shortcut`, x, 1);
    const hidden = conv(`${name}.conv1`, norm(`${name}.norm1`, x, true), 3);
    return add(conv(`${name}.conv2`, norm(`${name}.norm2`, hidden, true), 3), shortcut);
  };
  const attention = (name: string, x: Tensor, slice: PinnedKernel<"ai.onnx.Slice"> | undefined) => {
    const [, C, H, W] = x.shape, N = H * W;
    const qkv = conv(`${name}.to_qkv`, norm(`${name}.norm`, x), 1);
    const index = (n: number) => ({ data: Int32Array.of(n), shape: [1] });
    const toSequence = (i: number) => {
      // Q, K and V occupy contiguous channel planes. Bind a view wherever the
      // offset is legal on this device; Slice also handles odd, unaligned images.
      const offset = i * C * N;
      const cn = alignedPlane(context, offset)
        ? qkv.view({ elementOffset: offset, shape: [C, N] })
        : g.op(slice!, { data: qkv, starts: index(i * C), ends: index((i + 1) * C), axes: index(1) },
          { outputs: { output: { shape: [1, C, H, W] } } }).output.view({ shape: [C, N] });
      return g.op(ops.transpose, { data: cn }, { attrs: { perm: [1, 0] } }).transposed.view({ shape: [1, N, C] });
    };
    const attended = g.op(ops.attention, { q: toSequence(0), k: toSequence(1), v: toSequence(2) },
      { attrs: { q_num_heads: 1, kv_num_heads: 1, scale: 1 / Math.sqrt(C) } }).y;
    const channels = g.op(ops.transpose, { data: attended.view({ shape: [N, C] }) }, { attrs: { perm: [1, 0] } }).transposed;
    return add(conv(`${name}.proj`, channels.view({ shape: x.shape }), 1), x);
  };
  const midBlock = (name: string, x: Tensor, slice: PinnedKernel<"ai.onnx.Slice"> | undefined) => {
    const hidden = resnet(`${name}.resnets.0`, x, x.shape[1]);
    const attended = attention(`${name}.attentions.0`, hidden, slice);
    return resnet(`${name}.resnets.1`, attended, x.shape[1]);
  };
  const upsample = (x: Tensor) => {
    const [n, channels, height, width] = x.shape;
    return g.op(ops.resize, { x }, { attrs: { mode: "nearest", coordinate_transformation_mode: "asymmetric", nearest_mode: "floor" },
      outputs: { y: { shape: [n, channels, height * 2, width * 2] } } }).y;
  };
  return { weight, add, conv, norm, resnet, attention, midBlock, upsample };
}

export async function readVaeOutput(tensor: KernelGpuTensor): Promise<Float32Array> {
  const output = await tensor.read();
  if (!(output instanceof Float32Array)) throw new Error("Expected float32 VAE output");
  return output;
}
