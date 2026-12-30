// FLiTo's latent decoders. Both are Perceivers that read the object latent by cross-attention: the
// voxel decoder for a grid of queries that becomes a coarse structure latent, and the Gaussian
// decoder for the occupied cells of the decoded structure, each of which becomes a group of Gaussians.
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelGraphBuilder, type KernelSymbolicTensor } from "@huggingface/kernels";
import { loadKernels, type KernelGroup, type LoadedKernels } from "../../kernels/pinned-kernel.ts";
import { ComponentBase } from "../../loaders/hub.ts";
import {
  denseLayers, denseOps, weightShapes, type DenseLayers, type DenseTensor, type DenseWeights, type WeightFile, type WeightShapes,
} from "../dense-layers.ts";
import type { GaussianSplatsData } from "../../utils/gaussian-splats.ts";
import {
  structureOps, trellisSparseStructureLogits, type TrellisSparseStructureDecoderConfig,
} from "./trellis_sparse_structure_decoder.ts";

interface PerceiverConfig {
  /** Width of the object latent's tokens. */
  readonly dim_latent: number;
  /** Width of the decoder's own tokens. */
  readonly dim: number;
  readonly num_blocks: number;
  /** Width of every attention's queries, keys and values. */
  readonly attention_dim: number;
  readonly num_heads: number;
  readonly mlp_dim: number;
  /** Frequencies of the Fourier features that encode a query's position. */
  readonly position_bands: number;
}

export interface FLiToVoxelDecoderConfig extends PerceiverConfig {
  /** Queries along each axis of the cube. */
  readonly grid_size: number;
  readonly out_channels: number;
}

export interface FLiToGaussianDecoderConfig extends PerceiverConfig {
  /** Gaussians decoded for each occupied cell. */
  readonly gaussians_per_point: number;
  /** Spherical-harmonic coefficients per color channel. */
  readonly sh_coefficients: number;
  /** Side of the cubes that bound self-attention, in the [-1, 1] cube's units. */
  readonly window_size: number;
  /** A Gaussian sits within this distance of its cell's center along each axis. */
  readonly max_offset: number;
  /** A Gaussian's standard deviation along each of its axes lies between these. */
  readonly min_scale: number;
  readonly max_scale: number;
  /** Added to the decoded opacity logit. */
  readonly opacity_bias: number;
}

/** The decoders of the generator's latent tokenizer, stored in its checkpoint under `source.prefix`. */
export class FLiToVoxelDecoder extends ComponentBase<FLiToVoxelDecoderConfig, WeightFile> {
  /** The component a weight file stores, with the configuration of its layout. */
  static from_checkpoint(config: FLiToVoxelDecoderConfig, source: WeightFile): FLiToVoxelDecoder { return new FLiToVoxelDecoder(config, source); }
}
export class FLiToGaussianDecoder extends ComponentBase<FLiToGaussianDecoderConfig, WeightFile> {
  /** The component a weight file stores, with the configuration of its layout. */
  static from_checkpoint(config: FLiToGaussianDecoderConfig, source: WeightFile): FLiToGaussianDecoder { return new FLiToGaussianDecoder(config, source); }
}

const QUERY_NORM_EPS = 1e-5, NORM_EPS = 1e-6, QUERY_KEY_RMS_EPS = 1e-8;
/** A Gaussian's decoded shape: position offset, rotation quaternion and scale. */
const SHAPE_VALUES = 3 + 4 + 3;
const positionWidth = (bands: number) => 3 + 6 * bands;

/** `[points, 3]` positions as `[p, sin(p * bands), cos(p * bands)]` rows, one axis after another, in float32. */
export function fourierFeatures(points: Float32Array, bands: Float32Array): Float32Array {
  const count = points.length / 3, B = bands.length, width = positionWidth(B), out = new Float32Array(count * width);
  // Points on a grid share a few coordinates per axis, so each coordinate's sines, then cosines, are computed once.
  const waves = new Map<number, Float32Array>();
  for (let row = 0; row < count; ++row) for (let axis = 0; axis < 3; ++axis) {
    const p = points[row * 3 + axis]!, at = row * width + 3 + axis * B;
    let wave = waves.get(p);
    if (!wave) {
      const angles = bands.map(band => p * band);
      waves.set(p, wave = Float32Array.from({ length: 2 * B }, (_, i) => i < B ? Math.sin(angles[i]!) : Math.cos(angles[i - B]!)));
    }
    out[row * width + axis] = p;
    for (let b = 0; b < B; ++b) {
      out[at + b] = wave[b]!;
      out[at + 3 * B + b] = wave[B + b]!;
    }
  }
  return out;
}

/** A Perceiver's weights. `gated` MLPs are bias-free SwiGLU; the others are GELU MLPs. */
function perceiverShapes(w: ReturnType<typeof weightShapes>, prefix: string, c: PerceiverConfig, contextDim: number, gated: boolean): void {
  const { dim: D, attention_dim: A, mlp_dim: H } = c;
  const mlp = (name: string) => {
    if (gated) {
      w.linear(`${name}.w12`, 2 * H, D, false);
      w.linear(`${name}.w3`, D, H, false);
    } else {
      w.linear(`${name}.fc1`, H, D);
      w.linear(`${name}.fc2`, D, H);
    }
  };
  const attention = (name: string) => {
    w.shapes[`${name}.rmsnorm_q.scale`] = [A];
    w.shapes[`${name}.rmsnorm_k.scale`] = [A];
    w.linear(`${name}.linear_out`, D, A);
  };
  for (let i = 0; i < c.num_blocks; ++i) {
    const p = `${prefix}.${i}`;
    if (gated) w.linear(`${p}.kv_linear`, contextDim, contextDim, false);
    w.norm(`${p}.ca_layer.layernorm_q`, D);
    w.norm(`${p}.ca_layer.layernorm_kv`, contextDim);
    w.linear(`${p}.ca_layer.linear_q`, A, D);
    w.linear(`${p}.ca_layer.linear_kv`, 2 * A, contextDim);
    attention(`${p}.ca_layer`);
    w.norm(`${p}.ca_ln`, D);
    mlp(`${p}.ca_mlp`);
    for (const layer of [0, 1]) {
      w.norm(`${p}.ln1_layers.${layer}`, D);
      w.linear(`${p}.sa_layers.${layer}.linear_qkv`, 3 * A, D);
      attention(`${p}.sa_layers.${layer}`);
      w.norm(`${p}.ln2_layers.${layer}`, D);
      mlp(`${p}.mlp_layers.${layer}`);
    }
  }
}

/** A bias-free SwiGLU MLP whose first layer fuses the gate and the value projections. */
const swiglu = (l: DenseLayers, x: DenseTensor, name: string) => l.linear(
  l.siluMul(l.linear(x, `${name}.w12`, { bias: false, part: 0, parts: 2 }), l.linear(x, `${name}.w12`, { bias: false, part: 1, parts: 2 })),
  `${name}.w3`, { bias: false });

type SelfAttend = (q: DenseTensor, k: DenseTensor, v: DenseTensor) => KernelSymbolicTensor;
/** One of a block's two self-attentions over `[tokens, dim]` normalized rows. */
type SelfAttention = (layer: number, rows: DenseTensor, project: (rows: DenseTensor, attend?: SelfAttend) => KernelSymbolicTensor) => KernelSymbolicTensor;

/**
 * Each block reads the latent by cross-attention, then runs two self-attentions, with an MLP after
 * each of the three. Queries and keys are RMS-normalized over the whole attention width before the
 * head split. `selfAttention` replaces attention among all tokens.
 */
function perceiver(l: DenseLayers, prefix: string, c: PerceiverConfig, gated: boolean, tokens: DenseTensor, context: DenseTensor,
  selfAttention: SelfAttention = (_, rows, project) => project(rows)): DenseTensor {
  const mlp = (x: DenseTensor, name: string) => gated ? swiglu(l, x, name) : l.linear(l.gelu(l.linear(x, `${name}.fc1`), "tanh"), `${name}.fc2`);
  let x = tokens;
  for (let i = 0; i < c.num_blocks; ++i) {
    const p = `${prefix}.${i}`, ca = `${p}.ca_layer`;
    const memory = l.layerNorm(gated ? l.linear(context, `${p}.kv_linear`, { bias: false }) : context, `${ca}.layernorm_kv`, QUERY_NORM_EPS);
    const q = l.rms(l.linear(l.layerNorm(x, `${ca}.layernorm_q`, QUERY_NORM_EPS), `${ca}.linear_q`), `${ca}.rmsnorm_q`, QUERY_KEY_RMS_EPS);
    const k = l.rms(l.linear(memory, `${ca}.linear_kv`, { part: 0, parts: 2 }), `${ca}.rmsnorm_k`, QUERY_KEY_RMS_EPS);
    const read = l.attention(q, k, l.linear(memory, `${ca}.linear_kv`, { part: 1, parts: 2 }), c.num_heads);
    x = l.add(x, l.linear(read, `${ca}.linear_out`));
    x = l.add(x, mlp(l.layerNorm(x, `${p}.ca_ln`, NORM_EPS), `${p}.ca_mlp`));
    for (const layer of [0, 1]) {
      const sa = `${p}.sa_layers.${layer}`;
      const attended = selfAttention(layer, l.layerNorm(x, `${p}.ln1_layers.${layer}`, NORM_EPS), (rows, attend = (q, k, v) => l.attention(q, k, v, c.num_heads)) => {
        const q = l.rms(l.linear(rows, `${sa}.linear_qkv`, { part: 0, parts: 3 }), `${sa}.rmsnorm_q`, QUERY_KEY_RMS_EPS);
        const k = l.rms(l.linear(rows, `${sa}.linear_qkv`, { part: 1, parts: 3 }), `${sa}.rmsnorm_k`, QUERY_KEY_RMS_EPS);
        return l.linear(attend(q, k, l.linear(rows, `${sa}.linear_qkv`, { part: 2, parts: 3 })), `${sa}.linear_out`);
      });
      x = l.add(x, attended);
      x = l.add(x, mlp(l.layerNorm(x, `${p}.ln2_layers.${layer}`, NORM_EPS), `${p}.mlp_layers.${layer}`));
    }
  }
  return x;
}

// Voxel decoder.

/** The voxel decoder's weights by checkpoint name: `upload` on the device, `host` the position frequencies. */
export function flitoVoxelDecoderShapes(c: FLiToVoxelDecoderConfig): { upload: WeightShapes; host: WeightShapes } {
  const w = weightShapes(), G = c.grid_size;
  w.linear("input_linear", c.dim, c.dim_latent);
  w.shapes["net.init_query"] = [G, G, G, c.dim];
  w.linear("net.init_query_linear", c.dim, positionWidth(c.position_bands));
  perceiverShapes(w, "net.encoder.blocks", c, c.dim, false);
  w.norm("final_layer.norm_final", c.dim);
  w.linear("final_layer.linear", c.out_channels, c.dim);
  return { upload: w.shapes, host: { "net.zyx_pos_encoder.freq_bands": [c.position_bands] } };
}

const structureDecoderOps = { dense: denseOps, structure: structureOps } satisfies KernelGroup;

/**
 * Compile the object's structure: the voxel decoder turns the `[tokens, dim_latent]` latent into a
 * structure latent on its query grid, which the sparse-structure decoder upsamples to occupancy.
 * `decode` resolves to the logits of a cube indexed `[z, y, x]`, and the cube's side.
 */
export async function createFLiToStructureDecoder(context: KernelContext, c: FLiToVoxelDecoderConfig, voxel: DenseWeights,
  structureConfig: TrellisSparseStructureDecoderConfig, structure: Readonly<Record<string, KernelGpuTensor>>, latent: KernelGpuTensor) {
  const ops = await loadKernels(structureDecoderOps), G = c.grid_size, queries = G ** 3;
  // Queries sit at the centers of the grid's cells, in the order of the learned query table.
  const centers = new Float32Array(queries * 3);
  const coordinate = (index: number) => Math.fround(Math.fround(index + 0.5) / (G / 2)) - 1;
  for (let i = 0; i < queries; ++i) centers.set([coordinate(Math.floor(i / (G * G))), coordinate(Math.floor(i / G) % G), coordinate(i % G)], i * 3);
  const features = fourierFeatures(centers, voxel.host["net.zyx_pos_encoder.freq_bands"]!);
  const graph = await compileGraph({ context }, (g) => {
    const l = denseLayers(g, ops.dense, voxel.weights, "FLiTo voxel decoder");
    const memory = l.linear(latent, "input_linear");
    const start = l.add(l.weight("net.init_query").view({ shape: [queries, c.dim] }),
      l.linear({ data: features, shape: [queries, positionWidth(c.position_bands)] }, "net.init_query_linear"));
    const x = perceiver(l, "net.encoder.blocks", c, false, start, memory);
    const cells = l.float32(l.linear(l.layerNorm(x, "final_layer.norm_final", NORM_EPS), "final_layer.linear"));
    const volume = g.op(ops.dense.transpose, { data: cells }, { attrs: { perm: [1, 0] } }).transposed.view({ shape: [1, c.out_channels, G, G, G] });
    return { logits: trellisSparseStructureLogits(g, ops.structure, structureConfig, structure, volume) };
  });
  const size = graph.outputs.logits.shape.at(-1)!;
  return {
    async decode(): Promise<{ logits: Float32Array; size: number }> {
      await graph.run();
      return { logits: await graph.outputs.logits.read() as Float32Array, size };
    },
    dispose: (): void => graph.destroy(),
  };
}

// Gaussian decoder.

const HEADS = ["gs_output_shape_mlp", "gs_output_color_mlp"] as const;

/** The Gaussian decoder's weights by checkpoint name: `upload` on the device, `host` the position frequencies. */
export function flitoGaussianDecoderShapes(c: FLiToGaussianDecoderConfig): { upload: WeightShapes; host: WeightShapes } {
  const w = weightShapes(), D = c.dim;
  const head = (name: string, out: number) => {
    w.norm(`${name}.0`, D);
    w.linear(`${name}.1.w12`, 2 * D, D, false);
    w.linear(`${name}.1.w3`, D, D, false);
    w.norm(`${name}.2.norm_final`, D);
    w.linear(`${name}.2.linear`, out, D);
  };
  w.linear("point_linear", D, positionWidth(c.position_bands));
  head("point_mlp", D);
  perceiverShapes(w, "perceiver.blocks", c, c.dim_latent, true);
  head(HEADS[0], c.gaussians_per_point * SHAPE_VALUES);
  head(HEADS[1], c.gaussians_per_point * (1 + 3 * c.sh_coefficients));
  return { upload: w.shapes, host: { "xyz_encoding.freq_bands": [c.position_bands] } };
}

/**
 * Points grouped by the cube of side `size` that holds them, with the cubes' lattice moved by `shift`:
 * `order` lists the points window by window, `inverse` is each point's place in that list, and
 * `offsets`/`starts` describe the windows as a padded `[windows, longest]` batch of packed tokens.
 */
export function pointWindows(centers: Float32Array, size: number, shift: number) {
  const count = centers.length / 3, side = Math.floor((2 + shift) / size) + 1, ids = new Int32Array(count);
  for (let i = 0; i < count; ++i) {
    const cell = (axis: number) => Math.floor((centers[i * 3 + axis]! + 1 + shift) / size);
    ids[i] = (cell(0) * side + cell(1)) * side + cell(2);
  }
  const order = Int32Array.from({ length: count }, (_, i) => i).sort((a, b) => ids[a]! - ids[b]! || a - b);
  const inverse = new Int32Array(count), starts = [0];
  order.forEach((point, place) => {
    inverse[point] = place;
    if (place > 0 && ids[point] !== ids[order[place - 1]!]) starts.push(place);
  });
  starts.push(count);
  const windows = starts.length - 1;
  let longest = 0;
  for (let w = 0; w < windows; ++w) longest = Math.max(longest, starts[w + 1]! - starts[w]!);
  // Packed tokens take their window's leading slots; the slots left over are padding, listed last.
  const offsets = new Int32Array(windows * longest);
  let padding = count;
  for (let w = 0; w < windows; ++w) {
    const length = starts[w + 1]! - starts[w]!;
    for (let slot = 0; slot < longest; ++slot) offsets[slot < length ? starts[w]! + slot : padding++] = w * longest + slot;
  }
  return { order, inverse, offsets, starts: Int32Array.from(starts), windows, longest };
}

export const splatOps = {
  add: "ai.onnx.Add", mul: "ai.onnx.Mul", div: "ai.onnx.Div", slice: "ai.onnx.Slice", sigmoid: "ai.onnx.Sigmoid", sqrt: "ai.onnx.Sqrt",
  norm: "ai.onnx.ReduceL2", clip: "ai.onnx.Clip",
} satisfies KernelGroup;

/** The Gaussians of `[cells, 3]` centers from the decoder's `[cells, gaussians_per_point * values]` shape and color values. */
export function flitoGaussians(g: KernelGraphBuilder, ops: LoadedKernels<typeof splatOps>, c: FLiToGaussianDecoderConfig,
  centers: Float32Array, shape: DenseTensor, color: DenseTensor): Record<keyof GaussianSplatsData, KernelSymbolicTensor> {
  const cells = centers.length / 3, per = c.gaussians_per_point, count = cells * per, colorValues = 1 + 3 * c.sh_coefficients;
  const scalar = (value: number) => ({ data: Float32Array.of(value), shape: [1] });
  const index = (value: number) => ({ data: Int32Array.of(value), shape: [1] });
  /** Values `[start, end)` of each Gaussian's `values`. */
  const values = (x: DenseTensor, width: number, start: number, end: number) =>
    g.op(ops.slice, { data: x.view({ shape: [count, width] }), starts: index(start), ends: index(end), axes: index(1) }).output;
  const sigmoid = (x: KernelSymbolicTensor) => g.op(ops.sigmoid, { x }).y;
  const scaled = (a: KernelSymbolicTensor, factor: number) => g.op(ops.mul, { a, b: scalar(factor) }).c;
  const shifted = (a: KernelSymbolicTensor, term: number) => g.op(ops.add, { a, b: scalar(term) }).c;
  const offsets = scaled(shifted(scaled(sigmoid(values(shape, SHAPE_VALUES, 0, 3)), 2), -1), c.max_offset);
  const rotation = values(shape, SHAPE_VALUES, 3, 7), length = g.op(ops.norm, { data: rotation }, { attrs: { axes: [1], keepdims: 1 } }).reduced;
  const scale = scaled(sigmoid(values(shape, SHAPE_VALUES, 7, 10)), c.max_scale);
  return {
    positions: g.op(ops.add, { a: offsets.view({ shape: [cells, per, 3] }), b: { data: centers, shape: [cells, 1, 3] } }).c,
    rotations: g.op(ops.div, { a: rotation, b: g.op(ops.clip, { input: length, min: { data: Float32Array.of(1e-12), shape: [] } }).output }).c,
    scales: g.op(ops.sqrt, { x: shifted(g.op(ops.mul, { a: scale, b: scale }).c, c.min_scale ** 2) }).y,
    opacity_logits: shifted(values(color, colorValues, 0, 1), c.opacity_bias),
    sh: values(color, colorValues, 1, colorValues),
  };
}

const gaussianOps = {
  dense: denseOps, splat: splatOps, gather: "ai.onnx.Gather", packed: "com.microsoft.PackedMultiHeadAttention",
} satisfies KernelGroup;

/**
 * Compile the Gaussian decoder for one object's occupied cells (`[cells, 3]` xyz centers). Each cell
 * reads the `[tokens, dim_latent]` latent and attends to the cells in its window, on two lattices
 * half a window apart. `decode` resolves to the cells' Gaussians.
 */
export async function createFLiToGaussianDecoder(context: KernelContext, c: FLiToGaussianDecoderConfig, { weights, host }: DenseWeights,
  latent: KernelGpuTensor, centers: Float32Array) {
  const ops = await loadKernels(gaussianOps), cells = centers.length / 3, headDim = c.attention_dim / c.num_heads;
  const features = fourierFeatures(centers, host["xyz_encoding.freq_bands"]!);
  const lattices = [0, c.window_size / 2].map(shift => pointWindows(centers, c.window_size, shift));
  const graph = await compileGraph({ context }, (g) => {
    const l = denseLayers(g, ops.dense, weights, "FLiTo Gaussian decoder");
    const gather = (data: DenseTensor, indices: Int32Array) =>
      g.op(ops.gather, { data, indices: { data: indices, shape: [cells] } }, { attrs: { axis: 0 } }).output;
    const head = (x: DenseTensor, name: string) => l.linear(
      l.layerNorm(swiglu(l, l.layerNorm(x, `${name}.0`, NORM_EPS), `${name}.1`), `${name}.2.norm_final`, NORM_EPS), `${name}.2.linear`);
    const start = head(l.linear({ data: features, shape: [cells, positionWidth(c.position_bands)] }, "point_linear"), "point_mlp");
    const x = perceiver(l, "perceiver.blocks", c, true, start, latent, (layer, rows, project) => {
      const { order, inverse, offsets, starts, windows, longest } = lattices[layer]!;
      // Projections act on each row alone, so they run in window order and only the result returns to cell order.
      return gather(project(gather(rows, order), (q, k, v) => g.op(ops.packed, {
        queryT: q, keyT: k, valueT: v, tokenOffsetT: { data: offsets, shape: [windows, longest] }, cumulativeSequenceLengthT: { data: starts, shape: [windows + 1] },
      }, { attrs: { num_heads: c.num_heads, scale: 1 / Math.sqrt(headDim) } }).outputT), inverse);
    });
    return flitoGaussians(g, ops.splat, c, centers, l.float32(head(x, HEADS[0])), l.float32(head(x, HEADS[1])));
  });
  return {
    async decode(): Promise<GaussianSplatsData> {
      await graph.run();
      const read = async (name: keyof GaussianSplatsData) => await graph.outputs[name].read() as Float32Array;
      const [positions, rotations, scales, opacity_logits, sh] = await Promise.all(
        [read("positions"), read("rotations"), read("scales"), read("opacity_logits"), read("sh")]);
      return { positions, rotations, scales, opacity_logits, sh };
    },
    dispose: (): void => graph.destroy(),
  };
}
