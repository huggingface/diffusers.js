// TRELLIS's sparse-structure decoder: a 3D convolutional decoder from a coarse latent volume to
// occupancy logits on a grid `2^(stages - 1)` times finer along each axis.
import type { KernelGpuTensor, KernelGraphBuilder, KernelSymbolicTensor } from "@huggingface/kernels";
import type { KernelGroup, LoadedKernels } from "../../kernels/pinned-kernel.ts";
import { requireWeight } from "../../loaders/component-weights.ts";
import { ComponentBase } from "../../loaders/hub.ts";
import { weightShapes, type DenseTensor, type WeightFile, type WeightShapes } from "../dense-layers.ts";

/** The `args` of the checkpoint's `SparseStructureDecoder` configuration. */
export interface TrellisSparseStructureDecoderConfig {
  readonly latent_channels: number;
  readonly out_channels: number;
  /** Channels of each stage; every stage but the last ends by doubling the resolution. */
  readonly channels: readonly number[];
  readonly num_res_blocks: number;
  readonly num_res_blocks_middle: number;
}

/** TRELLIS's `SparseStructureDecoder`: its configuration and its safetensors file. */
export class TrellisSparseStructureDecoder extends ComponentBase<TrellisSparseStructureDecoderConfig, WeightFile> {
  /** The component a weight file stores, with the configuration of its layout. */
  static from_checkpoint(config: TrellisSparseStructureDecoderConfig, source: WeightFile): TrellisSparseStructureDecoder { return new TrellisSparseStructureDecoder(config, source); }
}

const NORM_EPS = 1e-5;

/** The decoder's layers in order, as the checkpoint numbers them. */
function stages(c: TrellisSparseStructureDecoderConfig): { name: string; channels: number; upsampleTo?: number }[] {
  const layers: { name: string; channels: number; upsampleTo?: number }[] = [];
  for (let i = 0; i < c.num_res_blocks_middle; ++i) layers.push({ name: `middle_block.${i}`, channels: c.channels[0]! });
  let index = 0;
  c.channels.forEach((channels, stage) => {
    for (let i = 0; i < c.num_res_blocks; ++i) layers.push({ name: `blocks.${index++}`, channels });
    if (stage + 1 < c.channels.length) layers.push({ name: `blocks.${index++}`, channels, upsampleTo: c.channels[stage + 1]! });
  });
  return layers;
}

/** The decoder's weights by checkpoint name. */
export function trellisSparseStructureDecoderShapes(c: TrellisSparseStructureDecoderConfig): WeightShapes {
  const { shapes, norm } = weightShapes();
  const conv = (name: string, out: number, input: number) => {
    shapes[`${name}.weight`] = [out, input, 3, 3, 3];
    shapes[`${name}.bias`] = [out];
  };
  conv("input_layer", c.channels[0]!, c.latent_channels);
  for (const { name, channels, upsampleTo } of stages(c)) {
    if (upsampleTo !== undefined) {
      conv(`${name}.conv`, upsampleTo * 8, channels);
      continue;
    }
    for (const part of ["1", "2"]) {
      norm(`${name}.norm${part}`, channels);
      conv(`${name}.conv${part}`, channels, channels);
    }
  }
  norm("out_layer.0", c.channels.at(-1)!);
  conv("out_layer.2", c.out_channels, c.channels.at(-1)!);
  return shapes;
}

export const structureOps = {
  conv: "ai.onnx.Conv", norm: "com.xenova.ChannelLayerNorm", add: "ai.onnx.Add", transpose: "ai.onnx.Transpose",
} satisfies KernelGroup;
type StructureOps = LoadedKernels<typeof structureOps>;

/** Occupancy logits `[1, out_channels, D', H', W']` for a `[1, latent_channels, D, H, W]` latent volume. */
export function trellisSparseStructureLogits(g: KernelGraphBuilder, ops: StructureOps, c: TrellisSparseStructureDecoderConfig,
  weights: Readonly<Record<string, KernelGpuTensor>>, latent: DenseTensor): KernelSymbolicTensor {
  const weight = requireWeight(weights, "TRELLIS sparse structure decoder");
  const conv = (x: DenseTensor, name: string) =>
    g.op(ops.conv, { x, w: weight(`${name}.weight`), b: weight(`${name}.bias`) }, { attrs: { pads: [1, 1, 1, 1, 1, 1] } }).y;
  /** LayerNorm over the channels of each voxel, then SiLU. */
  const normSilu = (x: DenseTensor, name: string) => {
    const [, channels, d, h, w] = x.shape as number[], spatial = d! * h! * w!;
    return g.op(ops.norm, { xT: x.view({ shape: [1, channels!, spatial, 1] }), scaleT: weight(`${name}.weight`), biasT: weight(`${name}.bias`) },
      { args: { channels: channels!, spatial, rows: spatial, eps: NORM_EPS, silu: 1 } }).yT.view({ shape: x.shape });
  };
  let x = conv(latent, "input_layer");
  for (const { name, upsampleTo } of stages(c)) {
    if (upsampleTo === undefined) {
      const y = conv(normSilu(x, `${name}.norm1`), `${name}.conv1`);
      x = g.op(ops.add, { a: x, b: conv(normSilu(y, `${name}.norm2`), `${name}.conv2`) }).c;
      continue;
    }
    // A 3D pixel shuffle: each group of eight channels becomes a 2x2x2 block of voxels.
    const [, , d, h, w] = x.shape as number[];
    const blocks = conv(x, `${name}.conv`).view({ shape: [upsampleTo, 2, 2, 2, d!, h!, w!] });
    x = g.op(ops.transpose, { data: blocks }, { attrs: { perm: [0, 4, 1, 5, 2, 6, 3] } }).transposed
      .view({ shape: [1, upsampleTo, 2 * d!, 2 * h!, 2 * w!] });
  }
  return conv(normSilu(x, "out_layer.0"), "out_layer.2");
}

/**
 * Centers of the occupied cells of a `[size, size, size]` logit volume indexed `[z, y, x]`: `[cells, 3]`
 * xyz in the cube [-1, 1]^3, ordered by x, then y, then z. A cell is occupied when `sigmoid(logit) >= 0.5`, a logit of at least zero.
 */
export function occupiedCellCenters(logits: Float32Array, size: number): Float32Array {
  const cells: number[] = [], half = size / 2;
  for (let x = 0; x < size; ++x) for (let y = 0; y < size; ++y) for (let z = 0; z < size; ++z) {
    const logit = logits[(z * size + y) * size + x]!;
    if (!Number.isFinite(logit)) throw new Error("The structure decoder produced a non-finite occupancy");
    if (logit >= 0) cells.push((x + 0.5) / half - 1, (y + 0.5) / half - 1, (z + 0.5) / half - 1);
  }
  if (!cells.length) throw new Error("The image produced no occupied cells: check its alpha channel and framing");
  return Float32Array.from(cells);
}
