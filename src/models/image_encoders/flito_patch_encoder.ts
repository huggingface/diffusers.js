// FLiTo's image conditioning: DINOv2 hidden states from several depths, normalized together, beside
// a learned patch embedding of the premultiplied RGBA image that carries the object's silhouette.
import { compileGraph, type KernelContext, type KernelGpuTensor } from "@huggingface/kernels";
import { loadKernels, type KernelGroup } from "../../kernels/pinned-kernel.ts";
import { ComponentBase } from "../../loaders/hub.ts";
import { denseLayers, type WeightFile, type WeightShapes } from "../dense-layers.ts";
import { dinov2WithRegistersHiddenStates, patchOps, patchTokens, type Dinov2WithRegistersConfig } from "./dinov2_with_registers.ts";

/** Meta's DINOv2 backbones by the torch.hub names the checkpoint's `patch_encoder_name` builds on. */
const BACKBONES: Readonly<Record<string, Dinov2WithRegistersConfig>> = {
  dinov2_vitl14_reg: {
    image_size: 518, patch_size: 14, num_channels: 3, hidden_size: 1024, num_hidden_layers: 24, num_attention_heads: 16,
    mlp_ratio: 4, num_register_tokens: 4, layer_norm_eps: 1e-6,
  },
};

export interface FLiToPatchEncoderConfig {
  readonly backbone: Dinov2WithRegistersConfig;
  /** Zero-based backbone blocks whose outputs are concatenated, in order. */
  readonly layers: readonly number[];
}

/** The learned RGBA patch embedding, stored in the generator's checkpoint under `source.prefix`. */
export class FLiToPatchEncoder extends ComponentBase<FLiToPatchEncoderConfig, WeightFile> {
  /** The component a weight file stores, with the configuration of its layout. */
  static from_checkpoint(config: FLiToPatchEncoderConfig, source: WeightFile): FLiToPatchEncoder { return new FLiToPatchEncoder(config, source); }
}

/** `<backbone>_rgba_<layer>_<layer>...`, e.g. `dinov2_vitl14_reg_rgba_4_11_17_23`. */
export function flitoPatchEncoderConfig(name: string): FLiToPatchEncoderConfig {
  const [, backbone, layers] = /^(\w+?)_rgba((?:_\d+)+)$/.exec(name) ?? [];
  const config = backbone !== undefined && Object.hasOwn(BACKBONES, backbone) ? BACKBONES[backbone] : undefined;
  if (!config || !layers) throw new Error(`Unsupported FLiTo patch encoder ${name}`);
  const taps = layers.slice(1).split("_").map(Number);
  if (taps.some((layer, i) => layer >= config.num_hidden_layers || (i > 0 && layer <= taps[i - 1]!))) {
    throw new Error(`Unsupported FLiTo patch encoder ${name}`);
  }
  return { backbone: config, layers: taps };
}

/** Width of a conditioning token: one backbone state per tapped layer, then the RGBA embedding. */
export function flitoConditioningWidth({ backbone, layers }: FLiToPatchEncoderConfig): number {
  return (layers.length + 1) * backbone.hidden_size;
}

/** The learned RGBA patch embedding, and the rows that stand in for it at the class and register tokens. */
export function flitoPatchEncoderShapes({ backbone: c }: FLiToPatchEncoderConfig): WeightShapes {
  return {
    learnable_paddings: [1 + c.num_register_tokens, c.hidden_size],
    "learnable_model.weight": [c.hidden_size, c.num_channels + 1, c.patch_size, c.patch_size],
    "learnable_model.bias": [c.hidden_size],
  };
}

/** `nn.functional.layer_norm`'s default, for the parameter-free norm over the concatenated states. */
const FEATURE_NORM_EPS = 1e-5;
/** The backbone's color normalization, applied to the premultiplied color. */
const IMAGE_MEAN = [0.485, 0.456, 0.406] as const, IMAGE_STD = [0.229, 0.224, 0.225] as const;
/** Below this alpha a pixel of the encoder's input carries no color. */
const MIN_ALPHA = 1 / 255;

const imageOps = { patch: patchOps, resample: "com.xenova.ImageResampleNormalize" } satisfies KernelGroup;

/** One axis of a separable filter: per output sample its first source sample and tap count, and its weights padded to `taps`. */
export interface FilterAxis {
  readonly bounds: Int32Array;
  readonly weights: Float32Array;
  readonly taps: number;
}

/** `rows` rows of a straight-alpha RGBA image, one pixel per word, and the filters that resample them to the encoder's input. */
export interface FLiToImageSource {
  readonly words: Uint32Array;
  readonly rows: number;
  readonly width: number;
  readonly x: FilterAxis;
  readonly y: FilterAxis;
}

/**
 * Compile the image encoder for one image. `encode` premultiplies, resamples and normalizes the image on
 * the GPU, and writes `[tokens, width]` conditioning (`flitoConditioningWidth` wide) to the caller's tensor.
 */
export async function createFLiToImageEncoder(context: KernelContext, config: FLiToPatchEncoderConfig,
  backbone: Readonly<Record<string, KernelGpuTensor>>, patch: Readonly<Record<string, KernelGpuTensor>>,
  { words, rows, width: columns, x, y }: FLiToImageSource, conditioning: KernelGpuTensor) {
  const { patch: ops, resample } = await loadKernels(imageOps), c = config.backbone, size = c.image_size;
  // The packed rows, and one premultiplied RGBA value per row and output column.
  const { limits } = context.device, bytes = 4 * rows * Math.max(columns, 4 * size);
  if (bytes > Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize)) {
    throw new Error(`The image is too large for this device: ${rows} rows of ${columns} pixels need a ${bytes}-byte buffer`);
  }
  const graph = await compileGraph({ context, inputs: { image: { dtype: "uint32", shape: [rows, columns] } } }, (g, { image }) => {
    const [meanR, meanG, meanB] = IMAGE_MEAN, [stdR, stdG, stdB] = IMAGE_STD;
    // Normalized premultiplied color, then alpha: the backbone reads the color planes, the patch embedding all four.
    const planes = g.op(resample, {
      srcT: image,
      winXT: { data: x.bounds, shape: [size, 2] }, wgtXT: { data: x.weights, shape: [size, x.taps] },
      winYT: { data: y.bounds, shape: [size, 2] }, wgtYT: { data: y.weights, shape: [size, y.taps] },
    }, { args: {
      outW: size, outH: size, srcH: rows, srcW: columns, rowU32: columns, maxTapsX: x.taps, maxTapsY: y.taps, shiftX: 0, shiftY: 0,
      meanR, meanG, meanB, stdR, stdG, stdB, premultiply: 1, minAlpha: MIN_ALPHA,
    } }).outT;
    const pixels = planes.view({ shape: [1, c.num_channels, size, size] }), rgba = planes.view({ shape: [1, c.num_channels + 1, size, size] });
    const { weight, concat } = denseLayers(g, ops.dense, patch, "FLiTo patch encoder");
    const states = dinov2WithRegistersHiddenStates(g, ops, c, backbone, pixels, config.layers);
    const features = states.length * c.hidden_size;
    const normalized = g.op(ops.dense.layerNorm, { x: concat(states, 1), scale: { data: new Float32Array(features).fill(1), shape: [features] } },
      { attrs: { axis: -1, epsilon: FEATURE_NORM_EPS } }).y;
    const patches = patchTokens(g, ops, rgba, weight("learnable_model.weight"), weight("learnable_model.bias"));
    const embedded = concat([weight("learnable_paddings"), patches], 0);
    return { conditioning: g.op(ops.dense.concat, { inputs: [normalized, embedded] }, { attrs: { axis: 1 }, outputs: { concat_result: conditioning } }).concat_result };
  });
  return {
    encode: (): Promise<void> => graph.run({ image: words }),
    dispose: (): void => graph.destroy(),
  };
}
