// Transformers' `Dinov2WithRegistersModel`, run at its native resolution for the hidden states an
// image-conditioned pipeline taps: no position interpolation, masking or final LayerNorm.
import type { KernelGpuTensor, KernelGraphBuilder, KernelSymbolicTensor } from "@huggingface/kernels";
import type { KernelGroup, LoadedKernels } from "../../kernels/pinned-kernel.ts";
import { ComponentBase } from "../../loaders/hub.ts";
import { denseLayers, denseOps, weightShapes, type DenseTensor, type WeightFile, type WeightShapes } from "../dense-layers.ts";

/** The fields of Transformers' `Dinov2WithRegistersConfig` this encoder reads. */
export interface Dinov2WithRegistersConfig {
  readonly image_size: number;
  readonly patch_size: number;
  readonly num_channels: number;
  readonly hidden_size: number;
  readonly num_hidden_layers: number;
  readonly num_attention_heads: number;
  readonly mlp_ratio: number;
  readonly num_register_tokens: number;
  readonly layer_norm_eps: number;
}

/** Transformers' `Dinov2WithRegistersModel`: its configuration and its `model.safetensors`. */
export class Dinov2WithRegistersModel extends ComponentBase<Dinov2WithRegistersConfig, WeightFile> {
  /** The component a weight file stores, with the configuration of its layout. */
  static from_checkpoint(config: Dinov2WithRegistersConfig, source: WeightFile): Dinov2WithRegistersModel { return new Dinov2WithRegistersModel(config, source); }
}

/** The class token, the register tokens and one token per patch. */
export function dinov2WithRegistersTokens(c: Dinov2WithRegistersConfig): number {
  return 1 + c.num_register_tokens + (c.image_size / c.patch_size) ** 2;
}

/** The encoder's weights by checkpoint name, for the first `layers` blocks. */
export function dinov2WithRegistersShapes(c: Dinov2WithRegistersConfig, layers = c.num_hidden_layers): WeightShapes {
  const D = c.hidden_size, inner = c.mlp_ratio * D, patches = (c.image_size / c.patch_size) ** 2;
  const { shapes, linear, norm } = weightShapes();
  shapes["embeddings.cls_token"] = [1, 1, D];
  shapes["embeddings.register_tokens"] = [1, c.num_register_tokens, D];
  shapes["embeddings.position_embeddings"] = [1, 1 + patches, D];
  shapes["embeddings.patch_embeddings.projection.weight"] = [D, c.num_channels, c.patch_size, c.patch_size];
  shapes["embeddings.patch_embeddings.projection.bias"] = [D];
  for (let i = 0; i < layers; ++i) {
    const p = `encoder.layer.${i}`;
    for (const projection of ["attention.attention.query", "attention.attention.key", "attention.attention.value", "attention.output.dense"]) {
      linear(`${p}.${projection}`, D, D);
    }
    linear(`${p}.mlp.fc1`, inner, D);
    linear(`${p}.mlp.fc2`, D, inner);
    for (const part of ["1", "2"]) {
      norm(`${p}.norm${part}`, D);
      shapes[`${p}.layer_scale${part}.lambda1`] = [D];
    }
  }
  return shapes;
}

export const patchOps = { dense: denseOps, conv: "ai.onnx.Conv" } satisfies KernelGroup;
type PatchOps = LoadedKernels<typeof patchOps>;

/** A strided patch convolution of `[1, channels, size, size]` pixels as `[patches, width]` tokens, in row-major patch order. */
export function patchTokens(g: KernelGraphBuilder, ops: PatchOps, pixels: DenseTensor, w: KernelGpuTensor, b: KernelGpuTensor): KernelSymbolicTensor {
  const [width, , patch] = w.shape as [number, number, number];
  const grid = g.op(ops.conv, { x: pixels, w, b }, { attrs: { strides: [patch, patch] } }).y;
  const patches = grid.shape[2]! * grid.shape[3]!;
  return g.op(ops.dense.transpose, { data: grid.view({ shape: [width, patches] }) }, { attrs: { perm: [1, 0] } }).transposed;
}

/**
 * `hidden_states[layer + 1]` for each of `layers` (zero-based block indices, ascending): the output of
 * that block for `[class; registers; patches]` tokens, `[tokens, hidden_size]` each. `pixels` is
 * `[1, num_channels, image_size, image_size]`, normalized as the checkpoint expects.
 */
export function dinov2WithRegistersHiddenStates(g: KernelGraphBuilder, ops: PatchOps, c: Dinov2WithRegistersConfig,
  weights: Readonly<Record<string, KernelGpuTensor>>, pixels: DenseTensor, layers: readonly number[]): KernelSymbolicTensor[] {
  const { weight, add, mul, concat, linear, layerNorm, gelu, attention } = denseLayers(g, ops.dense, weights, "DINOv2");
  const D = c.hidden_size, patches = (c.image_size / c.patch_size) ** 2;
  const projection = "embeddings.patch_embeddings.projection", positions = weight("embeddings.position_embeddings");
  // Registers take no position: they sit between the class token and the patches after positions are added.
  const classToken = add(weight("embeddings.cls_token").view({ shape: [1, D] }), positions.view({ shape: [1, D] }));
  const patchRows = add(patchTokens(g, ops, pixels, weight(`${projection}.weight`), weight(`${projection}.bias`)),
    positions.view({ elementOffset: D, shape: [patches, D] }));
  let x = concat([classToken, weight("embeddings.register_tokens").view({ shape: [c.num_register_tokens, D] }), patchRows], 0);

  const states: KernelSymbolicTensor[] = [];
  for (let i = 0; i <= layers.at(-1)!; ++i) {
    const p = `encoder.layer.${i}`, attn = `${p}.attention.attention`;
    const h = layerNorm(x, `${p}.norm1`, c.layer_norm_eps);
    const attended = linear(attention(linear(h, `${attn}.query`), linear(h, `${attn}.key`), linear(h, `${attn}.value`), c.num_attention_heads),
      `${p}.attention.output.dense`);
    x = add(x, mul(attended, weight(`${p}.layer_scale1.lambda1`)));
    const mlp = linear(gelu(linear(layerNorm(x, `${p}.norm2`, c.layer_norm_eps), `${p}.mlp.fc1`), "none"), `${p}.mlp.fc2`);
    x = add(x, mul(mlp, weight(`${p}.layer_scale2.lambda1`)));
    if (layers.includes(i)) states.push(x);
  }
  return states;
}
