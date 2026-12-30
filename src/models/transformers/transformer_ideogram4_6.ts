// Ideogram 4.6 denoises a single sequence of text, reference-image and image tokens. The NF4 checkpoint
// fuses the three attention projections into qkv and stores the output projection as o.
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelGraphBuilder, type KernelSymbolicTensor } from "@huggingface/kernels";
import { loadKernels, type KernelGroup, type LoadedKernels } from "../../kernels/pinned-kernel.ts";
import { ComponentBase, type FromPretrainedOptions } from "../../loaders/hub.ts";
import { readComponentFiles, readComponentWeights, requireWeight, type ComponentWeightFiles } from "../../loaders/component-weights.ts";
import { loraTargets, type LoraGpuLayers } from "../../loaders/lora-weights.ts";
import { loadNf4Weights, type Nf4LoadPlan, type Nf4Weights } from "../../quantizers/bnb/nf4.ts";
import { nf4Projection } from "../projections.ts";

/** `transformer/config.json`. */
interface Ideogram46TransformerConfig {
  in_channels: number;
  ref_in_channels: number;
  num_layers: number;
  attention_head_dim: number;
  num_attention_heads: number;
  intermediate_size: number;
  adaln_dim: number;
  llm_features_dim: number;
  mrope_section: readonly number[];
  rope_theta: number;
  norm_eps: number;
}

/** `Ideogram46Transformer2DModel`: the denoiser, from the NF4 checkpoint. */
export class Ideogram46Transformer2DModel extends ComponentBase<Ideogram46TransformerConfig, ComponentWeightFiles> {
  static async from_pretrained(pretrained_model_name_or_path: string,
    options: FromPretrainedOptions & { token?: string } = {}): Promise<Ideogram46Transformer2DModel> {
    const { config, source } = await readComponentFiles<Ideogram46TransformerConfig>(
      "Ideogram46Transformer2DModel", pretrained_model_name_or_path, "transformer", options, "Ideogram46Pipeline",
    );
    return new Ideogram46Transformer2DModel(config, source);
  }
}

/** Image positions start here on every axis, past every text position. */
const IDEOGRAM46_IMAGE_POSITION_OFFSET = 65536;

const f32 = Math.fround;

/**
 * `Ideogram46EmbedScalar`'s sinusoidal embedding of model time `t` in [0, 1], in PyTorch's float32
 * arithmetic: `1e4 * t` times `exp(-k * log(1e4) / (dim / 2 - 1))`, sines then cosines. The angles
 * reach 1e4 radians, where the float32 rounding of each product is part of the result.
 */
export function ideogram46TimestepEmbedding(t: number, dim: number): Float32Array {
  const half = dim / 2, out = new Float32Array(dim);
  const scaled = f32(f32(1e4) * f32(t)), step = f32(-Math.log(1e4) / (half - 1));
  for (let k = 0; k < half; ++k) {
    const angle = f32(scaled * f32(Math.exp(f32(k * step))));
    out[k] = f32(Math.sin(angle));
    out[half + k] = f32(Math.cos(angle));
  }
  return out;
}

/** Reference images' latent tokens, `[tokens, ref_in_channels]` in image order, and each image's grid of them. */
export interface Ideogram46References {
  readonly latents: KernelGpuTensor;
  readonly grids: readonly (readonly [height: number, width: number])[];
}

/**
 * Ideogram46MRoPE's cosine and sine for each row of `[text; references; image]`, one per rotated pair
 * (`[rows, headDim / 2]`): text token i sits at (i, i, i), image token (y, x) at
 * (0, y, x) + IMAGE_POSITION_OFFSET. A reference's tokens count from the position after the text, or one
 * past the longer side of the reference before it. Frequency j reads the row axis when `j % 3 == 1` and the column
 * axis when `j % 3 == 2`, within three times that axis's section; the frame axis otherwise. Angles
 * are float32 products, as the model computes them with autocast off.
 */
export function ideogram46RopeTables(c: Pick<Ideogram46TransformerConfig, "attention_head_dim" | "rope_theta" | "mrope_section">,
  textTokens: number, gridH: number, gridW: number, references: Ideogram46References["grids"] = []): { cos: Float32Array; sin: Float32Array } {
  const hd = c.attention_head_dim, half = hd / 2, [, sectionH, sectionW] = c.mrope_section;
  const positions = Array.from({ length: textTokens }, (_, i) => [i, i, i]);
  const grid = (height: number, width: number, start: number) => {
    for (let i = 0; i < height * width; ++i) positions.push([start, start + Math.floor(i / width), start + i % width]);
  };
  let start = textTokens;
  for (const [height, width] of references) {
    grid(height, width, start);
    start += Math.max(height, width) + 1;
  }
  grid(gridH, gridW, IDEOGRAM46_IMAGE_POSITION_OFFSET);
  const invFreq = Float32Array.from({ length: half }, (_, j) => f32(1 / f32(Math.pow(c.rope_theta, f32((2 * j) / hd)))));
  const axisOf = Int32Array.from({ length: half }, (_, j) => j % 3 === 1 && j < 3 * sectionH! ? 1 : j % 3 === 2 && j < 3 * sectionW! ? 2 : 0);
  const cos = new Float32Array(positions.length * half), sin = new Float32Array(positions.length * half);
  for (const [row, position] of positions.entries()) {
    for (let j = 0; j < half; ++j) {
      const angle = f32(invFreq[j]! * position[axisOf[j]!]!);
      cos[row * half + j] = Math.cos(angle);
      sin[row * half + j] = Math.sin(angle);
    }
  }
  return { cos, sin };
}

/** The weights, by checkpoint name. */
export function transformerPlan(c: Ideogram46TransformerConfig): Nf4LoadPlan {
  const inner = c.num_attention_heads * c.attention_head_dim, hd = c.attention_head_dim, inter = c.intermediate_size;
  const quant: Record<string, readonly [number, number]> = {};
  const dense: Record<string, { shape: readonly number[]; words?: boolean }> = {
    "llm_cond_norm.weight": { shape: [c.llm_features_dim] },
    "embed_image_indicator.weight": { shape: [2, inner] },
    "reference_latent_indicator.weight": { shape: [2, inner] },
  };
  function linear(name: string, out: number, input: number) {
    quant[`${name}.weight`] = [out, input];
    dense[`${name}.bias`] = { shape: [out] };
  }
  linear("input_proj", inner, c.in_channels);
  linear("ref_latent_proj", inner, c.ref_in_channels);
  linear("llm_cond_proj", inner, c.llm_features_dim);
  linear("t_embedding.mlp_in", inner, inner);
  linear("t_embedding.mlp_out", inner, inner);
  linear("adaln_proj", c.adaln_dim, inner);
  linear("final_layer.adaln_modulation", inner, c.adaln_dim);
  linear("final_layer.linear", c.in_channels, inner);

  for (let i = 0; i < c.num_layers; ++i) {
    const p = `layers.${i}`;
    quant[`${p}.attention.qkv.weight`] = [3 * inner, inner];
    quant[`${p}.attention.o.weight`] = [inner, inner];
    quant[`${p}.feed_forward.w1.weight`] = [inter, inner];
    quant[`${p}.feed_forward.w3.weight`] = [inter, inner];
    quant[`${p}.feed_forward.w2.weight`] = [inner, inter];
    // Kept in BF16 by the checkpoint: read as stored, two values to a word.
    dense[`${p}.adaln_modulation.weight`] = { shape: [4 * inner, c.adaln_dim], words: true };
    dense[`${p}.adaln_modulation.bias`] = { shape: [4 * inner] };
    dense[`${p}.attention.norm_q.weight`] = { shape: [hd] };
    dense[`${p}.attention.norm_k.weight`] = { shape: [hd] };
    for (const norm of ["attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"]) dense[`${p}.${norm}.weight`] = { shape: [inner] };
  }
  return { quant, dense };
}

/** The original checkpoint fuses the query, key and value projections, in that order. */
export const IDEOGRAM46_LORA_NAMES = {
  "attention.qkv": ["attention.to_q", "attention.to_k", "attention.to_v"], "attention.o": ["attention.to_out.0"],
};

/** A checkpoint projection's Diffusers module name; `part` picks one of a fused projection's. */
const diffusersModule = (name: string, part = 0): string => loraTargets(name, IDEOGRAM46_LORA_NAMES)[part]!;

/** The denoiser's linears by Diffusers' module names, the weight shapes a LoRA file is checked against. */
export function ideogram46LoraShapes(c: Ideogram46TransformerConfig): Record<string, readonly number[]> {
  const { quant, dense } = transformerPlan(c), shapes: Record<string, readonly number[]> = {};
  for (const [weight, [out, input]] of Object.entries(quant)) {
    const name = weight.slice(0, -".weight".length);
    const modules = loraTargets(name, IDEOGRAM46_LORA_NAMES);
    for (const module of modules) shapes[`${module}.weight`] = [out / modules.length, input];
  }
  for (const [name, { shape }] of Object.entries(dense)) if (name.endsWith(".adaln_modulation.weight")) shapes[name] = shape;
  return shapes;
}

const ideogram46Ops = {
  euler: "com.xenova.FlowMatchEulerStep", bnb4: "com.microsoft.MatMulBnb4", matmul: "com.xenova.GgufLinear", add: "ai.onnx.Add", mul: "ai.onnx.Mul",
  tanh: "ai.onnx.Tanh", silu: "ai.onnx.Swish", siluMul: "com.xenova.SiLUMul", rms: "co.huggingface.RMSNorm",
  rope: "co.huggingface.RopeApply", attention: "com.xenova.Attention", layerNorm: "ai.onnx.LayerNormalization",
  concat: "ai.onnx.Concat", transpose: "ai.onnx.Transpose", gemm: "ai.onnx.Gemm",
} satisfies KernelGroup;
type Ops = LoadedKernels<typeof ideogram46Ops>;
type Tensor = KernelGpuTensor | KernelSymbolicTensor | { data: Float32Array; shape: readonly number[] };

/** Upload the denoiser: NF4 projections as stored, norms and biases in float32. */
export async function loadIdeogram46Transformer(context: KernelContext, files: ComponentWeightFiles, c: Ideogram46TransformerConfig): Promise<Nf4Weights> {
  const { bnb4 } = await loadKernels(ideogram46Ops);
  return readComponentWeights(files, "transformer", (source) => loadNf4Weights(context, source, transformerPlan(c), bnb4));
}

/** Bind the checkpoint once per graph. NF4 projections take their dimensions from the load plan. */
function layers(g: KernelGraphBuilder, ops: Ops, weights: Nf4Weights, lora: LoraGpuLayers) {
  const dense = requireWeight(weights.dense, "Ideogram 4.6");
  const quant = requireWeight(weights.quant, "Ideogram 4.6");
  const add = (a: Tensor, b: Tensor) => g.op(ops.add, { a, b }).c;
  const mul = (a: Tensor, b: Tensor) => g.op(ops.mul, { a, b }).c;
  const silu = (x: Tensor) => g.op(ops.silu, { x }, { attrs: { alpha: 1 } }).y;
  // As PEFT does, each active LoRA layer adds `scale * up(down(x))` to the output of the layer it adapts.
  const adapt = (x: Tensor, module: string, y: KernelSymbolicTensor) => (lora[module] ?? []).reduce((sum, { down, up, scale }) =>
    g.op(ops.gemm, { a: g.op(ops.gemm, { a: x, b: down }, { attrs: { transB: 1 } }).y, b: up, c: sum },
      { attrs: { transB: 1, alpha: scale, beta: 1 } }).y, y);
  const nf4 = (x: Tensor, name: string, part?: 0 | 1 | 2) => nf4Projection(g, ops.bnb4, x, quant(`${name}.weight`), part);
  const project = (x: Tensor, name: string, part?: 0 | 1 | 2) => adapt(x, diffusersModule(name, part), nf4(x, name, part));
  const linear = (x: Tensor, name: string) => adapt(x, name, add(nf4(x, name), dense(`${name}.bias`)));
  const rms = (x: Tensor, w: Tensor, eps: number) => g.op(ops.rms, { xT: x, wT: w }, {
    args: { rows: x.shape[0]!, dim: x.shape[1]!, eps }, outputs: { yT: { dtype: "float32" } },
  }).yT;
  function indicator(name: string, index: number) {
    const table = dense(`${name}.weight`), width = table.shape[1]!;
    return table.view({ elementOffset: index * width, shape: [width] });
  }
  return { dense, add, mul, silu, adapt, project, linear, rms, indicator };
}

/** Compile one step over [conditioning; image], the conditioning being the text's rows and then the references', constant across timesteps. */
function compileDenoiser(context: KernelContext, ops: Ops, c: Ideogram46TransformerConfig, weights: Nf4Weights,
  conditioning: KernelGpuTensor, textTokens: number, grids: Ideogram46References["grids"] | undefined,
  sample: KernelGpuTensor, gridH: number, gridW: number, lora: LoraGpuLayers) {
  const { num_attention_heads: heads, attention_head_dim: hd, norm_eps: eps } = c;
  const inner = heads * hd, imageTokens = gridH * gridW, leading = conditioning.shape[0]!, rows = leading + imageTokens;
  const { cos, sin } = ideogram46RopeTables(c, textTokens, gridH, gridW, grids);
  const shape = [rows, hd / 2];
  const cosT = { data: cos, shape }, sinT = { data: sin, shape };
  return compileGraph({ context, inputs: {
    sigmas: { dtype: "float32", shape: [2] }, time: { dtype: "float32", shape: [1, inner] },
  } }, (g, inputs) => {
    const { add, mul, adapt, project, linear, rms, silu, indicator, dense } = layers(g, ops, weights, lora);
    const one = { data: Float32Array.of(1), shape: [1] };

    function attention(x: KernelSymbolicTensor, prefix: string) {
      const qkv = `${prefix}.qkv`;
      const rotate = (part: 0 | 1, norm: string) => {
        const projected = project(x, qkv, part).view({ shape: [rows * heads, hd] });
        const xT = rms(projected, dense(`${prefix}.${norm}.weight`), eps);
        return g.op(ops.rope, { xT, cosT, sinT }, {
          args: { seq: rows, heads, headDim: hd, layout: "half" },
        }).xT.view({ shape: [rows, inner] });
      };
      const qT = rotate(0, "norm_q"), kT = rotate(1, "norm_k"), vT = project(x, qkv, 2);
      const attended = g.op(ops.attention, { qT, kT, vT }, {
        args: { seq: rows, qHeads: heads, kvHeads: heads, headDim: hd, scale: 1 / Math.sqrt(hd), causal: false },
        outputs: { outT: { dtype: "float32", shape: [rows, inner] } },
      }).outT;
      return project(attended, `${prefix}.o`);
    }

    function feedForward(x: KernelSymbolicTensor, prefix: string) {
      const gateT = project(x, `${prefix}.w1`), upT = project(x, `${prefix}.w3`);
      return project(g.op(ops.siluMul, { gateT, upT }).gateT, `${prefix}.w2`);
    }

    function transformerBlock(h: KernelSymbolicTensor, adaln: KernelSymbolicTensor, prefix: string) {
      const projected = add(g.op(ops.matmul, { aT: adaln, bitsT: dense(`${prefix}.adaln_modulation.weight`) }, {
        args: { M: 1, inFeatures: c.adaln_dim, outFeatures: 4 * inner, format: "bf16" },
        outputs: { yT: { dtype: "float32", shape: [1, 4 * inner] } },
      }).yT, dense(`${prefix}.adaln_modulation.bias`));
      const modulation = adapt(adaln, `${prefix}.adaln_modulation`, projected);
      // Fold scale and gate into each RMSNorm's weights, preserving the float32 operation order.
      const chunk = (k: number) => modulation.view({ elementOffset: k * inner, shape: [inner] });
      const scaled = (norm: string, k: number) => mul(dense(`${prefix}.${norm}.weight`), add(chunk(k), one));
      const gated = (norm: string, k: number) => mul(dense(`${prefix}.${norm}.weight`), g.op(ops.tanh, { input: chunk(k) }).output);
      const attn = attention(rms(h, scaled("attention_norm1", 0), eps), `${prefix}.attention`);
      h = add(h, rms(attn, gated("attention_norm2", 1), eps));
      const ff = feedForward(rms(h, scaled("ffn_norm1", 2), eps), `${prefix}.feed_forward`);
      return add(h, rms(ff, gated("ffn_norm2", 3), eps));
    }

    const timestep = linear(silu(linear(inputs.time, "t_embedding.mlp_in")), "t_embedding.mlp_out");
    const adaln = silu(linear(timestep, "adaln_proj"));
    const image = add(add(linear(sample, "input_proj"), indicator("embed_image_indicator", 1)),
      indicator("reference_latent_indicator", 0));
    let h = g.op(ops.concat, { inputs: [conditioning, image] }, { attrs: { axis: 0 } }).concat_result;
    for (let i = 0; i < c.num_layers; ++i) h = transformerBlock(h, adaln, `layers.${i}`);

    const scale = add(linear(silu(adaln), "final_layer.adaln_modulation"), one).view({ shape: [inner] });
    const x = h.view({ elementOffset: leading * inner, shape: [imageTokens, inner] });
    const normed = g.op(ops.layerNorm, { x, scale }, { attrs: { axis: -1, epsilon: 1e-6 } }).y;
    const velocity = linear(normed, "final_layer.linear");
    return g.op(ops.euler, { sampleT: sample, velocityT: velocity, sigmasT: inputs.sigmas });
  });
}

/** Project the prompt and reference images once, then reuse one compiled graph for all denoising steps. `lora` holds
 *  the active adapters' layers by Diffusers module name (see `ideogram46LoraShapes`). */
export async function createIdeogram46Transformer(context: KernelContext, c: Ideogram46TransformerConfig, weights: Nf4Weights,
  textStates: KernelGpuTensor, tapped: number, sample: KernelGpuTensor, gridH: number, gridW: number, lora: LoraGpuLayers = {},
  references?: Ideogram46References) {
  const ops = await loadKernels(ideogram46Ops);
  const inner = c.num_attention_heads * c.attention_head_dim, llm = c.llm_features_dim, tokens = textStates.shape[0]!;
  if (textStates.dtype !== "float32" || textStates.shape.length !== 2 || textStates.shape[1] !== llm || llm % tapped !== 0) {
    throw new Error(`Ideogram 4.6 text states must be float32 [tokens, ${llm}], a whole number of hidden states per token`);
  }
  const conditioning = context.zeros({ dtype: "float32", shape: [tokens + (references?.latents.shape[0] ?? 0), inner] });
  try {
    const condition = await compileGraph({ context }, (g) => {
      const { add, linear, rms, indicator, dense } = layers(g, ops, weights, lora);
      // Interleave the tapped layers so feature d of layer i is at d * tapped + i.
      const features = g.op(ops.transpose, { data: textStates.view({ shape: [tokens, tapped, llm / tapped] }) },
        { attrs: { perm: [0, 2, 1] } }).transposed.view({ shape: [tokens, llm] });
      const embedded = linear(rms(features, dense("llm_cond_norm.weight"), 1e-6), "llm_cond_proj");
      /** Diffusers' two indicator embeddings, written as rows of the conditioning from `first`. */
      const rows = (x: Tensor, reference: 0 | 1, first: number) => g.op(ops.add, {
        a: add(x, indicator("embed_image_indicator", 0)), b: indicator("reference_latent_indicator", reference),
      }, { outputs: { c: conditioning.view({ elementOffset: first * inner, shape: x.shape }) } }).c;
      return { text: rows(embedded, 0, 0), ...(references && { references: rows(linear(references.latents, "ref_latent_proj"), 1, tokens) }) };
    });
    try {
      await condition.run();
    } finally {
      condition.destroy();
    }
    const graph = await compileDenoiser(context, ops, c, weights, conditioning, tokens, references?.grids, sample, gridH, gridW, lora);
    return {
      step(t: number, sigmas: Float32Array): Promise<void> {
        return graph.run({ sigmas, time: ideogram46TimestepEmbedding(t, inner) });
      },
      dispose(): void {
        graph.destroy();
        conditioning.destroy();
      },
    };
  } catch (error) {
    conditioning.destroy();
    throw error;
  }
}
