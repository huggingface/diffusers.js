// FLiTo's generator: a joint transformer over latent, image and time tokens that predicts the mean
// velocity between two times on the way from noise to a latent, without guidance. One evaluation can go all the way.
import { compileGraph, type KernelContext, type KernelGpuTensor } from "@huggingface/kernels";
import { loadKernels, type KernelGroup } from "../../kernels/pinned-kernel.ts";
import type { LazySafeTensors } from "../../utils/safetensors/lazy-reader.ts";
import { ComponentBase } from "../../loaders/hub.ts";
import { denseLayers, denseOps, weightShapes, type DenseWeights, type WeightFile, type WeightShapes } from "../dense-layers.ts";

/** The checkpoint's `hyper_parameters` that describe the generator. */
export interface FLiToTransformerConfig {
  /** Latent tokens per object, and the width of each. */
  readonly num_latent: number;
  readonly dim_latent: number;
  /** Width of an image conditioning token. */
  readonly dim_cond_token: number;
  readonly dim_hidden: number;
  readonly num_self_heads: number;
  readonly num_shared_blocks: number;
  readonly mlp_ratio: number;
  /** Tokens that repeat the embedding of the step's start time, end time and their difference. */
  readonly num_time_start_tokens: number;
  readonly num_time_end_tokens: number;
  readonly num_time_delta_tokens: number;
  /** Width of a time's sinusoidal features: a cosine and a sine for each stored frequency. */
  readonly frequency_embedding_size: number;
  /** The latent distribution's statistics, which the generator's output is scaled back to. */
  readonly latent_mean: number;
  readonly latent_std: number;
}

const TIMES = ["time_start", "time_end", "time_delta"] as const;
const RMS_EPS = 1e-6, QUERY_KEY_RMS_EPS = 1e-8;

/** `FLiToTransformerModel`: the generator, from the exponential moving average of its weights. */
export class FLiToTransformerModel extends ComponentBase<FLiToTransformerConfig, WeightFile> {
  /** The component a weight file stores, with the configuration of its layout. */
  static from_checkpoint(config: FLiToTransformerConfig, source: WeightFile): FLiToTransformerModel { return new FLiToTransformerModel(config, source); }
}

/**
 * The configuration a Lightning checkpoint carries for the generator stored under `prefix`: its
 * `hyper_parameters`, and widths the index of an open `checkpoint` gives without reading weights.
 */
export function flitoTransformerConfig(hyper: Record<string, unknown>, checkpoint: Pick<LazySafeTensors, "has" | "info">, prefix: string): FLiToTransformerConfig {
  const params = (hyper.velocity_estimator_config as { params?: Record<string, unknown> } | undefined)?.params;
  if (!params) throw new Error("The checkpoint's hyper_parameters hold no generator configuration");
  const shape = (name: string) => {
    if (!checkpoint.has(prefix + name)) throw new Error(`The checkpoint holds no ${prefix}${name}`);
    return checkpoint.info(prefix + name).shape;
  };
  const config = {
    num_latent: hyper.num_latent, dim_latent: shape("z_proj.weight")[1], latent_mean: hyper.latent_mean, latent_std: hyper.latent_std,
    frequency_embedding_size: shape(`time_embedder_dict.${TIMES[0]}.mlp.0.weight`)[1],
    ...Object.fromEntries(["dim_cond_token", "dim_hidden", "num_self_heads", "num_shared_blocks", "mlp_ratio",
      "num_time_start_tokens", "num_time_end_tokens", "num_time_delta_tokens"].map(key => [key, params[key]])),
  } as unknown as FLiToTransformerConfig;
  for (const [key, value] of Object.entries(config)) {
    if (typeof value !== "number" || !Number.isFinite(value)) throw new Error(`The generator's ${key} is not a number`);
  }
  // This port runs the released layout: RMSNorm, SwiGLU, no adaptive norms, guidance tokens or per-modality blocks.
  const fixed = { use_rmsnorm: true, use_swiglu: true, num_modalities: 1, num_modality_blocks: 0, num_cfg_scale_tokens: 0,
    num_cfg_start_time_tokens: 0, num_cfg_end_time_tokens: 0, use_adaln_time_start: false, use_adaln_time_end: false, use_adaln_time_delta: false };
  for (const [key, value] of Object.entries(fixed)) {
    if (params[key] !== value) throw new Error(`The generator's ${key}=${String(params[key])} is not supported`);
  }
  return config;
}

const timeTokens = (c: FLiToTransformerConfig) => [c.num_time_start_tokens, c.num_time_end_tokens, c.num_time_delta_tokens];

/** The generator's weights by checkpoint name: `upload` on the device, `host` the time frequencies. `float32`
 *  names the linear layers that never run in float16: the embedders and the layer that writes the velocity. */
export function flitoTransformerShapes(c: FLiToTransformerConfig): { upload: WeightShapes; host: WeightShapes; float32: (name: string) => boolean } {
  const D = c.dim_hidden, inner = c.mlp_ratio * D * 2 / 3, { shapes: upload, linear } = weightShapes();
  const host: Record<string, readonly number[]> = {};
  upload.cond_pos_mtx = [timeTokens(c).reduce((a, b) => a + b), D];
  linear("z_proj", D, c.dim_latent);
  linear("cond_embedder.y_proj.fc1", D, c.dim_cond_token);
  linear("cond_embedder.y_proj.fc2", D, D);
  for (const time of TIMES) {
    host[`time_embedder_dict.${time}.freqs`] = [c.frequency_embedding_size / 2];
    linear(`time_embedder_dict.${time}.mlp.0`, D, c.frequency_embedding_size);
    linear(`time_embedder_dict.${time}.mlp.2`, D, D);
  }
  for (let i = 0; i < c.num_shared_blocks; ++i) {
    const p = `shared_blocks.${i}`;
    for (const scale of ["attn_scale", "mlp_scale", "norm1.scale", "norm2.scale", "attn.rmsnorm_q.scale", "attn.rmsnorm_k.scale"]) upload[`${p}.${scale}`] = [D];
    linear(`${p}.attn.linear_qkv`, 3 * D, D);
    linear(`${p}.attn.linear_out`, D, D);
    linear(`${p}.mlp.w1`, inner, D, false);
    linear(`${p}.mlp.w3`, inner, D, false);
    linear(`${p}.mlp.w2`, D, inner);
  }
  upload["modality_final_layers.0.norm.scale"] = [D];
  linear("modality_final_layers.0.linear", c.dim_latent, D);
  return { upload, host, float32: name => !name.startsWith("shared_blocks.") };
}

/** A time embedder's input for `value` in [0, 1]: cosines then sines of `freqs * value`, in float32. */
export function flitoTimeFeatures(freqs: Float32Array, value: number): Float32Array {
  const out = new Float32Array(2 * freqs.length);
  freqs.forEach((freq, i) => {
    const angle = Math.fround(freq * Math.fround(value));
    out[i] = Math.cos(angle);
    out[freqs.length + i] = Math.sin(angle);
  });
  return out;
}

const flitoOps = { dense: denseOps, silu: "ai.onnx.Swish" } satisfies KernelGroup;

/**
 * Compile a step from noise at time 0 towards a latent at time 1: `sample + (end - start) * velocity`, the mean
 * velocity over [start, end] predicted from `[sample; image; time]` tokens. `sample` holds the noise before the
 * first step. The step that ends at 1 also scales it to the latent: `sample * latent_std + latent_mean`.
 * `conditioning` is `[tokens, dim_cond_token]`.
 *
 * Linear layers loaded as float16 run on half tensors, as does the attention between them. The norms
 * read the float32 token stream and write the precision of the layer they feed, and each update is
 * added back to the stream in float32.
 */
export async function createFLiToTransformer(context: KernelContext, c: FLiToTransformerConfig, { weights, host }: DenseWeights,
  conditioning: KernelGpuTensor, sample: KernelGpuTensor) {
  const { dense: ops, silu } = await loadKernels(flitoOps);
  const D = c.dim_hidden, heads = c.num_self_heads, latents = c.num_latent, F = c.frequency_embedding_size;
  const freqs = TIMES.map(time => host[`time_embedder_dict.${time}.freqs`]!);
  const scalar = { dtype: "float32", shape: [1] } as const;
  const graph = await compileGraph({ context, inputs: {
    features: { dtype: "float32", shape: [TIMES.length, F] }, delta: scalar, scale: scalar, shift: scalar,
  } }, (g, inputs) => {
    const { weight, precision, add, mul, concat, linear, rms, gelu, siluMul, attention } = denseLayers(g, ops, weights, "FLiTo transformer");

    // Each time embedding repeats over its tokens, which a learned table tells apart.
    const positions = weight("cond_pos_mtx");
    let row = 0;
    const timeRows = TIMES.map((time, index) => {
      const name = `time_embedder_dict.${time}.mlp`, features = inputs.features.view({ elementOffset: index * F, shape: [1, F] });
      const hidden = g.op(silu, { x: linear(features, `${name}.0`) }, { attrs: { alpha: 1 } }).y;
      const count = timeTokens(c)[index]!, table = positions.view({ elementOffset: row * D, shape: [count, D] });
      row += count;
      return add(table, linear(hidden, `${name}.2`));
    });

    const z = linear(sample, "z_proj");
    const image = linear(gelu(linear(conditioning, "cond_embedder.y_proj.fc1"), "tanh"), "cond_embedder.y_proj.fc2");
    let x = concat([z, image, ...timeRows], 0);
    for (let i = 0; i < c.num_shared_blocks; ++i) {
      const p = `shared_blocks.${i}`, qkv = `${p}.attn.linear_qkv`;
      const h = rms(x, `${p}.norm1`, RMS_EPS, precision(qkv));
      // The checkpoint normalizes queries and keys over the whole projected width, before the head split.
      const q = rms(linear(h, qkv, { part: 0, parts: 3 }), `${p}.attn.rmsnorm_q`, QUERY_KEY_RMS_EPS);
      const k = rms(linear(h, qkv, { part: 1, parts: 3 }), `${p}.attn.rmsnorm_k`, QUERY_KEY_RMS_EPS);
      const attended = linear(attention(q, k, linear(h, qkv, { part: 2, parts: 3 }), heads), `${p}.attn.linear_out`);
      x = add(x, mul(attended, weight(`${p}.attn_scale`)));
      const u = rms(x, `${p}.norm2`, RMS_EPS, precision(`${p}.mlp.w1`));
      const mlp = linear(siluMul(linear(u, `${p}.mlp.w1`, { bias: false }), linear(u, `${p}.mlp.w3`, { bias: false })), `${p}.mlp.w2`);
      x = add(x, mul(mlp, weight(`${p}.mlp_scale`)));
    }
    const head = "modality_final_layers.0";
    const velocity = linear(rms(x.view({ shape: [latents, D] }), `${head}.norm`, RMS_EPS, precision(`${head}.linear`)), `${head}.linear`);
    const scaled = mul(add(sample, mul(velocity, inputs.delta)), inputs.scale);
    return { sample: g.op(ops.add, { a: scaled, b: inputs.shift }, { outputs: { c: sample } }).c };
  });
  return {
    /** Move `sample` from time `start` to time `end`. */
    step(start: number, end: number): Promise<void> {
      const delta = Math.fround(end) - Math.fround(start), features = new Float32Array(TIMES.length * F);
      [start, end, delta].forEach((time, i) => features.set(flitoTimeFeatures(freqs[i]!, time), i * F));
      const [scale, shift] = end === 1 ? [c.latent_std, c.latent_mean] : [1, 0];
      return graph.run({ features, delta: Float32Array.of(delta), scale: Float32Array.of(scale), shift: Float32Array.of(shift) });
    },
    dispose: (): void => graph.destroy(),
  };
}
