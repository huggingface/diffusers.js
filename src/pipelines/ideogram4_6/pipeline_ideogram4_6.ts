/** Ideogram 4.6 dev text-to-image and editing, with the API of Diffusers' `Ideogram46Pipeline`. */
import type { Tokenizer } from "@huggingface/tokenizers";
import type { KernelGpuTensor } from "@huggingface/kernels";
import { normalQuantile } from "../../utils/math/torch-rng.ts";
import { checkDenoisingOptions, denoiseEuler, type DenoisingOptions } from "../callable.ts";
import { LoraPipeline, loraAdapters } from "../lora-pipeline.ts";
import type { StreamedLoadOptions } from "../streamed-pipeline.ts";
import { resolveGenerator, type Generator } from "../../utils/generator.ts";
import { pilResize } from "../../utils/pil-resize.ts";
import { RawImage, type ImageLike } from "../../utils/raw-image.ts";
import { loadComponents, resolvePipeline, readPipelineSnapshot, resolveLora } from "../../loaders/hub.ts";
import { readLora, uploadLora } from "../../loaders/lora-weights.ts";
import { checkStreamedPipelineAvailability, type PipelineAvailability } from "../availability.ts";
import { FlowMatchEulerDiscreteScheduler } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import { AutoencoderKLFlux2, vaeScaleFactor } from "../../models/autoencoders/autoencoder_kl_flux2.ts";
import { loadBf16Embeddings } from "../../loaders/embedding-table.ts";
import { QWEN3_VL_BASE_EMBEDDING } from "../../models/text_encoders/qwen3.ts";
import { nf4WeightNames } from "../../quantizers/bnb/nf4.ts";
import { loadQwen3VLNf4, qwen3VLNf4Plan, Qwen3VLModel } from "../../models/text_encoders/qwen3_vl.ts";
import {
  createIdeogram46Transformer, IDEOGRAM46_LORA_NAMES, ideogram46LoraShapes, Ideogram46Transformer2DModel, loadIdeogram46Transformer, transformerPlan,
  type Ideogram46References,
} from "../../models/transformers/transformer_ideogram4_6.ts";
import { AutoencoderKLFlux2Gpu } from "../../models/autoencoders/autoencoder_kl_flux2_gpu.ts";
import { diffSnapback } from "./snapback.ts";

/** The pipeline's `register_to_config` values. */
export interface Ideogram46PipelineConfig {
  /** The shortest image side the model supports (default 256). */
  readonly min_image_side: number;
  /** The logit-normal schedule's base mean, std and resolution shift (defaults 1.25, 2.25, 0.25). */
  readonly mu: number;
  readonly std: number;
  readonly alpha: number;
  /** Prompts longer than this many tokens are an error (default 2048). */
  readonly max_sequence_length: number;
}

const DEFAULT_CONFIG: Ideogram46PipelineConfig = { min_image_side: 256, mu: 1.25, std: 2.25, alpha: 0.25, max_sequence_length: 2048 };
const MAX_IMAGE_SIDE = 8192;
const MAX_IMAGE_PIXELS = 4096 * 4096;
const MAX_ASPECT_RATIO = 6;
export const DEFAULT_SIZE = 2048;
export const PATCH_SIZE = 2;
const REFERENCE_PATCH_SIZE = 4;
const MAX_REFERENCE_TOKENS = 20480;
/** The VAE holds both halves: the encoder reads reference images. */
const VAE_LAYOUT = { patchLayout: "channels_last", encoder: true } as const;

interface ImageSize {
  height: number;
  width: number;
}

interface ImageGrid extends ImageSize {
  gridH: number;
  gridW: number;
  /** The size each reference image is encoded at. */
  references: ImageSize[];
}

// QWEN3_VL_ACTIVATION_LAYERS indexes decoder blocks. Hidden state i + 1 is block i's output.
const TEXT_LAYERS = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35].map(i => i + 1);
const TEXT_DEPTH = TEXT_LAYERS.at(-1)!;
const DEFAULT_STEPS = 12;

/** Diffusers' resolution-aware logit-normal schedule. Torch fills linspace from both ends
 *  in float64. Reverse model time, clamp to log-SNR [-15, 18] and return float32 sigmas. */
export function ideogram46Sigmas(steps: number, height: number, width: number, config: Pick<Ideogram46PipelineConfig, "mu" | "std" | "alpha">): Float32Array {
  const mu = config.mu + config.alpha * Math.log((height * width) / (512 * 512));
  const tMin = 1 / (1 + Math.exp(0.5 * 18)), tMax = 1 / (1 + Math.exp(0.5 * -15));
  const step = 1 / steps, halfway = Math.floor((steps + 1) / 2);
  return Float32Array.from({ length: steps }, (_, i) => {
    const s = steps - i < halfway ? (steps - i) * step : 1 - step * i;
    const y = mu + config.std * normalQuantile(s);
    return 1 - Math.min(Math.max(1 - 1 / (1 + Math.exp(-y)), tMin), tMax);
  });
}

/** The keyword arguments of Diffusers' `Ideogram46Pipeline.__call__` that this pipeline takes. */
export interface Ideogram46PipelineCallOptions extends DenoisingOptions<Ideogram46Pipeline> {
  prompt: string;
  /** One list of images per prompt, so `[[image]]` edits an image and `[[image, other]]` adds a second one to
   *  draw on. Each is resized down to multiples of 32, and must then have sides of 256 to 8192 pixels and an
   *  aspect ratio of at most 6:1. Alpha is ignored. */
  reference_images?: readonly (readonly ImageLike[])[];
  /** Default 2048 each, or the size of the first reference image. Pass both or neither: multiples of 16, each
   *  side 256 to 8192, at most 4096x4096 pixels, and an aspect ratio of at most 6:1. */
  height?: number;
  width?: number;
  /** Default 12, the number of steps the model is meant to be sampled in. */
  num_inference_steps?: number;
  num_images_per_prompt?: 1;
  generator?: Generator;
  /** `[height / 16 * width / 16, 128]` noise, overriding the generator's. */
  latents?: Float32Array;
  /** Default 1: one conditional pass per step. Only 1 in this release. */
  guidance_scale?: number;
  /** The guidance's second prompt; unused at `guidance_scale` 1. */
  negative_prompt?: string;
  /** `"pil"` (default) returns images; `"latent"` the final latents. */
  output_type?: "pil" | "latent";
  /** Default true: when the output has the first reference image's size, restore the pixels the edit did not
   *  change from it. */
  snapback?: boolean;
  /** As in Diffusers, `scale` multiplies every active LoRA adapter for this call. */
  attention_kwargs?: { scale?: number };
}

/** Diffusers' `Ideogram46PipelineOutput`. */
export interface Ideogram46PipelineOutput<TImages = RawImage[]> {
  images: TImages;
}

/** How a call's output is typed: latents for `output_type: "latent"`, images otherwise. */
export interface Ideogram46Pipeline {
  (options: Ideogram46PipelineCallOptions & { output_type: "latent" }): Promise<Ideogram46PipelineOutput<Float32Array>>;
  (options: Ideogram46PipelineCallOptions & { output_type?: "pil" }): Promise<Ideogram46PipelineOutput>;
}

/** Reference images continue the user's turn, so only a text-to-image prompt opens the assistant's. */
export function tokenizeIdeogram46Prompt(tokenizer: Tokenizer, prompt: string, maxSequenceLength: number, references = false): Uint32Array {
  const text = `<|im_start|>user\n${prompt}<|im_end|>\n${references ? "" : "<|im_start|>assistant\n"}`;
  const { ids } = tokenizer.encode(text, { add_special_tokens: false });
  if (ids.length > maxSequenceLength) throw new Error(`prompt has ${ids.length} tokens, exceeds max_sequence_length=${maxSequenceLength}`);
  return Uint32Array.from(ids);
}

/** A reference image's size in whole tokens of `unit` pixels a side, scaled down to the most pixels the model supports. */
function referenceSize({ width, height }: ImageSize, unit: number): ImageSize {
  const scale = Math.min(1, Math.sqrt(MAX_IMAGE_PIXELS / (width * height)));
  const snap = (side: number) => Math.max(unit, Math.floor(Math.trunc(side * scale) / unit) * unit);
  return { width: snap(width), height: snap(height) };
}

function checkSize(name: string, { width, height }: ImageSize, minSide: number): void {
  if (Math.min(width, height) < minSide || Math.max(width, height) > MAX_IMAGE_SIDE || width * height > MAX_IMAGE_PIXELS
    || Math.max(width, height) > MAX_ASPECT_RATIO * Math.min(width, height)) {
    throw new Error(`${name} is ${width}x${height} (width x height), outside the sizes the model supports: each side from `
      + `${minSide} to ${MAX_IMAGE_SIDE} pixels, at most ${MAX_IMAGE_PIXELS} pixels in total and an aspect ratio of at most ${MAX_ASPECT_RATIO}:1.`);
  }
}

/** `unit` is an output token's side in pixels. */
export function checkInputs(options: Ideogram46PipelineCallOptions, minSide: number, unit: number, channels: number): ImageGrid {
  const { num_inference_steps = DEFAULT_STEPS, guidance_scale = 1, reference_images = [[]] } = options;
  checkDenoisingOptions(options);
  const [images] = reference_images;
  if (reference_images.length !== 1 || !Array.isArray(images)) throw new Error("reference_images must hold one list of images for the prompt");
  const referenceUnit = unit / PATCH_SIZE * REFERENCE_PATCH_SIZE;
  const references = (images as readonly ImageLike[]).map(image => referenceSize(image, referenceUnit));
  const { height = DEFAULT_SIZE, width = DEFAULT_SIZE } = options.height === undefined && references[0] || options;
  if (guidance_scale !== 1) throw new Error("guidance_scale other than 1 is not supported yet: the released model samples without guidance");
  if (!Number.isInteger(num_inference_steps) || num_inference_steps < 1) throw new Error(`num_inference_steps must be >= 1, got ${num_inference_steps}`);
  if ((options.height === undefined) !== (options.width === undefined)) throw new Error("Pass both height and width, or neither.");
  if (!Number.isInteger(height) || !Number.isInteger(width) || height % unit !== 0 || width % unit !== 0) {
    throw new Error(`height (${height}) and width (${width}) must both be divisible by ${unit} (vae_scale_factor * patch_size).`);
  }
  checkSize("The output image", { width, height }, minSide);
  references.forEach((size, i) => checkSize(`Reference image ${i}, resized,`, size, minSide));
  const referenceTokens = references.reduce((sum, size) => sum + size.height * size.width / referenceUnit ** 2, 0);
  if (referenceTokens > MAX_REFERENCE_TOKENS) {
    throw new Error(`The reference images need ${referenceTokens} tokens of ${referenceUnit}x${referenceUnit} pixels, more than ${MAX_REFERENCE_TOKENS}`);
  }
  const gridH = height / unit, gridW = width / unit, tokens = gridH * gridW;
  if (options.latents && options.latents.length !== tokens * channels) {
    throw new Error(`latents must hold ${tokens} x ${channels} values`);
  }
  return { height, width, gridH, gridW, references };
}

function rgbBytes(image: ImageLike): Uint8Array {
  const raw = RawImage.from(image);
  if (raw.channels === 3) return new Uint8Array(raw.data.buffer, raw.data.byteOffset, raw.data.length);
  const { data } = raw.rgba(), out = new Uint8Array(data.length / 4 * 3);
  for (let i = 0, j = 0; i < data.length; i += 4) {
    out[j++] = data[i]!;
    out[j++] = data[i + 1]!;
    out[j++] = data[i + 2]!;
  }
  return out;
}

/** Interleaved RGB bytes as Diffusers' planar [-1, 1] pixels. */
function planarPixels(rgb: Uint8Array): Float32Array {
  const plane = rgb.length / 3, out = new Float32Array(rgb.length);
  for (let i = 0; i < plane; ++i) for (let c = 0; c < 3; ++c) out[c * plane + i] = 2 * Math.fround(rgb[3 * i + c]! / 255) - 1;
  return out;
}

export type Ideogram46Components = Pick<Ideogram46Pipeline, "transformer" | "text_encoder" | "vae" | "scheduler">;

/**
 * Diffusers' `Ideogram46Pipeline`:
 *
 *   const pipe = await Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev-nf4");
 *   const { images } = await pipe({ prompt, height: 1024, width: 1024, generator: new Generator().manual_seed(0) });
 *   await images[0].save("image.png");
 *   const edit = await pipe({ prompt: "Make it snow", reference_images: [images] });
 *
 * Weights load in `from_pretrained` and stay resident;
 * see `enable_model_cpu_offload`.
 */
export class Ideogram46Pipeline extends LoraPipeline<[Ideogram46PipelineCallOptions], Promise<Ideogram46PipelineOutput<RawImage[] | Float32Array>>, "text_encoder" | "transformer" | "vae"> {
  readonly transformer: Ideogram46Transformer2DModel;
  readonly text_encoder: Qwen3VLModel;
  readonly vae: AutoencoderKLFlux2;
  readonly tokenizer: Tokenizer;
  readonly config: Ideogram46PipelineConfig;
  scheduler: FlowMatchEulerDiscreteScheduler;

  readonly #text = this.textEncoder(
    reads => {
      const { source, config: { text_config } } = this.text_encoder;
      const select = (names: readonly string[]) => [
        QWEN3_VL_BASE_EMBEDDING, ...nf4WeightNames(qwen3VLNf4Plan(text_config, TEXT_DEPTH), names),
      ];
      return loadBf16Embeddings({ ...source, reads, select }, QWEN3_VL_BASE_EMBEDDING, text_config);
    },
    (context, reads) => loadQwen3VLNf4(context, { ...this.text_encoder.source, reads }, this.text_encoder.config.text_config, TEXT_DEPTH));
  readonly #transformer = this.component("transformer", (context, reads) =>
    loadIdeogram46Transformer(context, { ...this.transformer.source, reads }, this.transformer.config));
  readonly #vae = this.component("vae", (context, reads) =>
    AutoencoderKLFlux2Gpu.load(context, this.vae, reads, VAE_LAYOUT), autoencoder => autoencoder.destroy());

  private constructor(components: Ideogram46Components & { tokenizer: Tokenizer },
    config: Ideogram46PipelineConfig, load: StreamedLoadOptions) {
    super(load);
    const t = components.transformer.config, text = components.text_encoder.config.text_config, vae = components.vae.config;
    if (!Number.isInteger(text.num_hidden_layers) || text.num_hidden_layers < TEXT_DEPTH
      || t.llm_features_dim !== TEXT_LAYERS.length * text.hidden_size || t.in_channels !== vae.latent_channels * PATCH_SIZE ** 2
      || t.ref_in_channels !== vae.latent_channels * REFERENCE_PATCH_SIZE ** 2
      || vae.block_out_channels.length !== 4) {
      throw new Error("Ideogram 4.6 component configurations do not match");
    }
    this.transformer = components.transformer;
    this.text_encoder = components.text_encoder;
    this.vae = components.vae;
    this.tokenizer = components.tokenizer;
    this.scheduler = components.scheduler;
    this.config = config;
  }

  /** Check checkpoint support and WebGPU availability without fetching weights. */
  static checkAvailability(pretrained_model_name_or_path: string, options: { revision?: string } = {}): Promise<PipelineAvailability> {
    return checkStreamedPipelineAvailability(resolvePipeline(pretrained_model_name_or_path, "Ideogram46Pipeline", options));
  }

  /**
   * Load a supported Hub repository or snapshot URL. Supplied components replace
   * their counterparts in the snapshot. Weights load in `from_pretrained`, when
   * `progress_callback` reports loading progress and `signal` can cancel reads. The repo is
   * gated: as in Diffusers, `token` is an access token that can read it, sent to the Hub only.
   */
  static async from_pretrained(pretrained_model_name_or_path: string,
    options: StreamedLoadOptions & { token?: string } & Partial<Ideogram46Components> & Partial<Ideogram46PipelineConfig> = {}): Promise<Ideogram46Pipeline> {
    const { root, componentOptions, index, readTokenizer, readSchedulerConfig } = await readPipelineSnapshot(
      resolvePipeline(pretrained_model_name_or_path, "Ideogram46Pipeline", options));
    const config = { ...DEFAULT_CONFIG };
    for (const key of Object.keys(config) as (keyof Ideogram46PipelineConfig)[]) {
      const value = options[key] ?? index[key] ?? config[key];
      if (typeof value !== "number" || !Number.isFinite(value)) throw new Error(`Ideogram46Pipeline ${key} must be a finite number`);
      config[key] = value;
    }
    if (config.std <= 0) throw new Error("Ideogram46Pipeline std must be positive");
    const components = await loadComponents({
      transformer: options.transformer ?? Ideogram46Transformer2DModel.from_pretrained(root, componentOptions),
      text_encoder: options.text_encoder ?? Qwen3VLModel.from_pretrained(root, componentOptions),
      vae: options.vae ?? AutoencoderKLFlux2.from_pretrained(root, componentOptions),
      tokenizer: readTokenizer(),
      scheduler: options.scheduler ?? readSchedulerConfig().then(FlowMatchEulerDiscreteScheduler.from_config),
    }, options.signal);
    const pipe = new Ideogram46Pipeline(components, config, options);
    return pipe.attach(async () => {
      await pipe.#text.preload();
      await pipe.#transformer.preload({
        ...pipe.transformer.source, select: names => nf4WeightNames(transformerPlan(pipe.transformer.config), names),
      });
      await pipe.#vae.preload(reads => AutoencoderKLFlux2Gpu.prepare(pipe.device, pipe.vae, reads, VAE_LAYOUT));
    });
  }

  get vae_scale_factor(): number { return vaeScaleFactor(this.vae.config); }

  /**
   * Diffusers' `load_lora_weights`: `path` is a `.safetensors` file, or a directory or snapshot URL
   * holding `weight_name`, by default `pytorch_lora_weights.safetensors`. The adapter is named
   * `adapter_name`, by default `default_<n>`, and becomes the only active adapter, at weight 1.
   * Adapters stay unfused: the denoiser adds each adapted projection's low-rank update in f32.
   */
  async load_lora_weights(path: string, options: { weight_name?: string; adapter_name?: string; revision?: string } = {}): Promise<void> {
    await this[loraAdapters].load(options.adapter_name, async () => {
      const location = await resolveLora(path, "Ideogram46Pipeline", options);
      return this.stream("lora", (reads) => readLora(location, ideogram46LoraShapes(this.transformer.config), IDEOGRAM46_LORA_NAMES, reads));
    });
  }

  /** The reference images' latent tokens, which the caller destroys. */
  async #encodeReferences(options: Ideogram46PipelineCallOptions, sizes: readonly ImageSize[]): Promise<Ideogram46References | undefined> {
    if (!sizes.length) return;
    this.stage(options, "vae_encoder");
    const unit = this.vae_scale_factor * REFERENCE_PATCH_SIZE, channels = this.transformer.config.ref_in_channels;
    const grids = sizes.map(({ height, width }) => [height / unit, width / unit] as const);
    const latents = this.context.zeros({ dtype: "float32", shape: [grids.reduce((sum, [h, w]) => sum + h * w, 0), channels] });
    try {
      await this.#vae.run(async (autoencoder, context) => {
        let first = 0;
        for (const [i, { width, height }] of sizes.entries()) {
          const image = options.reference_images![0]![i]!, [gridH, gridW] = grids[i]!;
          const rgb = pilResize(rgbBytes(image), image.width, image.height, width, height, "bicubic");
          const pixels = context.zeros({ dtype: "float32", shape: [3, height, width] });
          try {
            pixels.write(planarPixels(rgb));
            await autoencoder.encodeReference(pixels, latents.view({ elementOffset: first * channels, shape: [gridH * gridW, channels] }));
          } finally {
            pixels.destroy();
          }
          first += gridH * gridW;
        }
      });
      return { latents, grids };
    } catch (error) {
      latents.destroy();
      throw error;
    }
  }

  async #encodePrompt(options: Ideogram46PipelineCallOptions, references: boolean): Promise<KernelGpuTensor> {
    this.stage(options, "text_encoder");
    const inputIds = tokenizeIdeogram46Prompt(this.tokenizer, options.prompt, this.config.max_sequence_length, references);
    const [embeddings] = await this.embeddings!([inputIds], this.loadSignal);

    // The pipeline owns these states so they survive text encoder offload.
    const states = this.context.zeros({ dtype: "float32", shape: [inputIds.length, this.transformer.config.llm_features_dim] });
    try {
      await this.#text.run((encoder, context) => {
        const output = context.fromGpuBuffer(states.buffer, states);
        return encoder.encodeResident([{ inputIds, dropIndex: 0, embeddings: embeddings! }], TEXT_DEPTH, { layers: TEXT_LAYERS, outputs: [output] });
      });
      return states;
    } catch (error) {
      states.destroy();
      throw error;
    }
  }

  async #denoise(options: Ideogram46PipelineCallOptions, grid: ImageGrid, latents: KernelGpuTensor): Promise<void> {
    const references = await this.#encodeReferences(options, grid.references);
    let states: KernelGpuTensor | undefined;
    const release = () => {
      states?.destroy();
      references?.latents.destroy();
    };
    try {
      const prompt = states = await this.#encodePrompt(options, !!references);
      const schedule = this.scheduler, steps = options.num_inference_steps ?? DEFAULT_STEPS;
      schedule.setTimesteps({ sigmas: ideogram46Sigmas(steps, grid.height, grid.width, this.config) });
      this.stage(options, "transformer");
      latents.write(options.latents ?? resolveGenerator(options.generator).randn(latents.size));
      await this.#transformer.run(async (weights, context) => {
        const text = context.fromGpuBuffer(prompt.buffer, prompt);
        const sample = context.fromGpuBuffer(latents.buffer, latents);
        const adapters = uploadLora(context, this[loraAdapters].active, options.attention_kwargs?.scale ?? 1);
        try {
          const model = await createIdeogram46Transformer(context, this.transformer.config, weights, text,
            TEXT_LAYERS.length, sample, grid.gridH, grid.gridW, adapters.lora,
            references && { ...references, latents: context.fromGpuBuffer(references.latents.buffer, references.latents) });
          // The compiled graph retains only the projected conditioning.
          release();
          try {
            const train = schedule.config.num_train_timesteps;
            await denoiseEuler(this, options, schedule, sample, (timestep, sigmas) => {
              // Ideogram predicts -v in scheduler time. Reverse the delta without modifying the schedule.
              const t = Math.fround(1 - Math.fround(timestep / train));
              return model.step(t, Float32Array.of(sigmas[1]!, sigmas[0]!));
            });
          } finally {
            model.dispose();
          }
        } finally {
          for (const tensor of adapters.tensors) tensor.destroy();
        }
      });
    } finally {
      release();
    }
  }

  async _call(options: Ideogram46PipelineCallOptions): Promise<Ideogram46PipelineOutput<RawImage[] | Float32Array>> {
    const channels = this.transformer.config.in_channels;
    const grid = checkInputs(options, this.config.min_image_side, this.vae_scale_factor * PATCH_SIZE, channels);
    const latents = this.context.zeros({ dtype: "float32", shape: [grid.gridH * grid.gridW, channels] });
    try {
      await this.#denoise(options, grid, latents);
      if (options.output_type === "latent") return { images: await latents.read() as Float32Array };

      this.stage(options, "vae");
      const image = await this.#vae.run(decoder =>
        decoder.decodeRgb(latents, grid.gridH * PATCH_SIZE, grid.gridW * PATCH_SIZE));
      // An edit takes its first reference image's size, from the nearest size the model generates.
      const reference = options.reference_images?.[0]?.[0];
      const { width, height } = options.height === undefined && reference || image;
      let rgb = pilResize(image.rgb, image.width, image.height, width, height, "bicubic");
      if (reference && options.snapback !== false && reference.width === width && reference.height === height) {
        rgb = diffSnapback(rgb, rgbBytes(reference), width, height);
      }
      return { images: [new RawImage(rgb, width, height, 3)] };
    } finally {
      latents.destroy();
    }
  }
}
