// Kandinsky ImageSR 2.0: one-step super-resolution (x2, x4) and same-size enhancement (x1), with the
// API of Diffusers' modular pipeline (there is no standard pipeline):
//
//   const pipe = await ModularPipeline.from_pretrained("kandinskylab/Kandinsky-ImageSR-2.0-Diffusers", { dtype: "bfloat16" });
//   const [image] = await pipe({ image: input, upscale_factor: 4, creativity: 4, output: "images" });
//
// or with the GGUF denoiser:
//
//   const model = "kandinskylab/Kandinsky-ImageSR-2.0-Diffusers";
//   const transformer = await KandinskyImageSRTransformer3DModel.from_single_file(
//     "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/blob/main/Kandinsky-ImageSR-2.0-x1-Q8_0.gguf",
//     { config: model, subfolder: "transformer",
//       quantization_config: new GGUFQuantizationConfig({ compute_dtype: "bfloat16" }), dtype: "bfloat16" });
//   const pipe = await ModularPipeline.from_pretrained(model, { transformer, dtype: "bfloat16" });
//
// KandinskyImageSRBlocks' three steps run in order over every image: `vae_encoder` cuts each image
// into overlapping tiles of `tile_size / upscale_factor` pixels, resizes each to `tile_size` and
// encodes its latent mean; `denoise` corrects every tile in one flow step at the timestep
// `creativity` (or `one_step_t`) selects; `decode` decodes the tiles and blends them under Hann
// windows. The tiles stay on the GPU across stages. With CPU offload the VAE can be released
// between encoding and decoding, leaving room for the denoiser.
import { vaeScaleFactor } from "../../models/autoencoders/autoencoder_kl_flux2.ts";
import { AutoencoderKLFlux2Gpu } from "../../models/autoencoders/autoencoder_kl_flux2_gpu.ts";
import { FlowMatchEulerDiscreteScheduler, type FlowMatchEulerConfig } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import { StreamedPipeline, type StreamedLoadOptions } from "../../pipelines/streamed-pipeline.ts";
import { assertCanUpdate, checkModularOutput } from "../standard-modular-pipeline.ts";
import { RawImage, type ImageLike } from "../../utils/raw-image.ts";
import { GGUFQuantizationConfig, type ComputeDtype } from "../../quantizers/quantization.ts";
import { readJson, loadComponents, resolvePipeline, readModularPipelineSnapshot, snapshotOptions } from "../../loaders/hub.ts";
import { checkStreamedPipelineAvailability, type PipelineAvailability } from "../../pipelines/availability.ts";
import type { PipelineProgressCallback } from "../../pipelines/progress.ts";
import {
  createKandinskyImageSRTransformer,
  kandinskyImageSRTimestepRow,
  loadKandinskyImageSRTransformer,
  prepareKandinskyImageSRTransformer,
} from "../../models/kandinsky_imagesr/kandinsky-image-sr-transformer.ts";
import { ImageTiles } from "../../models/kandinsky_imagesr/kandinsky-image-sr-tiles.ts";
import { KandinskyImageSRTransformer3DModel, AutoencoderKL } from "../../models/kandinsky_imagesr/kandinsky-image-sr-components.ts";

/** The flow timestep of each creativity level, 0 to 8, by upscale factor; level 4 is the default. */
const CREATIVITY_TIMESTEPS: Readonly<Record<number, readonly number[]>> = {
  1: [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118],
  2: [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.3],
  4: [0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38],
};
const COMPONENTS = ["transformer", "vae", "scheduler"] as const;
type Component = (typeof COMPONENTS)[number];

/** The inputs of KandinskyImageSRBlocks. */
export interface KandinskyImageSRCallOptions {
  /** The image or images to enhance, taken as sRGB. */
  image: ImageLike | readonly ImageLike[];
  /** 1 enhances an image at its size, 2 and 4 upscale it; default 4. */
  upscale_factor?: number;
  /** The overlap of neighbouring low-resolution tiles as a fraction of a tile, in (0, 1); default 0.25. */
  overlap?: number;
  /** The calibrated strength, 0 to 8 (default 4): lower levels keep fine text and details, higher ones synthesize more texture. */
  creativity?: number;
  /** A flow timestep in place of the `creativity` preset; one of `transformer.config.baked_timesteps`. */
  one_step_t?: number;
  /** This release returns RawImages ("pil"). */
  output_type?: "pil";
  /** What to return; this release returns the images. */
  output?: "images";
  /** Not in Diffusers: called as each stage starts and after each tile's denoiser pass. */
  progress_callback?: PipelineProgressCallback;
  /** Not in Diffusers: rejects with the signal's reason between stages and tiles. */
  signal?: AbortSignal;
}

type Components = {
  transformer?: KandinskyImageSRTransformer3DModel;
  vae?: AutoencoderKL;
  scheduler?: FlowMatchEulerDiscreteScheduler;
};
type LoadOptions = StreamedLoadOptions & Components & { readonly gguf_file?: string; readonly dtype?: ComputeDtype };

function vaeOptions(vae: AutoencoderKL) {
  return { encoder: true, halfPrecisionQk: false, computeDtype: vae.dtype === "float32" ? "float32" : undefined } as const;
}

/** Diffusers' `KandinskyImageSRModularPipeline`, running KandinskyImageSRBlocks. */
export class KandinskyImageSRModularPipeline extends StreamedPipeline<[KandinskyImageSRCallOptions], Promise<RawImage[]>, "transformer" | "vae"> {
  readonly #root: string;
  readonly #gguf: string | undefined;
  #pendingLoads = 0;
  #transformer: KandinskyImageSRTransformer3DModel | null = null;
  #vae: AutoencoderKL | null = null;
  #scheduler: FlowMatchEulerDiscreteScheduler | null = null;
  /** Compile once for all tiles and calls until the denoiser is offloaded or replaced. */
  readonly #residentTransformer = this.component("transformer", async (context, reads) => {
    const { source, config } = this.#transformer!;
    const weights = await loadKandinskyImageSRTransformer(context, source, config, reads);
    return createKandinskyImageSRTransformer(context, config, weights);
  }, denoiser => denoiser.dispose());
  readonly #residentVae = this.component("vae", (context, reads) =>
    AutoencoderKLFlux2Gpu.load(context, this.#vae!, reads, vaeOptions(this.#vae!)), vae => vae.destroy());

  private constructor(root: string, gguf: string | undefined, options: LoadOptions) {
    super(options);
    this.#root = root;
    this.#gguf = gguf;
    this.update_components(options);
  }

  /** Check checkpoint support and WebGPU availability without fetching weights. */
  static checkAvailability(pretrained_model_name_or_path: string, options: { revision?: string; gguf_file?: string } = {}): Promise<PipelineAvailability> {
    return checkStreamedPipelineAvailability(resolvePipeline(pretrained_model_name_or_path, "KandinskyImageSRModularPipeline", options));
  }

  /** Create the pipeline from a supported Hub repository or snapshot URL. For a GGUF repository, `gguf_file` selects the denoiser and
   *  defaults to the first supported file. The base snapshot supplies the other components. */
  static async from_pretrained(pretrained_model_name_or_path: string, options: LoadOptions = {}): Promise<KandinskyImageSRModularPipeline> {
    const { root, gguf } = await readModularPipelineSnapshot(
      resolvePipeline(pretrained_model_name_or_path, "KandinskyImageSRModularPipeline", options));
    const pipe = new KandinskyImageSRModularPipeline(root, gguf, options);
    return pipe.initialize(() => pipe.load_components({ dtype: options.vae?.dtype ?? options.dtype }));
  }

  /** Diffusers' `load_components`: the `names` components (default all) that `update_components`
   *  has not supplied, in `dtype`. */
  async load_components({ names = COMPONENTS, dtype = this.#vae?.dtype ?? "float32" }: { names?: readonly Component[]; dtype?: ComputeDtype } = {}): Promise<void> {
    ++this.#pendingLoads;
    try {
      const root = this.#root, signal = this.loadSignal, wanted = (name: Component) => names.includes(name) && !this[name];
      const options = { ...snapshotOptions({ signal }), dtype };
      const components = await loadComponents({
        transformer: !wanted("transformer") ? undefined : this.#gguf
          ? KandinskyImageSRTransformer3DModel.from_single_file(this.#gguf, { ...options, config: root, quantization_config: new GGUFQuantizationConfig() })
          : KandinskyImageSRTransformer3DModel.from_pretrained(root, options),
        vae: names.includes("vae") && this.#vae?.dtype !== dtype ? AutoencoderKL.from_pretrained(root, options) : undefined,
        scheduler: wanted("scheduler") ? readJson<FlowMatchEulerConfig>(root, "scheduler/scheduler_config.json", { signal }).then(FlowMatchEulerDiscreteScheduler.from_config) : undefined,
      }, signal);
      this.#applyComponents(components);
      await this.attachContext();
      if (names.includes("transformer")) {
        const { source, config } = this.#transformer!;
        await this.#residentTransformer.preload(reads => prepareKandinskyImageSRTransformer(source, config, reads));
      }
      if (names.includes("vae")) {
        const vae = this.#vae!;
        await this.#residentVae.preload(reads => AutoencoderKLFlux2Gpu.prepare(this.device, vae, reads, vaeOptions(vae)));
      }
      this.sealCheckpoints();
    } finally {
      --this.#pendingLoads;
    }
  }

  /** Diffusers' `update_components`: replace any component; a replaced one's resident weights are freed. */
  update_components(components: Components): void {
    assertCanUpdate(this.#pendingLoads > 0);
    this.#applyComponents(components);
  }

  #applyComponents(components: Components): void {
    const { transformer, vae, scheduler } = components;
    if (transformer && transformer !== this.#transformer) {
      void this.#residentTransformer.release();
      this.#transformer = transformer;
    }
    if (vae && vae !== this.#vae) {
      void this.#residentVae.release();
      this.#vae = vae;
    }
    this.#scheduler = scheduler ?? this.#scheduler;
  }

  /** Each component is null (Diffusers' None) until `load_components` or `update_components` supplies it. */
  get transformer(): KandinskyImageSRTransformer3DModel | null { return this.#transformer; }
  get vae(): AutoencoderKL | null { return this.#vae; }
  get scheduler(): FlowMatchEulerDiscreteScheduler | null { return this.#scheduler; }

  get vae_scale_factor(): number { return vaeScaleFactor(this.#vae!.config); }

  /** The output tile side in pixels: the latent size the transformer's tables were computed for. */
  get tile_size(): number { return this.#transformer!.config.baked_latent_size * this.vae_scale_factor; }

  async _call(options: KandinskyImageSRCallOptions): Promise<RawImage[]> {
    options.signal?.throwIfAborted();
    checkModularOutput(options);
    const transformer = this.#transformer, vae = this.#vae, scheduler = this.#scheduler;
    if (!transformer || !vae || !scheduler) throw new Error("Call load_components() before upscaling");
    const { upscale_factor: factor = 4, overlap = 0.25, creativity = 4, one_step_t,
      progress_callback: onProgress, signal } = options;
    const levels = CREATIVITY_TIMESTEPS[factor];
    if (!Number.isInteger(factor) || !levels) {
      throw new Error(`upscale_factor must be one of ${Object.keys(CREATIVITY_TIMESTEPS).join(", ")} but is ${factor}`);
    }
    if (!(overlap > 0 && overlap < 1)) throw new Error(`overlap must be in (0, 1) but is ${overlap}`);
    if (!Number.isInteger(creativity) || creativity < 0 || creativity >= levels.length) {
      throw new Error(`creativity must be an integer from 0 to ${levels.length - 1} but is ${creativity}`);
    }
    const baked = transformer.config.baked_timesteps;
    if (one_step_t !== undefined && !baked.some((value) => Math.abs(one_step_t - value) <= 1e-6)) {
      throw new Error(`one_step_t must be one of the timesteps the transformer supports, ${baked.join(", ")}, but is ${one_step_t}`);
    }
    const latent = transformer.config.baked_latent_size, size = this.tile_size;
    // One Euler step goes from sigma to zero. The baked rows use this same normalized flow time.
    scheduler.setTimesteps({ sigmas: [one_step_t ?? levels[creativity]!] });
    const timestep = -scheduler.stepDelta(0);
    const step = { row: kandinskyImageSRTimestepRow(transformer.config, timestep), timestep, scale: vae.config.scaling_factor };

    await this.attachContext();
    signal?.throwIfAborted();
    const own = this.context, inputs = Array.isArray(options.image) ? options.image as readonly ImageLike[] : [options.image as ImageLike];
    const latentShape = [vae.config.latent_channels, latent, latent];
    const images: ImageTiles[] = [];
    try {
      for (const image of inputs) images.push(new ImageTiles(own, RawImage.from(image), { factor, size, overlap, latentShape }));
      const tiles = images.flatMap((image) => Array.from({ length: image.count }, (_, i) => [image, i] as const));
      this.stage(options, "vae_encoder");
      await this.#residentVae.run(async autoencoder => {
        for (const [image, i] of tiles) {
          signal?.throwIfAborted();
          await autoencoder.encode(await image.pixels(autoencoder.context, i), image.latents(autoencoder.context, i));
        }
      });

      this.stage(options, "transformer");
      await this.#residentTransformer.run(async (denoiser, context) => {
        for (const [n, [image, i]] of tiles.entries()) {
          signal?.throwIfAborted();
          const latents = image.latents(context, i);
          await denoiser.correct(latents, latents, step);
          onProgress?.("denoise", n + 1, tiles.length);
        }
      });

      this.stage(options, "vae");
      return await this.#residentVae.run(async autoencoder => {
        const results: RawImage[] = [];
        for (const image of images) {
          for (let i = 0; i < image.count; ++i) {
            signal?.throwIfAborted();
            await autoencoder.decode(image.latents(autoencoder.context, i), image.decoded(autoencoder.context), latent, latent);
            await image.blend(autoencoder.context, i);
          }
          results.push(await image.image(autoencoder.context));
        }
        return results;
      });
    } finally {
      // The tiles' buffers may still be in use by queued work.
      await own.device.queue.onSubmittedWorkDone().catch(() => {});
      for (const image of images) image.destroy();
    }
  }
}
