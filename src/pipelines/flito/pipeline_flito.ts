/** FLiTo: one image of an object to 3D Gaussians. */
import type { KernelGpuTensor } from "@huggingface/kernels";
import type { ReadCounter } from "../../utils/io/counted-reads.ts";
import { StreamedPipeline, type StreamedLoadOptions } from "../streamed-pipeline.ts";
import type { PipelineProgressCallback } from "../progress.ts";
import { checkStreamedPipelineAvailability, type PipelineAvailability } from "../availability.ts";
import { resolveGenerator, type Generator } from "../../utils/generator.ts";
import { GaussianSplats } from "../../utils/gaussian-splats.ts";
import type { ComputeDtype } from "../../quantizers/quantization.ts";
import type { ImageLike } from "../../utils/raw-image.ts";
import { repoFile, resolvePipeline, resolveRepo, resolveSnapshot, tokenFetch } from "../../loaders/hub.ts";
import { openPipelineSafe, prepareComponent } from "../../loaders/component-weights.ts";
import { loadDenseWeights, type WeightFile, type WeightShapes } from "../../models/dense-layers.ts";
import {
  Dinov2WithRegistersModel, dinov2WithRegistersShapes, dinov2WithRegistersTokens,
} from "../../models/image_encoders/dinov2_with_registers.ts";
import {
  createFLiToImageEncoder, flitoConditioningWidth, FLiToPatchEncoder, flitoPatchEncoderConfig, flitoPatchEncoderShapes,
} from "../../models/image_encoders/flito_patch_encoder.ts";
import {
  createFLiToTransformer, flitoTransformerConfig, FLiToTransformerModel, flitoTransformerShapes,
} from "../../models/transformers/transformer_flito.ts";
import {
  createFLiToGaussianDecoder, createFLiToStructureDecoder, FLiToGaussianDecoder, flitoGaussianDecoderShapes,
  FLiToVoxelDecoder, flitoVoxelDecoderShapes, type FLiToGaussianDecoderConfig, type FLiToVoxelDecoderConfig,
} from "../../models/autoencoders/flito_decoders.ts";
import {
  occupiedCellCenters, TrellisSparseStructureDecoder, trellisSparseStructureDecoderShapes, type TrellisSparseStructureDecoderConfig,
} from "../../models/autoencoders/trellis_sparse_structure_decoder.ts";
import { checkpoints } from "./checkpoints.ts";
import { flitoImageSource, type FLiToImageOptions } from "./image_processing_flito.ts";

// The generator's checkpoint, the models in it, and the weights it was trained against in their own repositories.
const PINNED = checkpoints["apple/FLiTo"].transformer;
const CHECKPOINT = `flito_1step.${PINNED.variant}.safetensors`;
const PREFIX = {
  transformer: "velocity_estimator_ema.module.", patch_encoder: "patch_encoder.",
  voxel_decoder: "pretrained_tokenizer.voxel_decoder.", gaussian_decoder: "pretrained_tokenizer.gs_decoder.",
} as const;
const COMPANIONS = checkpoints["apple/FLiTo"].components;
const IMAGE_ENCODER_FILE = "model.safetensors", STRUCTURE_DECODER_FILE = "ckpts/ss_dec_conv3d_16l8_fp16.safetensors";

// The checkpoint does not record its latent tokenizer's layout. These are the released model's,
// and every weight's shape is checked against them as it loads.
const VOXEL_DECODER: Omit<FLiToVoxelDecoderConfig, "dim_latent"> = {
  dim: 512, num_blocks: 4, attention_dim: 1024, num_heads: 8, mlp_dim: 2048, position_bands: 128, grid_size: 16, out_channels: 8,
};
const GAUSSIAN_DECODER: Omit<FLiToGaussianDecoderConfig, "dim_latent"> = {
  dim: 512, num_blocks: 6, attention_dim: 512, num_heads: 8, mlp_dim: 2048, position_bands: 32,
  gaussians_per_point: 64, sh_coefficients: 16, window_size: 0.25, max_offset: 0.05, min_scale: 0.001, max_scale: 0.01, opacity_bias: 0.1,
};
const STRUCTURE_DECODER: TrellisSparseStructureDecoderConfig = {
  latent_channels: 8, out_channels: 1, channels: [512, 128, 32], num_res_blocks: 2, num_res_blocks_middle: 2,
};

export interface FLiToPipelineCallOptions extends FLiToImageOptions {
  /** The object on a transparent background: RGBA pixels with straight alpha. Nothing removes a background here. */
  image: ImageLike;
  /** Default 1, the number of steps the generator is trained for. More steps divide the way from noise to the object evenly. */
  num_inference_steps?: number;
  generator?: Generator;
  /** `[num_latent, dim_latent]` noise, overriding the generator's. */
  latents?: Float32Array;
  /** `"gaussians"` (default) returns the object; `"latent"` its latent tokens. */
  output_type?: "gaussians" | "latent";
  /** Not in the reference: called as each stage starts, and after each of the generator's steps. */
  progress_callback?: PipelineProgressCallback;
  /** Not in the reference: rejects with the signal's reason between stages and generator steps. */
  signal?: AbortSignal;
}

export interface FLiToPipelineOutput<TGaussians = GaussianSplats[]> {
  gaussians: TGaussians;
}

/** How a call's output is typed: latents for `output_type: "latent"`, Gaussians otherwise. */
export interface FLiToPipeline {
  (options: FLiToPipelineCallOptions & { output_type: "latent" }): Promise<FLiToPipelineOutput<Float32Array>>;
  (options: FLiToPipelineCallOptions & { output_type?: "gaussians" }): Promise<FLiToPipelineOutput>;
}

export type FLiToComponents = Pick<FLiToPipeline,
  "image_encoder" | "patch_encoder" | "transformer" | "voxel_decoder" | "structure_decoder" | "gaussian_decoder">;

/**
 * Apple's FLiTo, with the component names of its reference pipeline:
 *
 *   const pipe = await FLiToPipeline.from_pretrained("apple/FLiTo");
 *   const { gaussians } = await pipe({ image, generator: new Generator().manual_seed(0) });
 *   await gaussians[0].save("object.ply");
 *
 * Weights load in `from_pretrained` and stay resident; see `enable_model_cpu_offload`.
 */
export class FLiToPipeline extends StreamedPipeline<[FLiToPipelineCallOptions], Promise<FLiToPipelineOutput<GaussianSplats[] | Float32Array>>, "image_encoder" | "transformer" | "vae"> {
  /** The DINOv2 backbone whose hidden states describe the image. */
  readonly image_encoder: Dinov2WithRegistersModel;
  readonly patch_encoder: FLiToPatchEncoder;
  readonly transformer: FLiToTransformerModel;
  /** The latent's decoders: to a coarse structure latent, to occupancy, and to the occupied cells' Gaussians. */
  readonly voxel_decoder: FLiToVoxelDecoder;
  readonly structure_decoder: TrellisSparseStructureDecoder;
  readonly gaussian_decoder: FLiToGaussianDecoder;

  /** The precision asked of the linear layers; without it, each runs in the precision its file stores. */
  #dtype?: "float32" | "float16";

  readonly #image = this.component("image_encoder", async (context, reads) => ({
    backbone: (await loadDenseWeights(context, this.image_encoder.source, reads, this.#backboneShapes(), { dtype: this.#dtype })).weights,
    patch: (await loadDenseWeights(context, this.patch_encoder.source, reads, flitoPatchEncoderShapes(this.patch_encoder.config))).weights,
  }));
  readonly #transformer = this.component("transformer", (context, reads) => {
    const { upload, ...options } = flitoTransformerShapes(this.transformer.config);
    return loadDenseWeights(context, this.transformer.source, reads, upload, { ...options, dtype: this.#dtype });
  });
  readonly #decoders = this.component("vae", async (context, reads) => {
    const voxel = flitoVoxelDecoderShapes(this.voxel_decoder.config), gaussian = flitoGaussianDecoderShapes(this.gaussian_decoder.config);
    return {
      voxel: await loadDenseWeights(context, this.voxel_decoder.source, reads, voxel.upload, { host: voxel.host, dtype: this.#dtype }),
      structure: (await loadDenseWeights(context, this.structure_decoder.source, reads,
        trellisSparseStructureDecoderShapes(this.structure_decoder.config))).weights,
      gaussian: await loadDenseWeights(context, this.gaussian_decoder.source, reads, gaussian.upload, { host: gaussian.host, dtype: this.#dtype }),
    };
  });

  private constructor(components: FLiToComponents, load: StreamedLoadOptions) {
    super(load);
    const t = components.transformer.config, voxel = components.voxel_decoder.config;
    if (flitoConditioningWidth(components.patch_encoder.config) !== t.dim_cond_token
      || components.image_encoder.config.hidden_size !== components.patch_encoder.config.backbone.hidden_size
      || voxel.dim_latent !== t.dim_latent || components.gaussian_decoder.config.dim_latent !== t.dim_latent
      || voxel.out_channels !== components.structure_decoder.config.latent_channels) {
      throw new Error("FLiTo component configurations do not match");
    }
    this.image_encoder = components.image_encoder;
    this.patch_encoder = components.patch_encoder;
    this.transformer = components.transformer;
    this.voxel_decoder = components.voxel_decoder;
    this.structure_decoder = components.structure_decoder;
    this.gaussian_decoder = components.gaussian_decoder;
  }

  /** The backbone runs only as deep as the last hidden state the conditioning takes. */
  #backboneShapes() {
    return dinov2WithRegistersShapes(this.image_encoder.config, this.patch_encoder.config.layers.at(-1)! + 1);
  }

  /** Check checkpoint support and WebGPU availability without fetching weights. */
  static checkAvailability(pretrained_model_name_or_path: string, options: { revision?: string } = {}): Promise<PipelineAvailability> {
    return checkStreamedPipelineAvailability(resolvePipeline(pretrained_model_name_or_path, "FLiToPipeline",
      { revision: options.revision ?? PINNED.revision }));
  }

  /**
   * Load a supported Hub repository at its pinned revision, or a directory holding the generator's checkpoint. The image
   * backbone and the structure decoder load from their own repositories. Supplied components
   * replace their counterparts. Weights load here, when `progress_callback` reports loading
   * progress and `signal` can cancel reads; `token` is an access token sent to the Hub only.
   */
  static async from_pretrained(pretrained_model_name_or_path: string, options: StreamedLoadOptions & { token?: string } & Partial<FLiToComponents> & {
    /** Diffusers' `dtype` (`torch_dtype`): `"float16"` or `"bfloat16"` runs the linear layers and the attention
     *  of every model in float16 (WebGPU lacks bfloat16 arithmetic) and needs the `shader-f16` feature. Without
     *  it they compute in the precision their file stores: float32, or float16 for half-precision weights where
     *  the device has `shader-f16`. Norms, sums and convolutions always compute in float32. */
    dtype?: ComputeDtype;
  } = {}): Promise<FLiToPipeline> {
    const { signal, revision = PINNED.revision } = options, fetch = tokenFetch(options.token);
    const root = await resolveSnapshot(pretrained_model_name_or_path, { pipeline: "FLiToPipeline", revision, files: [CHECKPOINT] });
    const companion = async (repo: string, file: string): Promise<WeightFile> => {
      const companionRoot = await resolveRepo(repo);
      await repoFile(companionRoot, file);
      return { root: companionRoot, file, fetch };
    };
    const [backbone, structure] = await Promise.all([
      companion(COMPANIONS.image_encoder, IMAGE_ENCODER_FILE), companion(COMPANIONS.structure_decoder, STRUCTURE_DECODER_FILE),
    ]);
    signal?.throwIfAborted();
    const stored = (prefix: string): WeightFile => ({ root, file: CHECKPOINT, prefix, fetch });
    // The checkpoint's index names the image encoder and sizes the generator; no weights are read yet.
    const index = await openPipelineSafe(root, CHECKPOINT, undefined, signal, fetch);
    let components: FLiToComponents;
    try {
      const hyper = JSON.parse(index.metadata?.hyper_parameters ?? "null") as Record<string, unknown> | null;
      if (typeof hyper?.patch_encoder_name !== "string") throw new Error(`${CHECKPOINT} does not name its image encoder`);
      const patch = flitoPatchEncoderConfig(hyper.patch_encoder_name);
      if (hyper.num_cond_views !== 1 || hyper.cond_width_px !== patch.backbone.image_size || hyper.cond_height_px !== patch.backbone.image_size) {
        throw new Error(`${CHECKPOINT} is not conditioned on one ${patch.backbone.image_size}-pixel square view`);
      }
      const transformer = options.transformer
        ?? FLiToTransformerModel.from_checkpoint(flitoTransformerConfig(hyper, index, PREFIX.transformer), stored(PREFIX.transformer));
      const { dim_latent } = transformer.config;
      components = {
        image_encoder: options.image_encoder ?? Dinov2WithRegistersModel.from_checkpoint(patch.backbone, backbone),
        patch_encoder: options.patch_encoder ?? FLiToPatchEncoder.from_checkpoint(patch, stored(PREFIX.patch_encoder)),
        transformer,
        voxel_decoder: options.voxel_decoder ?? FLiToVoxelDecoder.from_checkpoint({ ...VOXEL_DECODER, dim_latent }, stored(PREFIX.voxel_decoder)),
        structure_decoder: options.structure_decoder ?? TrellisSparseStructureDecoder.from_checkpoint(STRUCTURE_DECODER, structure),
        gaussian_decoder: options.gaussian_decoder ?? FLiToGaussianDecoder.from_checkpoint({ ...GAUSSIAN_DECODER, dim_latent }, stored(PREFIX.gaussian_decoder)),
      };
    } finally {
      await index.close();
    }
    signal?.throwIfAborted();
    const pipe = new FLiToPipeline(components, options);
    pipe.#dtype = options.dtype === "bfloat16" ? "float16" : options.dtype;
    return pipe.attach(async () => {
      // Asked for, float16 is required; stored half-precision weights widen where the device lacks it.
      if (pipe.#dtype === "float16" && !pipe.device.features.has("shader-f16")) {
        throw new Error('dtype "float16" needs a device with the shader-f16 feature');
      }
      // A CPU placement keeps exactly the weights each component uploads. A component opens a file once,
      // so the models that share the checkpoint are prepared from it together.
      const local = (name: "image_encoder" | "transformer" | "vae", ...plans: [WeightFile, WeightShapes][]) => async (reads: ReadCounter) => {
        const files = new Map<string, { root: string; file: string; fetch: WeightFile["fetch"]; names: string[] }>();
        for (const [{ root, file, fetch, prefix = "" }, shapes] of plans) {
          const key = `${root}/${file}`, selected = files.get(key) ?? { root, file, fetch, names: [] };
          selected.names.push(...Object.keys(shapes).map(name => prefix + name));
          files.set(key, selected);
        }
        for (const { names, ...file } of files.values()) await prepareComponent(name, { ...file, select: () => names }, reads);
      };
      const t = flitoTransformerShapes(pipe.transformer.config), voxel = flitoVoxelDecoderShapes(pipe.voxel_decoder.config);
      const gaussian = flitoGaussianDecoderShapes(pipe.gaussian_decoder.config);
      await pipe.#image.preload(local("image_encoder", [pipe.image_encoder.source, pipe.#backboneShapes()],
        [pipe.patch_encoder.source, flitoPatchEncoderShapes(pipe.patch_encoder.config)]));
      await pipe.#transformer.preload(local("transformer", [pipe.transformer.source, { ...t.upload, ...t.host }]));
      await pipe.#decoders.preload(local("vae", [pipe.voxel_decoder.source, { ...voxel.upload, ...voxel.host }],
        [pipe.structure_decoder.source, trellisSparseStructureDecoderShapes(pipe.structure_decoder.config)],
        [pipe.gaussian_decoder.source, { ...gaussian.upload, ...gaussian.host }]));
    });
  }

  /** The image's crop, and the `[tokens, width]` conditioning it becomes. */
  async #encodeImage(options: FLiToPipelineCallOptions, conditioning: KernelGpuTensor): Promise<void> {
    const { config } = this.patch_encoder;
    const image = flitoImageSource(options.image, config.backbone.image_size, options);
    this.stage(options, "image_encoder");
    await this.#image.run(async ({ backbone, patch }, context) => {
      const encoder = await createFLiToImageEncoder(context, config, backbone, patch, image, context.fromGpuBuffer(conditioning.buffer, conditioning));
      try {
        await encoder.encode();
      } finally {
        encoder.dispose();
      }
    });
  }

  async #decode(options: FLiToPipelineCallOptions, latents: KernelGpuTensor): Promise<GaussianSplats> {
    this.stage(options, "vae");
    return this.#decoders.run(async ({ voxel, structure, gaussian }, context) => {
      const latent = context.fromGpuBuffer(latents.buffer, latents), config = this.gaussian_decoder.config;
      const occupancy = await createFLiToStructureDecoder(context, this.voxel_decoder.config, voxel, this.structure_decoder.config, structure, latent);
      let centers: Float32Array;
      try {
        const { logits, size } = await occupancy.decode();
        centers = occupiedCellCenters(logits, size);
      } finally {
        occupancy.dispose();
      }
      options.signal?.throwIfAborted();
      // The occupied cells differ for every object, so their decoder is compiled for each.
      const decoder = await createFLiToGaussianDecoder(context, config, gaussian, latent, centers);
      try {
        return new GaussianSplats(await decoder.decode());
      } finally {
        decoder.dispose();
      }
    });
  }

  async _call(options: FLiToPipelineCallOptions): Promise<FLiToPipelineOutput<GaussianSplats[] | Float32Array>> {
    options.signal?.throwIfAborted();
    const { output_type = "gaussians", num_inference_steps: steps = 1 } = options, t = this.transformer.config;
    if (!Number.isInteger(steps) || steps < 1) throw new Error("num_inference_steps must be a positive integer");
    if (output_type !== "gaussians" && output_type !== "latent") throw new Error('output_type must be "gaussians" or "latent"');
    if (options.latents && options.latents.length !== t.num_latent * t.dim_latent) {
      throw new Error(`latents must hold ${t.num_latent} x ${t.dim_latent} values`);
    }
    const conditioning = this.context.zeros({ dtype: "float32",
      shape: [dinov2WithRegistersTokens(this.image_encoder.config), flitoConditioningWidth(this.patch_encoder.config)] });
    const latents = this.context.zeros({ dtype: "float32", shape: [t.num_latent, t.dim_latent] });
    try {
      await this.#encodeImage(options, conditioning);
      latents.write(options.latents ?? resolveGenerator(options.generator).randn(latents.size));
      this.stage(options, "transformer");
      await this.#transformer.run(async (weights, context) => {
        const model = await createFLiToTransformer(context, t, weights,
          context.fromGpuBuffer(conditioning.buffer, conditioning), context.fromGpuBuffer(latents.buffer, latents));
        try {
          for (let i = 0; i < steps; ++i) {
            options.signal?.throwIfAborted();
            await model.step(i / steps, (i + 1) / steps);
            options.progress_callback?.("denoise", i + 1, steps);
          }
        } finally {
          model.dispose();
        }
      });
      if (output_type === "latent") return { gaussians: await latents.read() as Float32Array };
      return { gaussians: [await this.#decode(options, latents)] };
    } finally {
      conditioning.destroy();
      latents.destroy();
    }
  }
}
