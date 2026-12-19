// FLUX.3 Klein (step-distilled), with the API of Diffusers' modular pipeline:
//
//   const pipe = await ModularPipeline.from_pretrained("unsloth/flux-3-image-klein-GGUF");
//   const [image] = await pipe({ prompt, generator: new Generator().manual_seed(0), output: "images" });
//
// The blocks run as Flux3DistilledAutoBlocks' text-to-image workflow: the Qwen3-VL prompt
// embedding (no prompt upsampler: the prompt is used as typed), noise drawn in float32, the
// constant-shift schedule over 16 steps, the flow-map denoiser told each step's target, and the
// FLUX.2 VAE decode. All weights load in `from_pretrained`.
import { FlowMatchEulerDiscreteScheduler, linearSigmas } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import { checkDenoisingOptions, denoiseEuler, type DenoisingOptions } from "../../pipelines/callable.ts";
import { StreamedPipeline, type StreamedLoadOptions } from "../../pipelines/streamed-pipeline.ts";
import { assertCanUpdate, checkModularOutput } from "../standard-modular-pipeline.ts";
import { packTokens, resolveGenerator, type Generator } from "../../utils/generator.ts";
import { RawImage } from "../../utils/raw-image.ts";
import { GGUFQuantizationConfig } from "../../quantizers/quantization.ts";
import { loadComponents, resolvePipeline, readModularPipelineSnapshot, snapshotOptions } from "../../loaders/hub.ts";
import { identityGgufMap } from "../../loaders/gguf-weights.ts";
import { checkStreamedPipelineAvailability, type PipelineAvailability } from "../../pipelines/availability.ts";
import { AutoencoderKLFlux2, vaeScaleFactor } from "../../models/autoencoders/autoencoder_kl_flux2.ts";
import { fluxImageGrid } from "../../models/flux2/latent-utils.ts";
import { loadQwen3VLEmbeddings, loadQwen3VLLayers, Qwen3VLForConditionalGeneration, Qwen3VLProcessor } from "../../models/text_encoders/qwen3_vl.ts";
import { encodeFlux3Prompt, tokenizeFlux3Prompt, FLUX3_TEXT_LAYERS_PER_GROUP, FLUX3_TEXT_OUT_LAYERS } from "../../models/flux3/flux3-text-encoder.ts";
import { createFlux3Transformer, flux3TransformerWeightShapes, loadFlux3TransformerGguf } from "../../models/flux3/flux3-transformer.ts";
import { AutoencoderKLFlux2Gpu } from "../../models/autoencoders/autoencoder_kl_flux2_gpu.ts";
import { Flux3Transformer2DModel } from "../../models/flux3/flux3-components.ts";

/** Flux3SetTimestepsStep's scheduler: a constant shift ("alpha") on default sigmas. */
const FLUX3_SCHEDULER_CONFIG = { shift: 6.93 } as const;
const FLUX3_DISTILLED_STEPS = 16;
const FLUX3_DEFAULT_SIZE = 1024;

/** The keyword arguments of the distilled FLUX.3 modular pipeline's text-to-image workflow. */
export interface Flux3DistilledCallOptions extends DenoisingOptions<Flux3DistilledModularPipeline> {
  prompt: string;
  /** Default 1024; rounded down to a multiple of 16 (minimum 16). */
  height?: number;
  width?: number;
  /** Default 16; the checkpoint is trained for 4 to 16 steps. */
  num_inference_steps?: number;
  /** Explicit sigmas, overriding `num_inference_steps`. */
  sigmas?: readonly number[];
  num_images_per_prompt?: 1;
  generator?: Generator;
  /** `[latentHeight * latentWidth, 128]` tokens, overriding the generator's noise. */
  latents?: Float32Array;
  /** Default 8192: prompts longer than this many tokens are truncated. */
  max_sequence_length?: number;
  /** What to return; this release returns the images. */
  output?: "images";
}

type Components = {
  transformer?: Flux3Transformer2DModel;
  text_encoder?: Qwen3VLForConditionalGeneration;
  tokenizer?: Qwen3VLProcessor;
  vae?: AutoencoderKLFlux2;
  scheduler?: FlowMatchEulerDiscreteScheduler;
};
type LoadOptions = StreamedLoadOptions & Components & { readonly gguf_file?: string; readonly token?: string };

async function resolveFlux3(path: string, options: LoadOptions) {
  const checkpoint = await resolvePipeline(path, "Flux3DistilledModularPipeline", options, "gguf_file");
  if (!options.transformer && !checkpoint.gguf) throw new Error("This snapshot's transformer must be a GGUF: pass gguf_file or use a GGUF checkpoint");
  return checkpoint;
}

/** Diffusers' `Flux3DistilledModularPipeline`: the step-distilled FLUX.3 Klein. */
export class Flux3DistilledModularPipeline extends StreamedPipeline<[Flux3DistilledCallOptions], Promise<RawImage[]>, "text_encoder" | "transformer" | "vae"> {
  readonly #root: string;
  readonly #defaultGguf: string | undefined;
  #pendingLoads = 0;
  readonly #token: string | undefined;
  #transformer: Flux3Transformer2DModel | null = null;
  #text_encoder: Qwen3VLForConditionalGeneration | null = null;
  #tokenizer: Qwen3VLProcessor | null = null;
  #vae: AutoencoderKLFlux2 | null = null;
  #scheduler = FlowMatchEulerDiscreteScheduler.from_config(FLUX3_SCHEDULER_CONFIG);
  readonly #text = this.streamedTextEncoder();
  readonly #residentTransformer = this.component("transformer", (context, reads) => {
    const { source, config } = this.#transformer!;
    return loadFlux3TransformerGguf(context, source.gguf, config, reads);
  });
  // Match Diffusers' BF16 load of the F32 snapshot before conversion to the compute dtype.
  readonly #residentVae = this.component("vae", (context, reads) =>
    AutoencoderKLFlux2Gpu.load(context, this.#vae!, reads, { roundF32: true }), decoder => decoder.destroy());

  private constructor(root: string, defaultGguf: string | undefined, options: LoadOptions) {
    super(options);
    this.#root = root;
    this.#defaultGguf = defaultGguf;
    this.#token = options.token;
    this.update_components(options);
  }

  /** Check checkpoint support and WebGPU availability without fetching weights. */
  static checkAvailability(pretrained_model_name_or_path: string, options: { revision?: string; gguf_file?: string } = {}): Promise<PipelineAvailability> {
    return checkStreamedPipelineAvailability(resolveFlux3(pretrained_model_name_or_path, options));
  }

  /**
   * Create the pipeline from a supported Hub repository or a snapshot of
   * `unsloth/flux-3-image-klein`. For the base snapshot, pass the denoiser path in `gguf_file`.
   * For a GGUF repository, `gguf_file` selects the denoiser and defaults to the first
   * supported file. Weights load in `from_pretrained`, when `progress_callback` reports
   * loading progress and `signal` can cancel reads. As in Diffusers, `token` is an access token
   * for a gated repo (`black-forest-labs/flux-3-image-klein`), sent to the Hub only.
   */
  static async from_pretrained(pretrained_model_name_or_path: string, options: LoadOptions = {}): Promise<Flux3DistilledModularPipeline> {
    const { root, gguf } = await readModularPipelineSnapshot(resolveFlux3(pretrained_model_name_or_path, options));
    const pipe = new Flux3DistilledModularPipeline(root, gguf, options);
    return pipe.initialize(() => pipe.load_components());
  }

  /** Diffusers' `load_components`: read the components' configs and tokenizer, except those
   *  `update_components` supplied, the denoiser coming from the repo's GGUF. */
  async load_components(): Promise<void> {
    ++this.#pendingLoads;
    try {
      const root = this.#root;
      const signal = this.loadSignal, options = snapshotOptions({ signal, token: this.#token });
      const components = await loadComponents({
        transformer: this.#transformer ?? Flux3Transformer2DModel.from_single_file(this.#defaultGguf!, { ...options, config: root, quantization_config: new GGUFQuantizationConfig() }),
        text_encoder: this.#text_encoder ?? Qwen3VLForConditionalGeneration.from_pretrained(root, options),
        tokenizer: this.#tokenizer ?? Qwen3VLProcessor.from_pretrained(root, { ...options, subfolder: "text_encoder" }),
        vae: this.#vae ?? AutoencoderKLFlux2.from_pretrained(root, options),
      }, signal);
      this.#applyComponents(components);
      await this.attachContext();
      await this.#loadText(components.text_encoder);
      await this.#residentTransformer.preload({
        ...components.transformer.source,
        selectGguf: source => [...identityGgufMap(source, flux3TransformerWeightShapes(components.transformer.config), "FLUX.3").keys()],
      });
      await this.#residentVae.preload(reads => AutoencoderKLFlux2Gpu.prepare(this.device, components.vae, reads, { roundF32: true }));
      this.sealCheckpoints();
    } finally {
      --this.#pendingLoads;
    }
  }

  #loadText({ source, config: { text_config } }: Qwen3VLForConditionalGeneration): Promise<void> {
    const depth = FLUX3_TEXT_OUT_LAYERS.at(-1);
    return this.#text.preload(
      reads => loadQwen3VLEmbeddings({ ...source, reads }, text_config, { depth }),
      (context, layers, reads) => loadQwen3VLLayers(context, { ...source, reads }, text_config, layers,
        FLUX3_TEXT_LAYERS_PER_GROUP, depth));
  }

  /** Diffusers' `update_components`: replace any component, or the scheduler; a replaced one's resident weights are freed. */
  update_components(components: Components): void {
    assertCanUpdate(this.#pendingLoads > 0);
    this.#applyComponents(components);
  }

  #applyComponents(components: Components): void {
    const { transformer, text_encoder, tokenizer, vae, scheduler } = components;
    if (transformer && transformer.config.flow_map !== true) throw new Error("FLUX.3 requires a step-distilled (flow_map) checkpoint");
    if (text_encoder?.source.gguf_file !== undefined) throw new Error("FLUX.3 streams its text encoder from a snapshot; a gguf_file text encoder is not supported");
    this.#scheduler = scheduler ?? this.#scheduler;
    if (transformer && transformer !== this.#transformer) {
      void this.#residentTransformer.release();
      this.#transformer = transformer;
    }
    if (text_encoder && text_encoder !== this.#text_encoder) {
      this.embeddings = undefined;
      this.forget("text_encoder");
      this.#text.release();
      this.#text_encoder = text_encoder;
    }
    this.#tokenizer = tokenizer ?? this.#tokenizer;
    if (vae && vae !== this.#vae) {
      void this.#residentVae.release();
      this.#vae = vae;
    }
  }

  /** Each component is null (Diffusers' None) until `load_components` or `update_components` supplies it. */
  get transformer(): Flux3Transformer2DModel | null { return this.#transformer; }
  get text_encoder(): Qwen3VLForConditionalGeneration | null { return this.#text_encoder; }
  get tokenizer(): Qwen3VLProcessor | null { return this.#tokenizer; }
  get vae(): AutoencoderKLFlux2 | null { return this.#vae; }
  get scheduler(): FlowMatchEulerDiscreteScheduler { return this.#scheduler; }

  async _call(options: Flux3DistilledCallOptions): Promise<RawImage[]> {
    checkModularOutput(options);
    checkDenoisingOptions(options);
    const transformerComponent = this.#transformer, text_encoder = this.#text_encoder, tokenizer = this.#tokenizer, vae = this.#vae;
    if (!transformerComponent || !text_encoder || !tokenizer || !vae) throw new Error("Call load_components() before generating");
    const { prompt, height = FLUX3_DEFAULT_SIZE, width = FLUX3_DEFAULT_SIZE } = options;
    const { patchH: latentH, patchW: latentW, imageSeq: tokens } = fluxImageGrid(height, width, vaeScaleFactor(vae.config));
    const channels = transformerComponent.config.in_channels;
    const tokenized = tokenizeFlux3Prompt(tokenizer, prompt, options.max_sequence_length);
    const schedule = this.#scheduler;
    schedule.setTimesteps({ sigmas: options.sigmas ?? linearSigmas(options.num_inference_steps ?? FLUX3_DISTILLED_STEPS) });
    const timesteps = schedule.timesteps!;

    // Noise is drawn as (1, channels, h, w) in float32, then packed to tokens (B, h*w, channels).
    if (options.latents && options.latents.length !== tokens * channels) throw new Error(`latents must hold ${tokens} x ${channels} values`);
    const initialLatents = options.latents ? Float32Array.from(options.latents) : packTokens(resolveGenerator(options.generator).randn(channels * tokens), channels, tokens);

    // A call's prompt embedding and latents live on the pipeline's context: each component wraps them on its own.
    await this.attachContext();
    const own = this.context;

    this.stage(options, "text_encoder");
    await this.#loadText(text_encoder);
    const latents = own.zeros({ dtype: "float32", shape: [tokens, channels] });
    try {
      // Both contexts borrow the prompt buffer until denoising finishes. Only the latents go to the VAE.
      const promptEmbeds = own.zeros({ dtype: "float32", shape: [tokenized.inputIds.length, transformerComponent.config.joint_attention_dim] });
      try {
        const [rows] = await this.embeddings!([tokenized.inputIds], this.loadSignal);
        await this.#text.run((context, layers, reads) => {
          const output = context.fromGpuBuffer(promptEmbeds.buffer, promptEmbeds);
          return encodeFlux3Prompt(context, { ...text_encoder.source, reads, signal: this.loadSignal },
            text_encoder.config.text_config, tokenized, output, rows!, layers);
        });

        this.stage(options, "transformer");
        latents.write(initialLatents);
        await this.#residentTransformer.run(async (weights, context) => {
          const prompt = context.fromGpuBuffer(promptEmbeds.buffer, promptEmbeds);
          const sample = context.fromGpuBuffer(latents.buffer, latents);
          const model = await createFlux3Transformer(context, transformerComponent.config, weights, prompt, latentH, latentW, sample);
          try {
            await denoiseEuler(this, options, schedule, sample, (timestep, sigmas, i) =>
              model.step(timestep, timesteps[i + 1] ?? 0, sigmas));
          } finally {
            model.dispose();
          }
        });
      } finally {
        promptEmbeds.destroy();
      }

      this.stage(options, "vae");
      const decoded = await this.#residentVae.run(decoder => decoder.decodeRgb(latents, latentH * 2, latentW * 2));
      return [new RawImage(decoded.rgb, decoded.width, decoded.height, 3)];
    } finally {
      latents.destroy();
    }
  }
}
