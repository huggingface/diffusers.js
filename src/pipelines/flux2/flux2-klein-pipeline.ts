import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import type { ResourceReadOptions } from "../../utils/model-io/resource-root-io.ts";
import { createGpuResourceScope, type GpuResourceScope } from "../../utils/gpu-resources.ts";
import { createPipelineDevice, pipelineDevice, getPipelineIo } from "../pipeline-runtime.ts";
import { vaeFiles } from "../../loaders/component-weights.ts";
import { resolveSnapshot } from "../../loaders/hub.ts";
import { waitForReleases } from "../../loaders/resident-weights.ts";
import { vaeScaleFactor, type AutoencoderKLFlux2 } from "../../models/autoencoders/autoencoder_kl_flux2.ts";
import { Callable, checkDenoisingOptions, type DenoisingOptions } from "../callable.ts";
import type { PipelineProgressCallback } from "../progress.ts";
import { deviceContext, type StreamedLoadOptions } from "../streamed-pipeline.ts";
import type { FlowMatchEulerDiscreteScheduler } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import { resolveGenerator, type Generator } from "../../utils/generator.ts";
import { RawImage } from "../../utils/raw-image.ts";
import { Qwen2Tokenizer, textEncoderFiles, transformerFiles, type Flux2Components, type Flux2Transformer2DModel, type Qwen3ForCausalLM } from "../../models/flux2/flux2-components.ts";
import { flux2CheckSupport } from "./flux2-support.ts";
import { decodeFlux2PackedLatentsToRgb, runFlux2DenoisingSteps, setFlux2Timesteps, type Flux2PhaseLog } from "./generation-utils.ts";
import { startGpuTimer } from "./gpu-phase-fences.ts";
import { fluxImageGrid, makeFlux2PackedLatents } from "../../models/flux2/latent-utils.ts";
import { loadFlux2, type LoadedFlux2 } from "./loading.ts";
import { FLUX2_TEXT_SEQUENCE_LENGTH, tokenizeFlux2Prompt } from "./prompt-utils.ts";

/** Track which device owns each prompt tensor across staged loads. */
const promptStates = new WeakMap<KernelGpuTensor, GPUDevice>();

/** Arguments to `Flux2KleinPipeline.__call__`. Step callbacks receive packed latents
 *  shaped `[(height / 16) * (width / 16), 128]` when requested. */
export interface Flux2KleinPipelineCallOptions extends DenoisingOptions<Flux2KleinPipeline> {
  /** Required unless `prompt_embeds` is given; cannot pass both. */
  prompt?: string;
  /** Default 1024; rounded down to a multiple of 16 (minimum 16). */
  height?: number;
  width?: number;
  /** Default 4: the Bonsai checkpoints are step-distilled (Diffusers' default is 50). */
  num_inference_steps?: number;
  /** Explicit sigmas instead of `linspace(1, 1 / num_inference_steps, num_inference_steps)`. */
  sigmas?: readonly number[];
  /** Ignored, as in Diffusers: the distilled checkpoints are guidance-free. */
  guidance_scale?: number;
  num_images_per_prompt?: 1;
  /** `new Generator().manual_seed(0)` draws the noise `torch.Generator().manual_seed(0)` draws. */
  generator?: Generator;
  /** `[128, height / 16, width / 16]` channel-major, as Diffusers takes them and the generator draws them;
   *  overrides the generator's noise. */
  latents?: Float32Array;
  /** Text-encoder hidden states from `encode_prompt`, on this pipeline's device. Cannot be combined with `prompt`. */
  prompt_embeds?: KernelGpuTensor;
  /** `"latent"` returns Diffusers' VAE latents: denormalized and unpatchified, `[32, height / 8, width / 8]`. */
  output_type?: "pil" | "latent";
  max_sequence_length?: typeof FLUX2_TEXT_SEQUENCE_LENGTH;
  /**
   * Reduce peak GPU memory by waiting for denoising to finish and freeing the transformer
   * before VAE decode. The pipeline cannot generate again after this call.
   */
  release_transformer_before_decode?: boolean;
}

export interface Flux2PipelineOutput<TImages = RawImage[]> {
  images: TImages;
}

export type Flux2Component = "text_encoder" | "transformer" | "vae";

/** How a call's output is typed: latents for `output_type: "latent"`, images otherwise. */
export interface Flux2KleinPipeline {
  (options: Flux2KleinPipelineCallOptions & { output_type: "latent" }): Promise<Flux2PipelineOutput<Float32Array>>;
  (options: Flux2KleinPipelineCallOptions & { output_type?: "pil" }): Promise<Flux2PipelineOutput>;
}

/** Diffusers' `Flux2KleinPipeline`, for the Bonsai checkpoints. Browser loads use
 *  HTTP range requests for weights. */
export class Flux2KleinPipeline extends Callable<[Flux2KleinPipelineCallOptions], Promise<Flux2PipelineOutput<RawImage[] | Float32Array>>> {
  /**
   * Read weight headers to check each buffer against the device limits. Unsupported
   * checkpoints and devices return `{ ok: false, reason }`. If the headers cannot be read,
   * the check returns `{ ok: true }` and the subsequent load reports any read error.
   */
  static async checkAvailability(modelRootOrId: string, options: Pick<PipelineLoadOptions, "revision" | "fetch"> = {}): Promise<{ ok: boolean; reason?: string }> {
    let modelRoot: string;
    try {
      modelRoot = await resolveSnapshot(modelRootOrId, { pipeline: "Flux2KleinPipeline", revision: options.revision });
    } catch (error) {
      return { ok: false, reason: error instanceof Error ? error.message : String(error) };
    }
    const gpu = await pipelineDevice();
    if ("reason" in gpu) return { ok: false, reason: gpu.reason };
    try {
      const reason = await flux2CheckSupport(modelRoot, getPipelineIo(), gpu.device, options.fetch);
      return reason ? { ok: false, reason } : { ok: true };
    } catch {
      // Headers unreadable (offline / CORS / no range support): don't block — the real load surfaces it.
      return { ok: true };
    } finally {
      await gpu.release();
    }
  }

  /**
   * Load a supported Hub repository or snapshot URL. Supplied components replace
   * their counterparts in the snapshot. While weights stream, the loader checks
   * each buffer against the GPU limits. On failure it releases any device it created.
   *
   * Resolves once all requested components are loaded. A weight failure rejects this
   * load. Components explicitly set to null are skipped.
   */
  static async from_pretrained(modelRootOrId: string, options: PipelineLoadOptions = {}): Promise<Flux2KleinPipeline> {
    const modelRoot = await resolveSnapshot(modelRootOrId, { pipeline: "Flux2KleinPipeline", revision: options.revision, files: [
      "model_index.json",
      ...(options.scheduler ? [] : ["scheduler/scheduler_config.json"]),
      ...(options.text_encoder !== null && !options.tokenizer ? Qwen2Tokenizer.files : []),
      ...(options.text_encoder === undefined ? Object.values(textEncoderFiles()) : []),
      ...(options.transformer === undefined ? Object.values(transformerFiles()) : []),
      ...(options.vae === undefined ? Object.values(vaeFiles) : []),
    ] });
    // A caller-supplied device keeps prompt embeddings alive across pipeline loads.
    const own = options.device ? undefined : await createPipelineDevice();
    try {
      const context = own?.context ?? await deviceContext(options.device!);
      const loaded = await loadFlux2(context, modelRoot, options, getPipelineIo());
      return new Flux2KleinPipeline(loaded, own?.release ?? loaded.rt.queueIdle);
    } catch (error) {
      await own?.release();
      throw error;
    }
  }

  readonly #release: () => Promise<void>;
  #loaded: LoadedFlux2 | null;
  #disposal?: Promise<void>;
  #transformerReleased = false;
  /** Null when this pipeline was loaded without the component (the staged two-phase load). */
  readonly transformer: Flux2Transformer2DModel | null;
  readonly text_encoder: Qwen3ForCausalLM | null;
  /** Null when loaded without a text encoder and given none: nothing tokenizes then. */
  readonly tokenizer: Qwen2Tokenizer | null;
  readonly vae: AutoencoderKLFlux2 | null;

  private constructor(loaded: LoadedFlux2, release: () => Promise<void>) {
    super();
    this.#loaded = loaded;
    this.#release = release;
    ({ transformer: this.transformer, text_encoder: this.text_encoder, tokenizer: this.tokenizer, vae: this.vae } = loaded.components);
  }

  get #gpu(): LoadedFlux2 {
    if (!this.#loaded) throw new Error("Flux2KleinPipeline has been disposed");
    return this.#loaded;
  }

  get _exclude_from_cpu_offload(): readonly Flux2Component[] { return this.#gpu.excluded; }
  set _exclude_from_cpu_offload(names: readonly Flux2Component[]) { this.#gpu.excluded = names; }
  enable_model_cpu_offload(): void { this.#gpu.enableOffload(); }

  /** Assign a scheduler built with FlowMatchEulerDiscreteScheduler.from_config to change the schedule. */
  get scheduler(): FlowMatchEulerDiscreteScheduler { return this.#gpu.scheduler; }
  set scheduler(scheduler: FlowMatchEulerDiscreteScheduler) { this.#gpu.scheduler = scheduler; }

  async _call(options: Flux2KleinPipelineCallOptions): Promise<Flux2PipelineOutput<RawImage[] | Float32Array>> {
    const gpu = this.#gpu;
    checkDenoisingOptions(options);
    if (options.max_sequence_length !== undefined && options.max_sequence_length !== FLUX2_TEXT_SEQUENCE_LENGTH) {
      throw new Error(`max_sequence_length must be ${FLUX2_TEXT_SEQUENCE_LENGTH}`);
    }
    const { prompt, prompt_embeds, output_type } = options;
    if (prompt !== undefined && prompt_embeds !== undefined) throw new Error("Cannot forward both `prompt` and `prompt_embeds`: pass one or the other");
    if (prompt === undefined && prompt_embeds === undefined) throw new Error("Provide either `prompt` or `prompt_embeds`");
    if (prompt === "") throw new Error("prompt must be a non-empty string");
    if (output_type === "latent" && options.release_transformer_before_decode) {
      throw new Error('release_transformer_before_decode applies when decoding: output_type must be "pil"');
    }
    if (this.#transformerReleased) throw new Error("The transformer was freed by release_transformer_before_decode");

    const scope = createGpuResourceScope();
    try {
      return await this.#generate(options, gpu, scope);
    } finally {
      scope.destroy();
      await waitForReleases([gpu.done(gpu.denoiser), gpu.done(gpu.decoder)]);
    }
  }

  async #generate({
    prompt, height = 1024, width = 1024, num_inference_steps = 4, sigmas, generator, latents: inputLatents,
    output_type, progress_callback: progress, callback_on_step_end, callback_on_step_end_tensor_inputs,
    prompt_embeds, release_transformer_before_decode, signal,
  }: Flux2KleinPipelineCallOptions, gpu: LoadedFlux2, scope: GpuResourceScope) {
    // Even latent output uses the VAE's normalization statistics.
    const vaeConfig = this.vae?.config;
    if (!vaeConfig) throw new Error("This pipeline was loaded without a VAE");
    const grid = fluxImageGrid(height, width, vaeScaleFactor(vaeConfig));
    const { rt, scheduler } = gpu;
    setFlux2Timesteps(scheduler, grid.imageSeq, num_inference_steps, sigmas);
    // As in Diffusers, draw noise directly in the patched shape and pack it into tokens.
    const latents = makeFlux2PackedLatents({
      generator: resolveGenerator(generator),
      grid,
      latentChannels: vaeConfig.latent_channels,
      latents: inputLatents,
    });
    signal?.throwIfAborted();

    const log = phaseLog(rt.context, progress);
    let encoderHiddenStatesT = prompt_embeds;
    if (encoderHiddenStatesT) {
      const device = promptStates.get(encoderHiddenStatesT);
      if (!device) throw new Error("prompt_embeds must be a GPU tensor from encode_prompt");
      if (device !== rt.device) throw new Error("prompt_embeds belong to a different device");
      if (encoderHiddenStatesT.shape.length !== 2) throw new Error("prompt_embeds must have shape [sequence, joint_attention_dim]");
      log?.("text_encoder", "text encode cache");
    } else {
      encoderHiddenStatesT = await this.#encodePrompt(gpu, prompt!, log, scope, signal);
    }

    signal?.throwIfAborted();
    if (this.#disposal) throw new Error("Flux2KleinPipeline has been disposed");
    const transformer = await gpu.denoiser?.use(signal);
    if (!transformer) throw new Error("This pipeline was loaded without a transformer");
    const stackDim = encoderHiddenStatesT.shape[1], jointDim = transformer.config.joint_attention_dim;
    if (stackDim !== jointDim) throw new Error(`prompt_embeds has width ${stackDim}; expected joint_attention_dim ${jointDim}`);

    log?.("transformer", "scheduler");
    const hsPackedT = scope.track(rt.context.zeros({ dtype: "float32", shape: latents.shape }));
    hsPackedT.write(latents.values);

    await runFlux2DenoisingSteps({
      pipe: this, queueIdle: rt.queueIdle, transformer, scheduler, hsPackedT, encoderHiddenStatesT, latents,
      signal, log, callback_on_step_end, callback_on_step_end_tensor_inputs,
    });

    if (signal) {
      await rt.queueIdle();
      signal.throwIfAborted();
    }
    if (release_transformer_before_decode) this.#transformerReleased = true;
    await gpu.done(gpu.denoiser, release_transformer_before_decode);
    if (release_transformer_before_decode) log?.("vae", "transformer released");
    const vae = await gpu.decoder!.use(signal);
    if (output_type === "latent") return { images: await vae.unpackLatents(hsPackedT, latents.latentH, latents.latentW) };
    const image = await decodeFlux2PackedLatentsToRgb({ queueIdle: rt.queueIdle, vae, hsPackedT, latents, log });
    return { images: [new RawImage(image.rgb, image.width, image.height, 3)] };
  }

  /**
   * Encode a prompt for reuse on the same device. To reduce peak memory, supply your own
   * device, dispose this pipeline, then reload with `text_encoder: null` and pass the
   * returned `prompt_embeds` to generation. Call `prompt_embeds.destroy()` when finished.
   */
  async encode_prompt(prompt: string, options: { progress_callback?: PipelineProgressCallback | null } = {}): Promise<{ prompt_embeds: KernelGpuTensor }> {
    const gpu = this.#gpu;
    return { prompt_embeds: await this.#encodePrompt(gpu, prompt, phaseLog(gpu.rt.context, options.progress_callback)) };
  }

  async #encodePrompt(gpu: LoadedFlux2, prompt: string, log: Flux2PhaseLog | null, scope?: GpuResourceScope, signal?: AbortSignal) {
    const { rt, text, components: { tokenizer } } = gpu;
    if (!tokenizer || !text) throw new Error("This pipeline was loaded without a text encoder: pass prompt_embeds");
    log?.("text_encoder", "tokenize");
    const { inputIds, tokenCount, sourceTokenCount } = tokenizeFlux2Prompt(tokenizer, prompt);
    const truncated = sourceTokenCount > tokenCount ? ` (truncated from ${sourceTokenCount})` : "";
    log?.("text_encoder", `tokens: ${tokenCount}/${inputIds.length}${truncated}`);

    const textEncoder = await text.use(signal);
    try {
      const mark = log && startGpuTimer(rt.queueIdle);
      log?.("text_encoder", "text encode submitted");
      const encoded = await textEncoder.encode(inputIds, { scope, validTokenCount: tokenCount });
      mark?.(ms => log?.("text_encoder", `text encode done — ${ms.toFixed(0)}ms`));
      promptStates.set(encoded, rt.device);
      return encoded;
    } finally {
      await gpu.done(text);
    }
  }

  dispose(): Promise<void> {
    if (this.#disposal) return this.#disposal;
    this.#disposal = this.#gpu.close().finally(this.#release);
    this.#loaded = null;
    return this.#disposal;
  }
}

/** The pipeline's load options: Diffusers' `revision` and component overrides. */
export interface PipelineLoadOptions extends StreamedLoadOptions, Flux2Components {
  /** Not in Diffusers: the `fetch` every file of the checkpoint is read with. */
  fetch?: ResourceReadOptions["fetch"];
}

/** Include GPU memory use during generation, when activations can push it above the load-time peak. */
function phaseLog(context: KernelContext, progress: PipelineProgressCallback | null | undefined): Flux2PhaseLog | null {
  if (!progress) return null;
  return (stage, message, step, total) => progress(stage, step, total, { message, residency: { ...context.memory } });
}
