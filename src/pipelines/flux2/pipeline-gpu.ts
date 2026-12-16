// Full GPU pipeline for Flux2-Klein (Bonsai 4B).
// All heavy compute (text encoder, transformer, VAE) runs on WebGPU.

import { createContext, type KernelContext, type KernelGpuTensor } from "@huggingface/kernels";
import { createGpuResourceScope, type GpuResourceScope } from "../../utils/gpu-resources.ts";
import { placement } from "../../loaders/checkpoints.ts";
import { waitForReleases } from "../../loaders/resident-weights.ts";
import { flux2Stage, pipelineIoOptions, type Flux2Stage, type PipelineLoadGpuOptions } from "../../models/flux2/pipeline-loader-gpu.ts";
import { Qwen3TextEncoderGpu } from "../../models/flux2/components/qwen3-text-encoder-gpu.ts";
import { AutoencoderKLFlux2Gpu } from "../../models/autoencoders/autoencoder_kl_flux2_gpu.ts";
import type { Weight, WeightOptions } from "../../loaders/weight-plan.ts";
import { Flux2Transformer2DModelGpu } from "../../models/flux2/flux2-transformer-gpu.ts";
import { AutoencoderKLFlux2 } from "../../models/autoencoders/autoencoder_kl_flux2.ts";
import { Flux2Transformer2DModel, Qwen2Tokenizer, Qwen3ForCausalLM, type ReadJson } from "../../models/flux2/flux2-components.ts";
import { replacedLatents } from "../callable.ts";
import { resolveGenerator } from "../../utils/generator.ts";
import { flux2BufferFit } from "./flux2-support.ts";
import {
  decodeFlux2PackedLatentsToRgb,
  makeFlux2DenoisingScheduler,
  runFlux2DenoisingSteps,
  type Flux2DecodedImage,
  type Flux2PhaseLog,
} from "./generation-utils.ts";
import { makeGpuPhaseFences } from "./gpu-phase-fences.ts";
import { makeFlux2PackedLatents, normalizeFlux2ImageSize } from "../../models/flux2/latent-utils.ts";
import { formatFlux2TokenSummary, prepareFlux2PromptInputIds, type Flux2TokenizerConfig } from "./prompt-utils.ts";
import { makeImageIds, makeTextIds } from "./rope-4d.ts";
import type { Flux2Runtime } from "../../models/flux2/flux2-runtime-policy.ts";
import type { ResourceRoot, ResourceRootIo } from "../../utils/model-io/resource-root-io.ts";
import { FlowMatchEulerDiscreteScheduler, type FlowMatchEulerConfig } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import type {
  Flux2Component, Flux2EncodedPrompt, Flux2GpuPipeline, Flux2KleinPipeline, Flux2KleinPipelineCallOptions, Flux2LoadedComponents,
} from "./flux2-klein-pipeline.ts";
import type { LoadProgressEvent, PipelineProgressCallback } from "../progress.ts";

/** What the pipeline runs on: its own context, that context's device, and the device's queue. */
export interface Flux2PipelineRuntime extends Flux2Runtime {
  /** Resolves when all work submitted so far has completed. */
  queueIdle(): Promise<void>;
}

/** What a pipeline runs on, given the context that is to be its own. */
export function flux2PipelineRuntime(context: KernelContext): Flux2PipelineRuntime {
  const { device } = context;
  return { device, context, queueIdle: async () => { await device.queue.onSubmittedWorkDone(); } };
}

/** The device each tensor `encodePrompt` handed out lives on. */
const promptStates = new WeakMap<object, GPUDevice>();

export class Flux2KleinPipelineGpu implements Flux2GpuPipeline {
  readonly rt: Flux2PipelineRuntime;
  readonly components: Flux2LoadedComponents;
  scheduler: FlowMatchEulerDiscreteScheduler;
  readonly #text?: Flux2Stage<Qwen3TextEncoderGpu>;
  readonly #denoiser?: Flux2Stage<Flux2Transformer2DModelGpu>;
  readonly #decoder?: Flux2Stage<AutoencoderKLFlux2Gpu>;
  readonly #stopLoading: () => void;
  #destroyed = false;
  #offload = false;
  _exclude_from_cpu_offload: readonly Flux2Component[] = [];

  private constructor(rt: Flux2PipelineRuntime, scheduler: FlowMatchEulerDiscreteScheduler, components: Flux2LoadedComponents,
    stopLoading: () => void, text?: Flux2Stage<Qwen3TextEncoderGpu>, denoiser?: Flux2Stage<Flux2Transformer2DModelGpu>,
    decoder?: Flux2Stage<AutoencoderKLFlux2Gpu>) {
    this.rt = rt;
    this.components = components;
    this.scheduler = scheduler;
    this.#stopLoading = stopLoading;
    this.#text = text;
    this.#denoiser = denoiser;
    this.#decoder = decoder;
  }

  get textEncoder() { return this.#text?.current ?? null; }
  get transformer() { return this.#denoiser?.current ?? null; }
  get vae() { return this.#decoder?.current ?? null; }
  get tokenizer() { return this.components.tokenizer?.tokenizer ?? null; }
  get tokenizerConfig(): (Flux2TokenizerConfig & Record<string, unknown>) | null { return this.components.tokenizer?.config ?? null; }
  get chatTemplate() { return this.components.tokenizer?.chat_template ?? null; }

  enable_model_cpu_offload(): void {
    const stages = [this.#text, this.#denoiser, this.#decoder].filter(stage =>
      stage && !this._exclude_from_cpu_offload.includes(stage.name));
    for (const stage of stages) stage?.requireLocal();
    this.#offload = true;
    for (const stage of stages) void stage?.release();
  }

  async #done<T extends { destroy(): void }>(stage?: Flux2Stage<T>, force = false): Promise<void> {
    if (!stage?.current || (!force && (!this.#offload || this._exclude_from_cpu_offload.includes(stage.name)))) return;
    try { await this.rt.queueIdle(); }
    finally { await stage.release(); }
  }

  /** Generate an image, returned as 8-bit RGB, or with `output_type: "latent"` the denoised VAE latents. */
  async generate(options: Flux2KleinPipelineCallOptions, pipe: Flux2KleinPipeline): Promise<Flux2DecodedImage | Float32Array> {
    const scope = createGpuResourceScope();
    try {
      return await this.#generate(options, pipe, scope);
    } finally {
      scope.destroy();
      await this.#done(this.#denoiser);
      await this.#done(this.#decoder);
    }
  }

  async #generate({
    prompt, height = 1024, width = 1024, num_inference_steps = 4, sigmas, generator, latents: inputLatents,
    output_type, progress_callback: progress, callback_on_step_end, callback_on_step_end_tensor_inputs = [],
    prompt_embeds: encoderHiddenStatesT, release_transformer_before_decode, signal,
  }: Flux2KleinPipelineCallOptions, pipe: Flux2KleinPipeline, scope: GpuResourceScope): Promise<Flux2DecodedImage | Float32Array> {
    // Even latent output uses the VAE's normalization statistics.
    if (!this.components.vae) throw new Error("This pipeline was loaded without a VAE");
    const { height: h, width: w } = normalizeFlux2ImageSize(height, width);
    const scheduler = makeFlux2DenoisingScheduler(this.scheduler.config, { height: h, width: w, numInferenceSteps: num_inference_steps, sigmas }, this.scheduler);
    const steps = scheduler.numInferenceSteps!;
    // Diffusers samples random latents DIRECTLY in patched shape, [B, latent_C * 4, h/16, w/16]
    // (no normalization), packed to tokens; given latents take the same shape.
    const latents = makeFlux2PackedLatents({
      generator: resolveGenerator(generator),
      height: h,
      width: w,
      latentChannels: this.components.vae.config.latent_channels,
      latents: inputLatents,
    });
    signal?.throwIfAborted();
    const rt = this.rt;

    const log = phaseLog(rt, progress);
    let hiddenStackT: KernelGpuTensor;
    let textSeq: number;
    let stackDim: number;
    if (encoderHiddenStatesT) {
      const device = promptStates.get(encoderHiddenStatesT);
      if (!device) throw new Error("prompt_embeds must be a GPU tensor from encode_prompt");
      hiddenStackT = encoderHiddenStatesT;
      if (device !== rt.context.device) throw new Error("prompt_embeds belong to a different device");
      if (hiddenStackT.shape.length !== 2) throw new Error("prompt_embeds must have shape [sequence, joint_attention_dim]");
      [textSeq, stackDim] = hiddenStackT.shape;
      log?.("text_encoder", "text encode cache");
    } else {
      ({ hiddenStackT, seq: textSeq, stackDim } = await this.encodePrompt(prompt!, { progress, scope, signal }));
    }

    signal?.throwIfAborted();
    const transformer = await this.#requireTransformer(signal);
    const jointDim = transformer.config.joint_attention_dim;
    if (stackDim !== jointDim) throw new Error(`prompt_embeds has width ${stackDim}; expected joint_attention_dim ${jointDim}`);

    log?.("transformer", "scheduler");
    const hsPackedT = scope.track(rt.context.zeros({ dtype: "float32", shape: latents.shape }));
    hsPackedT.write(latents.values);

    await runFlux2DenoisingSteps({
      rt,
      transformer,
      scheduler,
      hsPackedT,
      encoderHiddenStatesT: hiddenStackT,
      imgIds: makeImageIds(latents.patchH, latents.patchW),
      txtIds: makeTextIds(textSeq),
      latents,
      signal,
      logStep: (step, t) => log?.("transformer", `step ${step + 1}/${steps} submitted (t=${t.toFixed(4)})`),
      // Fence-backed truth: fires when the step's GPU work actually completes, with the wall
      // time the queue spent on it — the submission logs above say nothing about duration.
      onStepDone: log ? (step, stepMs) => log("denoise", `step ${step + 1}/${steps} done — ${stepMs.toFixed(0)}ms`, step + 1, steps) : null,
      // Reading the latents waits for the step's GPU work; a callback that does not ask for
      // them leaves the steps submitted back to back.
      onStepEnd: callback_on_step_end ? async (step, timestep, { latents: sample }) => {
        const kwargs = callback_on_step_end_tensor_inputs.length ? { latents: await sample.read() as Float32Array } : {};
        // Diffusers passes the pipeline itself to the callback, not the GPU pipeline beneath it.
        const replaced = replacedLatents(await callback_on_step_end(pipe, step, timestep, kwargs), latents.values.length);
        if (replaced) sample.write(replaced);
      } : null,
    });

    if (signal) {
      await rt.queueIdle();
      signal.throwIfAborted();
    }
    if (release_transformer_before_decode) this.#transformerReleased = true;
    await this.#done(this.#denoiser, release_transformer_before_decode);
    if (release_transformer_before_decode) log?.("vae", "transformer released");
    const vae = await this.#decoder!.use(signal);
    if (output_type === "latent") return vae.unpackLatents(hsPackedT, latents.latentH, latents.latentW);
    return decodeFlux2PackedLatentsToRgb({ rt, vae, hsPackedT, latents, log });
  }

  #transformerReleased = false;

  async destroy(): Promise<void> {
    if (this.#destroyed) return;
    this.#destroyed = true;
    this.#stopLoading();
    await waitForReleases([this.#text, this.#denoiser, this.#decoder].flatMap(stage => stage ? [stage.close()] : []));
  }

  async encodePrompt(
    prompt: string,
    { progress = null, scope = null, signal }: { signal?: AbortSignal; progress?: PipelineProgressCallback | null; scope?: GpuResourceScope | null } = {},
  ): Promise<Flux2EncodedPrompt> {
    // Wrapped here as well: the staged two-phase load calls encodePrompt directly, and that phase
    // holds the text encoder, the largest component, so its lines need the residency too.
    const log = phaseLog(this.rt, progress);
    if (!this.tokenizer || !this.chatTemplate || !this.tokenizerConfig) {
      throw new Error("This pipeline was loaded without a text encoder: pass prompt_embeds");
    }
    log?.("text_encoder", "tokenize");
    const promptIds = await prepareFlux2PromptInputIds(this.tokenizer, prompt, {
      chatTemplate: this.chatTemplate,
      tokenizerConfig: this.tokenizerConfig,
    });
    log?.("text_encoder", `tokens: ${formatFlux2TokenSummary(promptIds)}`);

    const textEncoder = await this.#text?.use(signal);
    if (!textEncoder) throw new Error("This pipeline was loaded without a text encoder: pass prompt_embeds");
    try {
      // Completion fences bracket the encode enqueue: the leading no-op mark absorbs whatever is
      // still draining (the text encoder's own upload copies), so the second mark's delta is the
      // encode itself — reported when the GPU actually finishes, not at submission.
      const fences = log ? makeGpuPhaseFences(this.rt) : null;
      fences?.mark(() => {});
      log?.("text_encoder", "text encode submitted");
      const encoded = await textEncoder.encode(promptIds.inputIds, {
        scope,
        validTokenCount: promptIds.tokenCount,
      });
      fences?.mark((phaseMs) => log?.("text_encoder", `text encode done — ${phaseMs.toFixed(0)}ms`));
      promptStates.set(encoded.hiddenStackT, this.rt.context.device);
      return encoded;
    } finally {
      await this.#done(this.#text);
    }
  }

  async #requireTransformer(signal?: AbortSignal): Promise<Flux2Transformer2DModelGpu> {
    if (this.#destroyed) throw new Error("Flux2KleinPipeline has been destroyed");
    if (this.#transformerReleased) throw new Error("The transformer was freed by release_transformer_before_decode");
    const transformer = await this.#denoiser?.use(signal);
    if (!transformer) throw new Error("This pipeline was loaded without a transformer");
    return transformer;
  }

  static async fromSnapshot(
    rt: Flux2PipelineRuntime,
    snapshotDir: ResourceRoot,
    options: PipelineLoadGpuOptions = {},
    io: ResourceRootIo,
  ): Promise<Flux2KleinPipelineGpu> {
    const { onProgress = null, components = null } = options;
    // A stream stops when either the caller aborts or the pipeline is disposed.
    const streams = new AbortController();
    const signal = options.signal ? AbortSignal.any([options.signal, streams.signal]) : streams.signal;
    const ioOptions = pipelineIoOptions({ ...options, signal });
    const report = (event: LoadProgressEvent): void => {
      if (!onProgress) return;
      const memory = rt.context.memory;
      onProgress({ ...event, gpuLiveBytes: memory.liveBytes, gpuPeakBytes: memory.peakBytes });
    };
    let supportMs = 0;
    const loader = {
      io, ioOptions, signal, report, cpu: placement(options.device_map) === "cpu",
      checkPlan(weights: readonly Weight[], header: WeightOptions["safeTensors"]) {
        const start = performance.now();
        const reason = flux2BufferFit(weights, header, rt.device.limits);
        supportMs += performance.now() - start;
        if (reason) throw new Error(reason);
      },
    };

    report({ phase: "init" });
    // Only omitted components use the snapshot defaults. An explicit null skips even the config.
    const read: ReadJson = (root, rel) => io.readJsonResource(root, rel, ioOptions);
    const [scheduler, vae, textEncoder, transformer] = await Promise.all([
      components?.scheduler ?? io.readJsonResource<FlowMatchEulerConfig>(snapshotDir, "scheduler/scheduler_config.json", ioOptions)
        .then((config) => FlowMatchEulerDiscreteScheduler.from_config(config)),
      components?.vae === undefined ? AutoencoderKLFlux2.read(snapshotDir, read) : components.vae,
      components?.text_encoder === undefined ? Qwen3ForCausalLM.read(snapshotDir, read) : components.text_encoder,
      components?.transformer === undefined ? Flux2Transformer2DModel.read(snapshotDir, read) : components.transformer,
    ]);
    const loadTokenizer = async (): Promise<Qwen2Tokenizer> => {
      const started = performance.now();
      const tokenizer = components?.tokenizer ?? await Qwen2Tokenizer.read(snapshotDir, io, ioOptions);
      report({ phase: "tokenizer", wallMs: performance.now() - started, ...(components?.tokenizer ? { fromCache: true } : {}) });
      return tokenizer;
    };
    const tokenizerP = textEncoder ? loadTokenizer() : Promise.resolve(components?.tokenizer ?? null);

    const text = textEncoder ? flux2Stage(loader, "text_encoder", textEncoder.source.root, `${Qwen3ForCausalLM.subfolder}/model.safetensors`,
      () => Qwen3TextEncoderGpu.planWeights(rt, textEncoder.config),
      weights => Qwen3TextEncoderGpu.fromMlxSafeTensors({ rt, config: textEncoder.config, ...weights })) : undefined;
    const denoiser = transformer ? flux2Stage(loader, "transformer", transformer.source.root,
      `${Flux2Transformer2DModel.subfolder}/diffusion_pytorch_model.safetensors`,
      header => Flux2Transformer2DModelGpu.planWeights(rt, transformer.config, header),
      weights => Flux2Transformer2DModelGpu.fromMlxSafeTensors({ rt, config: transformer.config, ...weights })) : undefined;
    const decoder = vae ? flux2Stage(loader, "vae", vae.source.root, "vae/diffusion_pytorch_model.safetensors",
      header => AutoencoderKLFlux2Gpu.planWeights(rt, vae.config, header), async weights =>
      AutoencoderKLFlux2Gpu.fromBf16SafeTensors({ rt, context: await createContext({ device: rt.context.device }),
        config: vae.config, ...weights })) : undefined;
    try {
      // Tokenization metadata may load alongside the encoder. Bound large transfers to one component.
      const [tokenizer, encoding] = await Promise.allSettled([
        tokenizerP.catch(error => { streams.abort(error); throw error; }), text?.preload(),
      ]);
      if (tokenizer.status === "rejected") throw tokenizer.reason;
      if (encoding.status === "rejected") throw encoding.reason;
      await denoiser?.preload();
      await decoder?.preload();
      report({ phase: "support-check", wallMs: supportMs });
      signal.throwIfAborted();
      return new Flux2KleinPipelineGpu(rt, scheduler, { transformer, text_encoder: textEncoder, tokenizer: tokenizer.value, vae },
        () => streams.abort(new Error("Flux2KleinPipeline has been disposed")), text, denoiser, decoder);
    } catch (error) {
      streams.abort(error);
      await Promise.allSettled([text?.close(), denoiser?.close(), decoder?.close()]);
      throw error;
    }
  }
}

/**
 * The progress callback as phase lines, each with the bytes held on the device at that moment.
 * An out-of-memory generation on a phone kills the process without
 * throwing, so the last line painted is the only reading anyone gets, and the activations that
 * decide whether a checkpoint fits are allocated after the loader's last event.
 */
function phaseLog(rt: Flux2PipelineRuntime, progress: PipelineProgressCallback | null | undefined): Flux2PhaseLog | null {
  if (!progress) return null;
  return (stage, message, step, total) => progress(stage, step, total, { message, residency: { ...rt.context.memory } });
}
