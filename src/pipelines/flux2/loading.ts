import { createContext, type KernelContext } from "@huggingface/kernels";
import type { ResourceRoot, ResourceRootIo } from "../../utils/model-io/resource-root-io.ts";
import { placement } from "../../loaders/checkpoints.ts";
import { vaeFiles } from "../../loaders/component-weights.ts";
import { waitForReleases } from "../../loaders/resident-weights.ts";
import type { Weight, WeightOptions } from "../../loaders/weight-plan.ts";
import { AutoencoderKLFlux2 } from "../../models/autoencoders/autoencoder_kl_flux2.ts";
import { AutoencoderKLFlux2Gpu } from "../../models/autoencoders/autoencoder_kl_flux2_gpu.ts";
import type { LoadProgressEvent } from "../progress.ts";
import { FlowMatchEulerDiscreteScheduler, type FlowMatchEulerConfig } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import { Qwen3TextEncoderGpu } from "../../models/flux2/components/qwen3-text-encoder-gpu.ts";
import { Flux2Transformer2DModel, Qwen2Tokenizer, Qwen3ForCausalLM, textEncoderFiles, transformerFiles, type ReadJson } from "../../models/flux2/flux2-components.ts";
import type { Flux2Component, PipelineLoadOptions } from "./flux2-klein-pipeline.ts";
import { flux2BufferFit } from "./flux2-support.ts";
import { Flux2Transformer2DModelGpu } from "../../models/flux2/flux2-transformer-gpu.ts";
import { flux2Stage, pipelineIoOptions, type Flux2Stage } from "./stage.ts";

export type LoadedFlux2 = Awaited<ReturnType<typeof loadFlux2>>;

/** Prepare the requested components on a caller-owned context. Closing them leaves that context alive. */
export async function loadFlux2(context: KernelContext, snapshotDir: ResourceRoot, options: PipelineLoadOptions, io: ResourceRootIo) {
  const { device } = context;
  const rt = { device, context, queueIdle: () => device.queue.onSubmittedWorkDone() };
  const { progress_callback, signal: caller } = options;
  // A stream stops when either the caller aborts or the pipeline is disposed.
  const streams = new AbortController();
  const signal = caller ? AbortSignal.any([caller, streams.signal]) : streams.signal;
  const ioOptions = pipelineIoOptions(options.fetch, signal);
  const report = (event: LoadProgressEvent): void => {
    if (!progress_callback) return;
    const memory = context.memory;
    progress_callback({ ...event, gpuLiveBytes: memory.liveBytes, gpuPeakBytes: memory.peakBytes });
  };
  let supportMs = 0;
  const loader = {
    io, ioOptions, signal, report, cpu: placement(options.device_map) === "cpu",
    checkPlan(weights: readonly Weight[], header: WeightOptions["safeTensors"]) {
      const start = performance.now();
      const reason = flux2BufferFit(weights, header, device.limits);
      supportMs += performance.now() - start;
      if (reason) throw new Error(reason);
    },
  };

  report({ phase: "init" });
  // Only omitted components use the snapshot defaults. An explicit null skips even the config.
  const read: ReadJson = (root, rel) => io.readJsonResource(root, rel, ioOptions);
  const [scheduler, vae, textEncoder, transformer] = await Promise.all([
    options.scheduler ?? io.readJsonResource<FlowMatchEulerConfig>(snapshotDir, "scheduler/scheduler_config.json", ioOptions)
      .then((config) => FlowMatchEulerDiscreteScheduler.from_config(config)),
    options.vae === undefined ? AutoencoderKLFlux2.read(snapshotDir, read) : options.vae,
    options.text_encoder === undefined ? Qwen3ForCausalLM.read(snapshotDir, read) : options.text_encoder,
    options.transformer === undefined ? Flux2Transformer2DModel.read(snapshotDir, read) : options.transformer,
  ]);
  async function loadTokenizer() {
    if (!textEncoder) return options.tokenizer ?? null;
    const started = performance.now();
    const tokenizer = options.tokenizer ?? await Qwen2Tokenizer.read(snapshotDir, io, ioOptions);
    report({ phase: "tokenizer", wallMs: performance.now() - started, ...(options.tokenizer ? { fromCache: true } : {}) });
    return tokenizer;
  }

  const text = textEncoder ? flux2Stage(loader, "text_encoder", textEncoder.source.root, textEncoderFiles().weights,
    () => Qwen3TextEncoderGpu.planWeights(rt, textEncoder.config),
    weights => Qwen3TextEncoderGpu.fromMlxSafeTensors({ rt, config: textEncoder.config, ...weights })) : undefined;
  const denoiser = transformer ? flux2Stage(loader, "transformer", transformer.source.root, transformerFiles().weights,
    header => Flux2Transformer2DModelGpu.planWeights(rt, transformer.config, header),
    weights => Flux2Transformer2DModelGpu.fromMlxSafeTensors({ rt, config: transformer.config, ...weights })) : undefined;
  const decoder = vae ? flux2Stage(loader, "vae", vae.source.root, vaeFiles.weights,
    header => AutoencoderKLFlux2Gpu.planWeights(rt, vae.config, header),
    async weights => AutoencoderKLFlux2Gpu.fromBf16SafeTensors({
      rt, context: await createContext({ device }), config: vae.config, ...weights,
    })) : undefined;
  const stages = [text, denoiser, decoder].filter(stage => stage !== undefined);
  let offload = false;
  let closing: Promise<void> | undefined;
  try {
    // Load the tokenizer alongside the encoder, then preload one component at a time.
    const [tokenizer, encoder] = await Promise.allSettled([
      loadTokenizer().catch(error => { streams.abort(error); throw error; }),
      text?.preload(),
    ]);
    if (tokenizer.status === "rejected") throw tokenizer.reason;
    if (encoder.status === "rejected") throw encoder.reason;
    await denoiser?.preload();
    await decoder?.preload();
    report({ phase: "support-check", wallMs: supportMs });
    signal.throwIfAborted();
    return {
      rt, scheduler, text, denoiser, decoder,
      components: { transformer, text_encoder: textEncoder, tokenizer: tokenizer.value, vae },
      excluded: [] as readonly Flux2Component[],
      enableOffload() {
        const selected = stages.filter(stage => !this.excluded.includes(stage.name));
        // Check every local copy before releasing any GPU weights.
        for (const stage of selected) stage.requireLocal();
        offload = true;
        for (const stage of selected) void stage.release();
      },
      async done(stage?: Flux2Stage, force = false) {
        if (!stage?.loaded) return;
        if (!force && (!offload || this.excluded.includes(stage.name))) return;
        try { await rt.queueIdle(); }
        finally { await stage.release(); }
      },
      close() {
        if (!closing) {
          closing = waitForReleases(stages.map(stage => stage.close()));
          streams.abort(new Error("Flux2KleinPipeline has been disposed"));
        }
        return closing;
      },
    };
  } catch (error) {
    streams.abort(error);
    await Promise.allSettled(stages.map(stage => stage.close()));
    throw error;
  }
}
