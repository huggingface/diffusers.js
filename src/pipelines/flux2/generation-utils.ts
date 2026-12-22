import type { AutoencoderKLFlux2Gpu } from "../../models/autoencoders/autoencoder_kl_flux2_gpu.ts";
import { pinnedKernel } from "../../kernels/pinned-kernel.ts";
import type { Flux2Transformer2DModelGpu } from "../../models/flux2/flux2-transformer-gpu.ts";
import type { KernelGpuTensor } from "@huggingface/kernels";
import { createGpuResourceScope } from "../../utils/gpu-resources.ts";
import { startGpuTimer } from "./gpu-phase-fences.ts";
import { denoiseEuler, type DenoisingOptions } from "../callable.ts";
import type { PipelineStage } from "../progress.ts";
import { type FlowMatchEulerDiscreteScheduler, linearSigmas } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import type { Flux2PackedLatents } from "../../models/flux2/latent-utils.ts";

/** A generation progress event with an optional completed step count. */
export type Flux2PhaseLog = (stage: PipelineStage, message: string, step?: number, total?: number) => void;

interface RunFlux2DenoisingStepsOptions<Pipe> extends Omit<DenoisingOptions<Pipe>, "progress_callback"> {
  pipe: Pipe;
  queueIdle: () => Promise<void>;
  transformer: Pick<Flux2Transformer2DModelGpu, "context" | "projectEncoderHiddenStates" | "forward">;
  scheduler: FlowMatchEulerDiscreteScheduler;
  hsPackedT: KernelGpuTensor;
  encoderHiddenStatesT: KernelGpuTensor;
  latents: Pick<Flux2PackedLatents, "patchH" | "patchW">;
  log?: Flux2PhaseLog | null;
}

interface DecodeFlux2PackedLatentsOptions {
  queueIdle: () => Promise<void>;
  vae: Pick<AutoencoderKLFlux2Gpu, "decodeRgb">;
  hsPackedT: KernelGpuTensor;
  latents: Pick<Flux2PackedLatents, "latentH" | "latentW">;
  log?: Flux2PhaseLog | null;
}

/** Diffusers' FLUX.2 fit between the 10- and 200-step shifts. Long sequences use the latter directly. */
export function computeEmpiricalMu(imageSeqLen: number, numSteps: number): number {
  const m200 = 0.00016927 * imageSeqLen + 0.45666666;
  if (imageSeqLen > 4300) return m200;
  const m10 = 8.73809524e-5 * imageSeqLen + 1.89833333;
  const slope = (m200 - m10) / 190;
  return slope * numSteps + (m200 - 200 * slope);
}

/** FLUX.2 computes mu from the requested step count even with explicit sigmas. */
export function setFlux2Timesteps(scheduler: FlowMatchEulerDiscreteScheduler, imageSeq: number, steps: number,
  sigmas?: readonly number[] | null): void {
  scheduler.setTimesteps({ mu: computeEmpiricalMu(imageSeq, steps), sigmas: sigmas ?? linearSigmas(steps) });
}

export async function runFlux2DenoisingSteps<Pipe>({
  pipe, queueIdle, transformer, scheduler, hsPackedT, encoderHiddenStatesT,
  latents: { patchH, patchW },
  log, signal, ...callbacks
}: RunFlux2DenoisingStepsOptions<Pipe>): Promise<void> {
  const steps = scheduler.numInferenceSteps;
  if (steps === null || scheduler.timesteps === null) throw new Error("scheduler.setTimesteps must be called before denoising");
  const axpy = await pinnedKernel("com.xenova.Axpy");
  const sample = transformer.context.fromGpuBuffer(hsPackedT.buffer, hsPackedT);
  const denoiseScope = createGpuResourceScope();
  try {
    const contextT = await transformer.projectEncoderHiddenStates(encoderHiddenStatesT, { scope: denoiseScope });
    const mark = log && startGpuTimer(queueIdle);
    await denoiseEuler(pipe, callbacks, scheduler, sample, async (timestep, _sigmas, step) => {
      // When cancellation is possible, keep at most one step in flight.
      if (signal) {
        if (step > 0) await queueIdle();
        signal.throwIfAborted();
      }
      const t = timestep / 1000;
      log?.("transformer", `step ${step + 1}/${steps} submitted (t=${t.toFixed(4)})`);
      const predT = await transformer.forward({ hiddenStatesT: hsPackedT, contextT, timestep: t, patchH, patchW });
      const prediction = transformer.context.fromGpuBuffer(predT.buffer, predT);
      await axpy({ xT: sample, yT: prediction }, {
        args: { count: sample.size, alpha: scheduler.stepDelta(step) }, output: "gpu",
      });
      // Report denoising progress only when the GPU has finished this step.
      mark?.(ms => log?.("denoise", `step ${step + 1}/${steps} done — ${ms.toFixed(0)}ms`, step + 1, steps));
    });
  } finally {
    denoiseScope.destroy();
  }
}

export async function decodeFlux2PackedLatentsToRgb({
  queueIdle, vae, hsPackedT, latents: { latentH, latentW }, log,
}: DecodeFlux2PackedLatentsOptions) {
  if (!log) return vae.decodeRgb(hsPackedT, latentH, latentW);
  const mark = startGpuTimer(queueIdle);
  log("vae", "vae decode submitted");
  let readbackStart = 0;
  const decoded = await vae.decodeRgb(hsPackedT, latentH, latentW, () => {
    readbackStart = performance.now();
    mark(ms => {
      // The read waits for the decoder. Count only the copy and map after it finishes.
      readbackStart = performance.now();
      log("vae", `vae decode + to-RGB done — ${ms.toFixed(0)}ms`);
    });
  });
  log("vae", `readback ${(performance.now() - readbackStart).toFixed(0)}ms`);
  return decoded;
}
