import type { KernelGpuTensor } from "@huggingface/kernels";
import type { FlowMatchEulerDiscreteScheduler } from "../schedulers/scheduling_flow_match_euler_discrete.ts";
import type { PipelineProgressCallback } from "./progress.ts";

// Python pipelines run by calling the instance, `pipe(prompt=...)`. A JS class cannot make its
// instances callable directly, so the constructor returns a function whose prototype chain is the
// subclass's: `pipe({ prompt })` runs `_call`, and `pipe instanceof Sub`, its methods, getters and
// `#private` fields all work as on an ordinary instance.

export interface Callable<Args extends unknown[], Result> {
  (...args: Args): Result;
}

export abstract class Callable<Args extends unknown[], Result> {
  constructor() {
    const closure = function (...args: Args): Result {
      return (closure as unknown as Callable<Args, Result>)._invoke(args);
    };
    return Object.setPrototypeOf(closure, new.target.prototype) as Callable<Args, Result>;
  }

  /** What calling the instance does. */
  abstract _call(...args: Args): Result;

  /** Runs `_call`; a base class wraps every call here. */
  protected _invoke(args: Args): Result {
    return this._call(...args);
  }
}

/** `callback_on_step_end`: runs after every denoising step; returning `{ latents }` replaces them. */
export type StepEndCallback<Pipe> = (pipe: Pipe, step: number, timestep: number,
  callback_kwargs: { latents?: Float32Array }) => { latents?: Float32Array } | void | Promise<{ latents?: Float32Array } | void>;

export interface DenoisingOptions<Pipe> {
  /** Runs after each denoising step. Returning latents replaces the current latents. */
  callback_on_step_end?: StepEndCallback<Pipe>;
  /** Request the current latents as a callback input. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  /** Not in Diffusers: called as each stage starts and after each denoising step. */
  progress_callback?: PipelineProgressCallback;
  /** Not in Diffusers: rejects with the signal's reason between stages and denoising steps. */
  signal?: AbortSignal;
}

/** Check JavaScript call options before tokenization or GPU work. */
export function checkDenoisingOptions(options: {
  signal?: AbortSignal; prompt?: string; negative_prompt?: string;
  num_images_per_prompt?: number; num_videos_per_prompt?: number; callback_on_step_end_tensor_inputs?: readonly string[];
  output_type?: string; attention_kwargs?: { scale?: number };
}, { format = "pil", promptRequired = true }: { format?: "pil" | "pt"; promptRequired?: boolean } = {}): void {
  options.signal?.throwIfAborted();
  const { num_images_per_prompt = 1, num_videos_per_prompt = 1, callback_on_step_end_tensor_inputs: inputs = [],
    output_type = format, attention_kwargs, prompt, negative_prompt } = options;
  if ((promptRequired || prompt !== undefined) && typeof prompt !== "string") throw new Error("prompt must be a string");
  if (negative_prompt !== undefined && typeof negative_prompt !== "string") throw new Error("negative_prompt must be a string");
  if (output_type !== format && output_type !== "latent") throw new Error(`output_type must be "${format}" or "latent"`);
  if (attention_kwargs?.scale !== undefined && !Number.isFinite(attention_kwargs.scale)) throw new Error("attention_kwargs.scale must be finite");
  if (num_images_per_prompt !== 1) throw new Error("num_images_per_prompt must be 1");
  if (num_videos_per_prompt !== 1) throw new Error("num_videos_per_prompt must be 1");
  if (!Array.isArray(inputs) || inputs.length > 1 || (inputs.length && inputs[0] !== "latents")) {
    throw new Error('callback_on_step_end_tensor_inputs must be [] or ["latents"]');
  }
}

export async function denoise<Pipe>(pipe: Pipe,
  { callback_on_step_end, callback_on_step_end_tensor_inputs = [], progress_callback, signal }: DenoisingOptions<Pipe>,
  schedule: { readonly timesteps: Float32Array | null; stepCpu(modelOutput: Float32Array, stepIndex: number, sample: Float32Array): Float32Array },
  latents: Float32Array,
  predict: (latents: Float32Array, timestep: number, index: number) => Promise<Float32Array>): Promise<Float32Array> {
  const timesteps = schedule.timesteps!;
  for (const [index, timestep] of timesteps.entries()) {
    signal?.throwIfAborted();
    latents = schedule.stepCpu(await predict(latents, timestep, index), index, latents);
    if (callback_on_step_end) {
      const kwargs = callback_on_step_end_tensor_inputs.length ? { latents } : {};
      const result = await callback_on_step_end(pipe, index, timestep, kwargs);
      signal?.throwIfAborted();
      latents = replacedLatents(result, latents.length) ?? latents;
    }
    progress_callback?.("denoise", index + 1, timesteps.length);
    signal?.throwIfAborted();
  }
  return latents;
}

/** The compiled step updates sample in place. Only a callback asking for latents needs a readback. */
export async function denoiseEuler<Pipe>(pipe: Pipe,
  { callback_on_step_end, callback_on_step_end_tensor_inputs = [], progress_callback, signal }: DenoisingOptions<Pipe>,
  schedule: FlowMatchEulerDiscreteScheduler, sample: Pick<KernelGpuTensor, "size" | "read" | "write">,
  step: (timestep: number, sigmas: Float32Array, index: number) => Promise<void>,
  { deferFinalWrite = false } = {}): Promise<Float32Array | undefined> {
  const timesteps = schedule.timesteps!, sigmas = schedule.sigmas!;
  for (const [index, timestep] of timesteps.entries()) {
    signal?.throwIfAborted();
    await step(timestep, sigmas.subarray(index, index + 2), index);
    let updated: Float32Array | undefined;
    if (callback_on_step_end) {
      const current = callback_on_step_end_tensor_inputs.length ? await sample.read() as Float32Array : undefined;
      const result = await callback_on_step_end(pipe, index, timestep, current ? { latents: current } : {});
      signal?.throwIfAborted();
      // A callback can edit its input in place or return a replacement.
      updated = replacedLatents(result, sample.size) ?? current;
      if (updated && !deferFinalWrite) sample.write(updated);
    }
    progress_callback?.("denoise", index + 1, timesteps.length);
    signal?.throwIfAborted();
    // A pipeline can return the last callback buffer directly or apply it at decode time.
    if (deferFinalWrite && updated) {
      if (index + 1 === timesteps.length) return updated;
      sample.write(updated);
    }
  }
}

function replacedLatents(result: { latents?: Float32Array } | void, length: number): Float32Array | undefined {
  const latents = result?.latents;
  if (latents !== undefined && (!(latents instanceof Float32Array) || latents.length !== length)) {
    throw new Error(`callback_on_step_end must return latents as a Float32Array of length ${length}`);
  }
  return latents;
}
