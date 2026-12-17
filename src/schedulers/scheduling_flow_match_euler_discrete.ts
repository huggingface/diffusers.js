// Deterministic flow matching with Euler steps. Supports a fixed shift or a
// sequence-dependent exponential shift, with optional terminal rescaling.
// See diffusers.schedulers.scheduling_flow_match_euler_discrete.

export interface FlowMatchEulerConfig {
  num_train_timesteps: number;
  shift: number;
  use_dynamic_shifting: boolean;
  base_image_seq_len: number;
  max_image_seq_len: number;
  base_shift: number;
  max_shift: number;
  shift_terminal: number | null;
  time_shift_type: string;
  invert_sigmas: boolean;
  stochastic_sampling: boolean;
  use_beta_sigmas: boolean;
  use_exponential_sigmas: boolean;
  use_karras_sigmas: boolean;
}

interface SetTimestepsOptions {
  numInferenceSteps?: number | null;
  mu?: number | null;
  sigmas?: ArrayLike<number> | null;
}

// Empirical mu mapping copied verbatim from diffusers.pipelines.flux2.pipeline_flux2.compute_empirical_mu.
export function computeEmpiricalMu(imageSeqLen: number, numSteps: number): number {
  const a1 = 8.73809524e-5, b1 = 1.89833333;
  const a2 = 0.00016927,    b2 = 0.45666666;
  if (imageSeqLen > 4300) return a2 * imageSeqLen + b2;
  const m200 = a2 * imageSeqLen + b2;
  const m10  = a1 * imageSeqLen + b1;
  const a = (m200 - m10) / 190.0;
  const b = m200 - 200.0 * a;
  return a * numSteps + b;
}

/** Image pipelines sample from 1 down to 1 / steps. The scheduler itself ends at 1 / training steps. */
export function linearSigmas(steps: number, end = 1 / steps): Float32Array {
  if (!Number.isInteger(steps) || steps <= 0) throw new Error("num_inference_steps must be a positive integer");
  const delta = steps === 1 ? 0 : (end - 1) / (steps - 1);
  const sigmas = new Float32Array(steps);
  for (let i = 0; i < steps; ++i) sigmas[i] = 1 + i * delta;
  return sigmas;
}

export function validateImageShift(config: FlowMatchEulerConfig): void {
  if (!(config.max_image_seq_len > config.base_image_seq_len)) throw new Error("max_image_seq_len must exceed base_image_seq_len");
  if (config.use_dynamic_shifting && (!Number.isFinite(config.base_shift) || !Number.isFinite(config.max_shift))) {
    throw new Error("base_shift and max_shift must be finite");
  }
}

/** Diffusers' calculate_shift uses the target image tokens, before any text or reference tokens. */
export function setImageTimesteps(scheduler: FlowMatchEulerDiscreteScheduler, imageSeqLen: number, steps: number,
  sigmas?: readonly number[]): void {
  validateImageShift(scheduler.config);
  const { base_image_seq_len: baseSeq, max_image_seq_len: maxSeq, base_shift: base, max_shift: max } = scheduler.config;
  const mu = base + (imageSeqLen - baseSeq) * (max - base) / (maxSeq - baseSeq);
  scheduler.setTimesteps({ mu, sigmas: sigmas ?? linearSigmas(steps) });
}

export class FlowMatchEulerDiscreteScheduler {
  /** The config this scheduler was built from, as Diffusers' `scheduler.config`. */
  readonly config: Readonly<FlowMatchEulerConfig>;
  sigmas: Float32Array | null = null;
  timesteps: Float32Array | null = null;
  numInferenceSteps: number | null = null;

  constructor(config: Partial<FlowMatchEulerConfig> = {}) {
    const {
      num_train_timesteps = 1000,
      shift = 1.0,
      use_dynamic_shifting = false,
      base_image_seq_len = 256,
      max_image_seq_len = 4096,
      base_shift = 0.5,
      max_shift = 1.15,
      shift_terminal = null,
      time_shift_type = "exponential",
      invert_sigmas = false,
      stochastic_sampling = false,
      use_beta_sigmas = false,
      use_exponential_sigmas = false,
      use_karras_sigmas = false,
    } = config;
    this.config = Object.freeze({
      num_train_timesteps, shift, use_dynamic_shifting, base_image_seq_len, max_image_seq_len, base_shift, max_shift,
      shift_terminal, time_shift_type, invert_sigmas, stochastic_sampling, use_beta_sigmas, use_exponential_sigmas, use_karras_sigmas,
    });
    if (!Number.isInteger(num_train_timesteps) || num_train_timesteps <= 0) throw new Error("num_train_timesteps must be a positive integer");
    if (!use_dynamic_shifting && (!Number.isFinite(shift) || shift <= 0)) throw new Error("shift must be positive and finite");
    if (time_shift_type !== "exponential") {
      throw new Error(`Unsupported time_shift_type: ${time_shift_type}`);
    }
    if (use_beta_sigmas || use_exponential_sigmas || use_karras_sigmas) {
      throw new Error("Alternative sigma schedules not implemented");
    }
    if (shift_terminal !== null && (!Number.isFinite(shift_terminal) || shift_terminal < 0 || shift_terminal >= 1)) {
      throw new Error("shift_terminal must be in [0, 1)");
    }
    if (invert_sigmas) {
      throw new Error("invert_sigmas not implemented");
    }
    if (stochastic_sampling) {
      throw new Error("stochastic_sampling not implemented");
    }
  }

  /** Diffusers' `FlowMatchEulerDiscreteScheduler.from_config(config, **kwargs)`: `overrides`
   *  replace config entries, e.g. `from_config(pipe.scheduler.config, { shift: 3 })`. */
  static from_config(config: Partial<FlowMatchEulerConfig> = {}, overrides: Partial<FlowMatchEulerConfig> = {}): FlowMatchEulerDiscreteScheduler {
    return new FlowMatchEulerDiscreteScheduler({ ...config, ...overrides });
  }

  // Mirrors Diffusers' `set_timesteps(..., mu=...)`.
  setTimesteps({ numInferenceSteps = null, mu = null, sigmas = null }: SetTimestepsOptions): void {
    const { use_dynamic_shifting, shift, shift_terminal, num_train_timesteps: T } = this.config;
    if (use_dynamic_shifting && !Number.isFinite(mu)) {
      throw new Error("A finite mu is required when use_dynamic_shifting=true");
    }

    if (sigmas !== null) {
      numInferenceSteps ??= sigmas.length;
      if (sigmas.length !== numInferenceSteps) {
        throw new Error("sigmas length must match numInferenceSteps");
      }
    }
    if (numInferenceSteps === null || !Number.isInteger(numInferenceSteps) || numInferenceSteps <= 0) {
      throw new Error("numInferenceSteps must be a positive integer");
    }

    // Work on a private copy so shifting never mutates checkpoint or caller-provided sigmas.
    const baseSigmas = sigmas === null ? linearSigmas(numInferenceSteps, 1 / T) : Float32Array.from(sigmas);
    if (use_dynamic_shifting) {
      const e = Math.exp(mu!);
      for (let i = 0; i < numInferenceSteps; ++i) baseSigmas[i] = e / (e + (1 / baseSigmas[i] - 1));
    } else if (shift !== 1) {
      for (let i = 0; i < numInferenceSteps; ++i) {
        const s = baseSigmas[i];
        baseSigmas[i] = (shift * s) / (1 + (shift - 1) * s);
      }
    }

    // Diffusers stretches the shifted schedule so its last *sampled* sigma
    // reaches shift_terminal. Qwen-Image 2.1 uses 0.02; the appended Euler
    // endpoint below remains zero.
    if (shift_terminal !== null && shift_terminal !== 0 && numInferenceSteps > 1) {
      const scale = (1 - baseSigmas[numInferenceSteps - 1]) / (1 - shift_terminal);
      if (!(scale > 0)) throw new Error("shift_terminal cannot stretch this sigma schedule");
      for (let i = 0; i < numInferenceSteps; ++i) baseSigmas[i] = 1 - (1 - baseSigmas[i]) / scale;
    }

    const timesteps = new Float32Array(numInferenceSteps);
    for (let i = 0; i < numInferenceSteps; ++i) {
      timesteps[i] = baseSigmas[i] * T;
      if (!Number.isFinite(timesteps[i])) throw new Error(`Non-finite timestep at index ${i}`);
    }

    this.sigmas = new Float32Array(numInferenceSteps + 1);
    this.sigmas.set(baseSigmas); // The final Euler step ends at sigma zero.
    this.timesteps = timesteps;
    this.numInferenceSteps = numInferenceSteps;
  }

  // Compute the per-step Δσ = σ_{i+1} − σ_i to use as the Euler integration
  // delta. The model output is `pred = transformer.forward(...)`; the update
  // is `prev = sample + dt · pred`.
  stepDelta(stepIndex: number): number {
    if (this.sigmas === null || this.numInferenceSteps === null) throw new Error("setTimesteps not called");
    if (stepIndex < 0 || stepIndex >= this.numInferenceSteps) {
      throw new Error(`stepIndex ${stepIndex} out of range`);
    }
    return this.sigmas[stepIndex + 1] - this.sigmas[stepIndex];
  }

  /** Apply one Euler update to CPU latents. GPU pipelines use the same delta in their graphs. */
  stepCpu(modelOutput: Float32Array, stepIndex: number, sample: Float32Array): Float32Array {
    const dt = this.stepDelta(stepIndex);
    if (modelOutput.length !== sample.length) {
      throw new Error("modelOutput and sample length mismatch");
    }
    const out = new Float32Array(sample.length);
    for (let i = 0; i < sample.length; ++i) {
      out[i] = sample[i] + dt * modelOutput[i];
    }
    return out;
  }
}
