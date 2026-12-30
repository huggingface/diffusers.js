// The progress the pipelines report, the same for every pipeline. Neither callback is in
// Diffusers: `from_pretrained`'s `progress_callback` (named as in transformers.js) receives
// LoadProgressEvents, and a call's `progress_callback` receives stages.

/** What the GPU was holding when an event was emitted, when the device counts it. */
export interface GpuResidency {
  readonly liveBytes: number;
  readonly peakBytes: number;
}

/**
 * A weight-loading event. A component's weights report `"open"` as they start streaming,
 * `"download"` as their bytes arrive, and `"loaded"` once locally available. All pipelines prepare weights in
 * `from_pretrained`. Offloaded or replaced components can report progress again.
 * Bonsai also reports `"init"`, tensor counts (`"download"` with `processed`), and
 * setup steps (`"support-check"`, `"tokenizer"`). Byte counts include cached reads.
 * `total` is the size of files opened so far, including any unused tensors.
 */
export interface LoadProgressEvent {
  phase: "init" | "open" | "download" | "loaded" | "support-check" | "tokenizer";
  /** `text_encoder`, `transformer` or `vae` (and ACE-Step's `condition_encoder`, DreamLite's `unet`, FLiTo's `image_encoder`); `lora` for `load_lora_weights`. */
  component?: string;
  /** Bytes read so far. */
  loaded?: number;
  /** Total bytes or tensors, when the source knows it. */
  total?: number | null;
  /** Whether those bytes came from a cache rather than the network. */
  fromCache?: boolean;
  /** Tensors materialized so far. */
  processed?: number;
  /** The tensor being materialized. */
  name?: string;
  /** GPU bytes the runtime has allocated, and their high-water mark, when it counts them. */
  gpuLiveBytes?: number;
  gpuPeakBytes?: number;
  /** `"loaded"`: wall time of the component's weight stream; `"support-check"` and
   *  `"tokenizer"`: how long that setup step took. */
  wallMs?: number;
  /** `"loaded"`: of that wall, the time spent unpacking and uploading rather than waiting for bytes. */
  hostMs?: number;
}

export type PipelineStage = "vae_encoder" | "vision_encoder" | "text_encoder" | "image_encoder" | "condition_encoder" | "transformer" | "unet" | "denoise" | "vae";

/**
 * A call's `progress_callback`: called as each stage starts, and after each denoising step as
 * `("denoise", step, total)`. A pipeline may call it again within a stage with `detail`: Bonsai
 * reports each phase, timed when the GPU finishes it, with what the GPU was holding.
 */
export type PipelineProgressCallback = (stage: PipelineStage, step?: number, total?: number,
  detail?: { readonly message: string; readonly residency?: GpuResidency }) => void;
