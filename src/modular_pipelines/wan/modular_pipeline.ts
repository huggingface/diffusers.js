// Wan 2.1 text to video with the API of Diffusers' modular pipelines:
//
//   const pipe = await ModularPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", { dtype: "float16" });
//   const [frames] = await pipe({ prompt, negative_prompt, generator: new Generator().manual_seed(0), output: "videos" });
//
// WanPipeline runs the steps.
import type { DenoisingOptions } from "../../pipelines/callable.ts";
import { ClassifierFreeGuidance, guidanceScale } from "../../guiders/guiders.ts";
import { LoraAdapters } from "../../loaders/lora-adapters.ts";
import type { RawImage } from "../../utils/raw-image.ts";
import type { ComputeDtype } from "../../quantizers/quantization.ts";
import { StandardModularPipeline } from "../standard-modular-pipeline.ts";
import { wanDtype } from "../../models/wan/wan-components.ts";
import type { WanLoraAdapter } from "../../pipelines/wan/wan-lora.ts";
import { WanPipeline, wanAdapters, type WanComponents as Components, type WanPipelineCallOptions } from "../../pipelines/wan/wan-pipeline.ts";

type LoadOptions = NonNullable<Parameters<typeof WanPipeline.from_pretrained>[1]>;

/** The inputs of WanBlocks. */
export interface WanModularCallOptions
  extends Omit<WanPipelineCallOptions, "guidance_scale" | "output_type" | keyof DenoisingOptions<unknown>>, DenoisingOptions<WanModularPipeline> {
  /** What to return; this release returns the videos, each as its frames. */
  output?: "videos";
}

/** Diffusers' `WanModularPipeline`. */
export class WanModularPipeline extends StandardModularPipeline<
  Components, LoadOptions, WanPipeline, [WanModularCallOptions], Promise<RawImage[][]>, "text_encoder" | "transformer" | "vae"
> {
  #guider = new ClassifierFreeGuidance({ guidance_scale: 5 });
  readonly #adapters;

  private constructor(path: string, { transformer, ...options }: LoadOptions) {
    const adapters = new LoraAdapters<WanLoraAdapter>();
    const load = { ...options, [wanAdapters]: adapters };
    super(WanPipeline, path, load, ["scheduler"]);
    this.#adapters = adapters;
    if (transformer) super.update_components({ transformer });
  }

  static checkAvailability(...args: Parameters<typeof WanPipeline.checkAvailability>) {
    return WanPipeline.checkAvailability(...args);
  }

  /** Resolve the WanPipeline checkpoint. Load all components before returning.
   *  Pass `dtype` here to choose the denoiser precision on the initial load. */
  static async from_pretrained(pretrained_model_name_or_path: string, options: LoadOptions = {}): Promise<WanModularPipeline> {
    return new WanModularPipeline(pretrained_model_name_or_path, options).initialize();
  }

  /** Changing the denoiser precision reloads the pipeline while keeping its LoRAs. */
  override async load_components({ dtype }: { dtype?: ComputeDtype } = {}): Promise<void> {
    const precision = dtype && wanDtype(dtype, this.supplied("transformer"));
    if (precision && this.loaded && this.loaded.transformer.dtype !== precision) await super.dispose();
    await this.load(dtype && { dtype });
  }

  override dispose() {
    this.#adapters.unload();
    return super.dispose();
  }

  /** Diffusers' `update_components`. Once loaded, only the scheduler and guider can be replaced. */
  override update_components(components: Partial<Components> & { guider?: ClassifierFreeGuidance }): void {
    const { guider, ...rest } = components;
    super.update_components(rest);
    if (guider) this.#guider = guider;
  }

  get transformer() { return this.component("transformer"); }
  get text_encoder() { return this.component("text_encoder"); }
  get tokenizer() { return this.loaded?.tokenizer ?? null; }
  get vae() { return this.component("vae"); }
  get scheduler() { return this.component("scheduler"); }
  /** Guidance scale 5 until replaced. */
  get guider(): ClassifierFreeGuidance { return this.#guider; }

  /** Diffusers' LoRA methods, once the components are loaded: see WanPipeline. */
  load_lora_weights(...args: Parameters<WanPipeline["load_lora_weights"]>): Promise<void> { return this.pipe.load_lora_weights(...args); }
  set_adapters(...args: Parameters<WanPipeline["set_adapters"]>): void { this.pipe.set_adapters(...args); }
  unload_lora_weights(): void { this.pipe.unload_lora_weights(); }

  async _call(options: WanModularCallOptions): Promise<RawImage[][]> {
    return (await this.pipe({ ...this.callOptions(options), guidance_scale: guidanceScale(this.#guider) })).frames;
  }
}
