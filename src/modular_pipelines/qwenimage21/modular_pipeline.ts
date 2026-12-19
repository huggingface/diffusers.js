// Qwen-Image 2.1 with the API of Diffusers' modular pipelines:
//
//   const pipe = await ModularPipeline.from_pretrained("Qwen/Qwen-Image-2.1");
//   pipe.update_components({ guider: new ClassifierFreeGuidance({ guidance_scale: 4 }) });
//   const [image] = await pipe({ prompt, negative_prompt, generator: new Generator().manual_seed(0), output: "images" });

import type { DenoisingOptions } from "../../pipelines/callable.ts";
import { ClassifierFreeGuidance, guidanceScale } from "../../guiders/guiders.ts";
import type { RawImage } from "../../utils/raw-image.ts";
import { StandardModularPipeline } from "../standard-modular-pipeline.ts";
import { QwenImage21Pipeline, isTinyVae, isTurbo, type QwenImage21Components as Components, type QwenImage21PipelineCallOptions } from "../../pipelines/qwenimage21/qwen-image21-pipeline.ts";

type LoadOptions = NonNullable<Parameters<typeof QwenImage21Pipeline.from_pretrained>[1]>;

/** The inputs of QwenImage21AutoBlocks: text to image, or editing `image`. */
export interface QwenImage21ModularCallOptions
  extends Omit<QwenImage21PipelineCallOptions, "true_cfg_scale" | "output_type" | keyof DenoisingOptions<unknown>>, DenoisingOptions<QwenImage21ModularPipeline> {
  /** What to return; this release returns the images. */
  output?: "images";
}

/** Diffusers' `QwenImage21ModularPipeline`. */
export class QwenImage21ModularPipeline extends StandardModularPipeline<
  Components, LoadOptions, QwenImage21Pipeline, [QwenImage21ModularCallOptions], Promise<RawImage[]>, "text_encoder" | "transformer" | "vae"
> {
  #guider: ClassifierFreeGuidance | null;

  protected constructor(path: string, options: LoadOptions, pipe: QwenImage21Pipeline, guider: ClassifierFreeGuidance | null) {
    super(QwenImage21Pipeline, path, options, ["scheduler", "vae"], pipe);
    this.#guider = guider;
  }

  static checkAvailability(...args: Parameters<typeof QwenImage21Pipeline.checkAvailability>) {
    return QwenImage21Pipeline.checkAvailability(...args);
  }

  /** Wrap the loaded pipeline as Turbo when its checkpoint supplies `sample_sigmas`. */
  static async from_pretrained(path: string, options: LoadOptions = {}): Promise<QwenImage21ModularPipeline> {
    const pipe = await QwenImage21Pipeline.from_pretrained(path, options);
    return isTurbo(pipe) ? new QwenImage21TurboModularPipeline(path, options, pipe, null)
      : new QwenImage21ModularPipeline(path, options, pipe, new ClassifierFreeGuidance({ guidance_scale: 1 }));
  }

  /** Diffusers' `update_components`. Once loaded, only the vae, scheduler and guider can be replaced. */
  override update_components(components: Partial<Components> & { guider?: ClassifierFreeGuidance }): void {
    const { guider, ...rest } = components;
    if (guider !== undefined && !this.#guider) throw new Error("QwenImage21TurboModularPipeline samples without guidance: it has no guider");
    if (rest.vae) isTinyVae(rest.vae);
    super.update_components(rest);
    if (guider !== undefined) this.#guider = guider;
  }

  get transformer() { return this.component("transformer"); }
  get text_encoder() { return this.component("text_encoder"); }
  get processor() { return this.component("processor"); }
  get vae() { return this.component("vae"); }
  get scheduler() { return this.component("scheduler"); }
  /** Guidance scale 1 (off) until replaced; null for Turbo. */
  get guider(): ClassifierFreeGuidance | null { return this.#guider; }

  /** Diffusers' LoRA methods, once the components are loaded: see QwenImage21Pipeline. */
  load_lora_weights(...args: Parameters<QwenImage21Pipeline["load_lora_weights"]>): Promise<void> { return this.pipe.load_lora_weights(...args); }
  set_adapters(...args: Parameters<QwenImage21Pipeline["set_adapters"]>): void { this.pipe.set_adapters(...args); }
  get_active_adapters(): string[] { return this.pipe.get_active_adapters(); }
  get_list_adapters(): { transformer: string[] } { return this.pipe.get_list_adapters(); }
  delete_adapters(...args: Parameters<QwenImage21Pipeline["delete_adapters"]>): void { this.pipe.delete_adapters(...args); }
  unload_lora_weights(): void { this.pipe.unload_lora_weights(); }
  disable_lora(): void { this.pipe.disable_lora(); }
  enable_lora(): void { this.pipe.enable_lora(); }

  async _call(options: QwenImage21ModularCallOptions): Promise<RawImage[]> {
    const { images } = await this.pipe({
      ...this.callOptions(options), negative_prompt: options.negative_prompt ?? "", true_cfg_scale: guidanceScale(this.#guider),
    });
    return images;
  }
}

/** Turbo uses the checkpoint's schedule unless `sigmas` overrides it. It has no guider and ignores `negative_prompt`. */
export class QwenImage21TurboModularPipeline extends QwenImage21ModularPipeline {}
