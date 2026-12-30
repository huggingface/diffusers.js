// Ideogram 4.6 dev with the API of Diffusers' modular pipelines:
//
//   const pipe = await ModularPipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev-nf4");
//   const [image] = await pipe({ prompt, height: 1024, width: 1024, generator: new Generator().manual_seed(0), output: "images" });
//
// Diffusers runs Ideogram46AutoBlocks; Ideogram46Pipeline runs the same steps, for text to image and for edits.
import type { ImageLike, RawImage } from "../../utils/raw-image.ts";
import { StandardModularPipeline, type ModularOptions } from "../standard-modular-pipeline.ts";
import {
  Ideogram46Pipeline, type Ideogram46Components as Components, type Ideogram46PipelineCallOptions,
  DEFAULT_SIZE, PATCH_SIZE,
} from "../../pipelines/ideogram4_6/pipeline_ideogram4_6.ts";

type LoadOptions = NonNullable<Parameters<typeof Ideogram46Pipeline.from_pretrained>[1]>;

/** The inputs of Ideogram46AutoBlocks. The blocks run one pass per step (there is no guider), and always snap an edit back. */
export type Ideogram46ModularCallOptions = ModularOptions<Ideogram46ModularPipeline,
  Omit<Ideogram46PipelineCallOptions, "guidance_scale" | "negative_prompt" | "snapback" | "reference_images"> & {
    /** The reference images, or one list of them per prompt: see `Ideogram46PipelineCallOptions`. */
    reference_images?: readonly ImageLike[] | readonly (readonly ImageLike[])[];
  }>;

/** Diffusers' `Ideogram46ModularPipeline`. */
export class Ideogram46ModularPipeline extends StandardModularPipeline<
  Components, LoadOptions, Ideogram46Pipeline, [Ideogram46ModularCallOptions], Promise<RawImage[]>, "text_encoder" | "transformer" | "vae"
> {
  private constructor(path: string, options: LoadOptions) {
    super(Ideogram46Pipeline, path, options, ["scheduler"]);
  }

  static checkAvailability(...args: Parameters<typeof Ideogram46Pipeline.checkAvailability>) {
    return Ideogram46Pipeline.checkAvailability(...args);
  }

  /** Pass component overrides here to skip loading their checkpoint defaults. */
  static async from_pretrained(pretrained_model_name_or_path: string, options: LoadOptions = {}): Promise<Ideogram46ModularPipeline> {
    return new Ideogram46ModularPipeline(pretrained_model_name_or_path, options).initialize();
  }

  get transformer() { return this.component("transformer"); }
  get text_encoder() { return this.component("text_encoder"); }
  get tokenizer() { return this.loaded?.tokenizer ?? null; }
  get vae() { return this.component("vae"); }
  get scheduler() { return this.component("scheduler"); }
  /** The VAE downsamples by 8 and the transformer patchifies its latents 2x2; an image is 2048x2048 by default. */
  get vae_scale_factor(): number {
    const vae = this.vae;
    return vae ? 2 ** (vae.config.block_out_channels.length - 1) : 8;
  }
  get patch_size(): number { return PATCH_SIZE; }
  get default_height(): number { return DEFAULT_SIZE; }
  get default_width(): number { return DEFAULT_SIZE; }

  /** Diffusers' LoRA methods, once the components are loaded: see Ideogram46Pipeline. */
  load_lora_weights(...args: Parameters<Ideogram46Pipeline["load_lora_weights"]>): Promise<void> { return this.pipe.load_lora_weights(...args); }
  set_adapters(...args: Parameters<Ideogram46Pipeline["set_adapters"]>): void { this.pipe.set_adapters(...args); }
  get_active_adapters(): string[] { return this.pipe.get_active_adapters(); }
  get_list_adapters(): { transformer: string[] } { return this.pipe.get_list_adapters(); }
  delete_adapters(...args: Parameters<Ideogram46Pipeline["delete_adapters"]>): void { this.pipe.delete_adapters(...args); }
  unload_lora_weights(): void { this.pipe.unload_lora_weights(); }
  disable_lora(): void { this.pipe.disable_lora(); }
  enable_lora(): void { this.pipe.enable_lora(); }

  async _call(options: Ideogram46ModularCallOptions): Promise<RawImage[]> {
    const { reference_images: images, ...call } = this.callOptions(options);
    const reference_images = images && (Array.isArray(images[0]) ? images : [images]) as readonly (readonly ImageLike[])[];
    return (await this.pipe({ ...call, reference_images })).images;
  }
}
