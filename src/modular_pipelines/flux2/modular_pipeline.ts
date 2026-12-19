// The Bonsai Flux2 Klein checkpoints with the API of Diffusers' modular pipelines:
//
//   const pipe = await ModularPipeline.from_pretrained("prism-ml/bonsai-image-ternary-4B-mlx-2bit");
//   const [image] = await pipe({ prompt, generator: new Generator().manual_seed(0), output: "images" });
//
// Flux2KleinPipeline loads the weights and runs the steps.
import type { StepEndCallback } from "../../pipelines/callable.ts";
import type { RawImage } from "../../utils/raw-image.ts";
import { StandardModularPipeline } from "../standard-modular-pipeline.ts";
import type { Flux2Components } from "../../models/flux2/flux2-components.ts";
import { Flux2KleinPipeline, type Flux2KleinPipelineCallOptions, type Flux2Component, type PipelineLoadOptions } from "../../pipelines/flux2/flux2-klein-pipeline.ts";

type Components = { [Key in keyof Flux2Components]-?: NonNullable<Flux2Components[Key]> };
type LoadOptions = PipelineLoadOptions;

/** The inputs of Flux2KleinAutoBlocks' text-to-image workflow. */
export interface Flux2KleinModularCallOptions
  extends Omit<Flux2KleinPipelineCallOptions, "prompt" | "guidance_scale" | "output_type" | "prompt_embeds" | "release_transformer_before_decode" | "callback_on_step_end"> {
  prompt: string;
  callback_on_step_end?: StepEndCallback<Flux2KleinModularPipeline>;
  /** What to return; this release returns the images. */
  output?: "images";
}

/** Diffusers' `Flux2KleinModularPipeline`, the step-distilled and guidance-free Flux2 Klein, for the
 *  Bonsai checkpoints. Their `model_index.json` does not say `is_distilled`, which Diffusers reads as
 *  the guided Flux2KleinBaseModularPipeline of the base model; they are distilled. */
export class Flux2KleinModularPipeline extends StandardModularPipeline<Components, LoadOptions, Flux2KleinPipeline, [Flux2KleinModularCallOptions], Promise<RawImage[]>, Flux2Component> {
  private constructor(path: string, options: LoadOptions) {
    super(Flux2KleinPipeline, path, options, ["scheduler"]);
  }

  static checkAvailability(...args: Parameters<typeof Flux2KleinPipeline.checkAvailability>) {
    return Flux2KleinPipeline.checkAvailability(...args);
  }

  /** The modular pipeline of a Flux2KleinPipeline checkpoint, including all its weights;
   *  the options are Flux2KleinPipeline's. */
  static async from_pretrained(pretrained_model_name_or_path: string, options: LoadOptions = {}): Promise<Flux2KleinModularPipeline> {
    return new Flux2KleinModularPipeline(pretrained_model_name_or_path, options).initialize();
  }

  get transformer() { return this.component("transformer"); }
  get text_encoder() { return this.component("text_encoder"); }
  get tokenizer() { return this.component("tokenizer"); }
  get vae() { return this.component("vae"); }
  get scheduler() { return this.component("scheduler"); }

  async _call(options: Flux2KleinModularCallOptions): Promise<RawImage[]> {
    return (await this.pipe(this.callOptions(options))).images;
  }
}
