// FLiTo with the API of Diffusers' modular pipelines:
//
//   const pipe = await ModularPipeline.from_pretrained("apple/FLiTo");
//   const [object] = await pipe({ image, generator: new Generator().manual_seed(0), output: "gaussians" });
//
// FLiToPipeline runs the steps: encode the image, generate the latent, decode it to Gaussians.
import type { GaussianSplats } from "../../utils/gaussian-splats.ts";
import { StandardModularPipeline } from "../standard-modular-pipeline.ts";
import { FLiToPipeline, type FLiToComponents as Components, type FLiToPipelineCallOptions } from "../../pipelines/flito/pipeline_flito.ts";

type LoadOptions = NonNullable<Parameters<typeof FLiToPipeline.from_pretrained>[1]>;

export interface FLiToModularCallOptions extends Omit<FLiToPipelineCallOptions, "output_type"> {
  /** What to return; this release returns the Gaussians. */
  output?: "gaussians";
}

/** `FLiToPipeline` as a modular pipeline. */
export class FLiToModularPipeline extends StandardModularPipeline<
  Components, LoadOptions, FLiToPipeline, [FLiToModularCallOptions], Promise<GaussianSplats[]>, "image_encoder" | "transformer" | "vae"
> {
  private constructor(path: string, options: LoadOptions) {
    super(FLiToPipeline, path, options, []);
  }

  static checkAvailability(...args: Parameters<typeof FLiToPipeline.checkAvailability>) {
    return FLiToPipeline.checkAvailability(...args);
  }

  /** Pass component overrides here to skip loading their checkpoint defaults. */
  static async from_pretrained(pretrained_model_name_or_path: string, options: LoadOptions = {}): Promise<FLiToModularPipeline> {
    return new FLiToModularPipeline(pretrained_model_name_or_path, options).initialize();
  }

  get image_encoder() { return this.component("image_encoder"); }
  get patch_encoder() { return this.component("patch_encoder"); }
  get transformer() { return this.component("transformer"); }
  get voxel_decoder() { return this.component("voxel_decoder"); }
  get structure_decoder() { return this.component("structure_decoder"); }
  get gaussian_decoder() { return this.component("gaussian_decoder"); }

  async _call(options: FLiToModularCallOptions): Promise<GaussianSplats[]> {
    const { output: _output, ...call } = options;
    return (await this.pipe({ ...call, output_type: "gaussians" })).gaussians;
  }
}
