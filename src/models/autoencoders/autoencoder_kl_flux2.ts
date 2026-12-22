import type { ResourceReadOptions, ResourceRoot } from "../../utils/model-io/resource-root-io.ts";
import { vaeFiles } from "../../loaders/component-weights.ts";
import { ComponentBase, componentReads, readJson, resolveComponentSnapshot, type FromPretrainedOptions } from "../../loaders/hub.ts";

export interface AutoencoderKLFlux2Config {
  latent_channels: number;
  /** FLUX.2's latent batch norm; FLUX.1's autoencoder has none. */
  batch_norm_eps?: number;
  block_out_channels: number[];
  layers_per_block: number;
  norm_num_groups?: number;
  mid_block_add_attention?: boolean;
}

/** Each VAE block except the last downsamples by two. */
export function vaeScaleFactor(config: Pick<AutoencoderKLFlux2Config, "block_out_channels">): number {
  return 2 ** (config.block_out_channels.length - 1);
}

/** The image autoencoder shared by FLUX.2, FLUX.3 and Ideogram 4.6. */
export class AutoencoderKLFlux2 extends ComponentBase<AutoencoderKLFlux2Config,
  { readonly root: ResourceRoot; readonly fetch?: ResourceReadOptions["fetch"] }> {
  static async from_pretrained(pretrained_model_name_or_path: string,
    options: FromPretrainedOptions & { token?: string } = {}): Promise<AutoencoderKLFlux2> {
    const { subfolder = "vae", revision } = options;
    const root = await resolveComponentSnapshot("AutoencoderKLFlux2", pretrained_model_name_or_path, subfolder, "vae", { revision, files: Object.values(vaeFiles) });
    return AutoencoderKLFlux2.read(root, readJson, componentReads(options));
  }

  static async read(root: ResourceRoot, read: typeof readJson, options: ResourceReadOptions = {}): Promise<AutoencoderKLFlux2> {
    const config = await read<AutoencoderKLFlux2Config>(root, vaeFiles.config, options);
    const { norm_num_groups = 32, mid_block_add_attention = true } = config;
    if (norm_num_groups !== 32 || mid_block_add_attention !== true) {
      throw new Error("AutoencoderKLFlux2 requires norm_num_groups=32 and mid_block_add_attention=true");
    }
    return new AutoencoderKLFlux2(config, { root, fetch: options.fetch });
  }
}
