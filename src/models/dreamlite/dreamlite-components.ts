import { ComponentBase, type FromPretrainedOptions } from "../../loaders/hub.ts";
import { readComponentFiles, type ComponentWeightFiles } from "../../loaders/component-weights.ts";

interface DreamLiteUNetConfig {
  readonly [key: string]: unknown;
  readonly in_channels: number;
  readonly out_channels: number;
  readonly block_out_channels: readonly number[];
  readonly down_block_types: readonly string[];
  readonly up_block_types: readonly string[];
  readonly layers_per_block: number;
  readonly transformer_layers_per_block: number | readonly number[];
  readonly reverse_transformer_layers_per_block: readonly number[] | null;
  readonly num_mid_layers: number;
  /** The heads per block, under Diffusers' historical name. */
  readonly attention_head_dim: number | readonly number[];
  readonly num_kv_heads: number;
  readonly cross_attention_dim: number;
  readonly encoder_hid_dim: number;
  readonly addition_time_embed_dim: number;
  readonly projection_class_embeddings_input_dim: number;
  readonly norm_num_groups: number;
  readonly norm_eps: number;
  readonly ff_mult: number;
  readonly flip_sin_to_cos: boolean;
  readonly freq_shift: number;
}

/** Resolve block types and per-level options once, keeping the original config intact. */
function unetBlocks(c: DreamLiteUNetConfig) {
  const expected = {
    encoder_hid_dim_type: "text_proj_rms", addition_embed_type: "time", mid_block_type: "UNetMidBlock2DCrossAttn", qk_norm: "rms_norm",
    use_sep_conv: true, use_linear_projection: true, num_attention_heads: null, time_embedding_type: "positional",
    resnet_time_scale_shift: "default", class_embed_type: null, time_cond_proj_dim: null, resnet_out_scale_factor: 1, mid_block_scale_factor: 1,
    dual_cross_attention: false, only_cross_attention: false, center_input_sample: false, attention_type: "default", num_class_embeds: null,
    time_embedding_act_fn: null, timestep_post_act: null,
  };
  for (const [key, value] of Object.entries(expected)) {
    if (key in c && c[key] !== value) throw new Error(`DreamLiteUNetModel: ${key} ${JSON.stringify(c[key])} is not supported`);
  }
  if (c.projection_class_embeddings_input_dim !== 2 * c.addition_time_embed_dim) throw new Error("DreamLiteUNetModel: time_ids must be (width, height)");

  const channels = c.block_out_channels;
  if (!Array.isArray(channels) || !channels.length || channels.some(n => !Number.isInteger(n) || n < 1)) {
    throw new Error("DreamLiteUNetModel: invalid block_out_channels");
  }
  const perLevel = (key: "attention_head_dim" | "transformer_layers_per_block" | "reverse_transformer_layers_per_block"): readonly number[] => {
    const value = c[key];
    const values = typeof value === "number" ? channels.map(() => value) : value;
    if (!Array.isArray(values) || values.length !== channels.length || values.some(n => !Number.isInteger(n) || n < 1)) {
      throw new Error(`DreamLiteUNetModel: expected one positive integer per level for ${key}`);
    }
    return values;
  };
  const heads = perLevel("attention_head_dim"), layers = perLevel("transformer_layers_per_block");
  const reverse = c.reverse_transformer_layers_per_block == null ? layers.toReversed() : perLevel("reverse_transformer_layers_per_block");
  const blocks = (direction: "down" | "up", modes: Record<string, "none" | "cross" | "both">) => {
    const types = c[`${direction}_block_types`];
    if (!Array.isArray(types) || types.length !== channels.length) throw new Error(`DreamLiteUNetModel: expected one ${direction} block per level`);
    return types.map((type, i) => {
      if (typeof type !== "string" || !Object.hasOwn(modes, type)) throw new Error(`DreamLiteUNetModel: unsupported ${direction} block ${type}`);
      const level = direction === "down" ? i : channels.length - 1 - i;
      return { out: channels[level], heads: heads[level], depth: direction === "down" ? layers[i] : reverse[i], attention: modes[type] };
    });
  };
  const down = blocks("down", {
    DownBlock2D: "none", CrossAttnDownBlock2D: "both", CrossAttnDownRemoveSelfAttnBlock2D: "cross",
  });
  const up = blocks("up", {
    UpBlock2D: "none", CrossAttnUpBlock2D: "both", CrossAttnUpRemoveSelfAttnBlock2D: "cross", CrossAttnUpRemoveSelfAttnBlock2DV1: "cross",
  });
  return { down, up };
}

/** Diffusers' `DreamLiteUNetModel`: the denoiser. */
export class DreamLiteUNetModel extends ComponentBase<DreamLiteUNetConfig, ComponentWeightFiles> {
  readonly blocks = unetBlocks(this.config);

  static async from_pretrained(pretrained_model_name_or_path: string, options: FromPretrainedOptions = {}): Promise<DreamLiteUNetModel> {
    const { config, source } = await readComponentFiles<DreamLiteUNetConfig>(
      "DreamLiteUNetModel", pretrained_model_name_or_path, "unet", options, "DreamLiteMobilePipeline");
    return new DreamLiteUNetModel(config, source);
  }
}
