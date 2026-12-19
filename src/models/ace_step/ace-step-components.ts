import { ComponentBase, type FromPretrainedOptions } from "../../loaders/hub.ts";
import { readComponentFiles, type ComponentWeightFiles } from "../../loaders/component-weights.ts";
import { qwen3TextConfig, type Qwen3TextConfig } from "./qwen3-text-encoder.ts";
import type { AceStepConditionEncoderConfig } from "./ace-step-condition-encoder.ts";
import type { AceStepTransformerConfig } from "./ace-step-transformer.ts";
import type { AutoencoderOobleckConfig } from "./autoencoder-oobleck.ts";

/** `AceStepTransformer1DModel`: the denoiser. */
export class AceStepTransformer1DModel extends ComponentBase<AceStepTransformerConfig, ComponentWeightFiles> {
  static async from_pretrained(pretrained_model_name_or_path: string, options: FromPretrainedOptions = {}): Promise<AceStepTransformer1DModel> {
    const { config, source } = await readComponentFiles<AceStepTransformerConfig>(
      "AceStepTransformer1DModel", pretrained_model_name_or_path, "transformer", options, "AceStepPipeline");
    return new AceStepTransformer1DModel(config, source);
  }
}

/** `AceStepConditionEncoder`: what the denoiser cross-attends to, from the prompt, lyrics and timbre. */
export class AceStepConditionEncoder extends ComponentBase<AceStepConditionEncoderConfig, ComponentWeightFiles> {
  static async from_pretrained(pretrained_model_name_or_path: string, options: FromPretrainedOptions = {}): Promise<AceStepConditionEncoder> {
    const { config, source } = await readComponentFiles<AceStepConditionEncoderConfig>(
      "AceStepConditionEncoder", pretrained_model_name_or_path, "condition_encoder", options, "AceStepPipeline");
    return new AceStepConditionEncoder(config, source);
  }
}

/** transformers' `Qwen3Model`: the text encoder. */
export class Qwen3Model extends ComponentBase<Qwen3TextConfig, ComponentWeightFiles> {
  static async from_pretrained(pretrained_model_name_or_path: string, options: FromPretrainedOptions = {}): Promise<Qwen3Model> {
    const { config, source } = await readComponentFiles<Qwen3TextConfig>(
      "Qwen3Model", pretrained_model_name_or_path, "text_encoder", options, "AceStepPipeline");
    return new Qwen3Model(qwen3TextConfig(config), source);
  }
}

/** `AutoencoderOobleck`: the audio autoencoder; this release decodes only. */
export class AutoencoderOobleck extends ComponentBase<AutoencoderOobleckConfig, ComponentWeightFiles> {
  static async from_pretrained(pretrained_model_name_or_path: string, options: FromPretrainedOptions = {}): Promise<AutoencoderOobleck> {
    const { config, source } = await readComponentFiles<AutoencoderOobleckConfig>(
      "AutoencoderOobleck", pretrained_model_name_or_path, "vae", options, "AceStepPipeline");
    return new AutoencoderOobleck(config, source);
  }
}
