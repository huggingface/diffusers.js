// FLUX.2 components can be loaded separately and reused across pipelines.
import { Template } from "@huggingface/jinja";
import { Tokenizer } from "@huggingface/tokenizers";
import { getPipelineIo } from "../../pipelines/pipeline-runtime.ts";
import { pipelineIoOptions } from "../../pipelines/flux2/stage.ts";
import { ComponentBase, readJson, resolveComponentSnapshot, type FromPretrainedOptions } from "../../loaders/hub.ts";
import type { FlowMatchEulerDiscreteScheduler } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import type { ResourceReadOptions, ResourceRoot, ResourceRootIo } from "../../utils/model-io/resource-root-io.ts";
import type { Qwen3TextEncoderConfig } from "./components/qwen3-text-encoder-gpu.ts";
import type { AutoencoderKLFlux2 } from "../autoencoders/autoencoder_kl_flux2.ts";
import type { FromMlxSafeTensorsOptions } from "./flux2-transformer-gpu.ts";

/** Reads a JSON file of a snapshot; the pipeline's loader passes its own IO. */
export type ReadJson = <T>(root: ResourceRoot, rel: string) => Promise<T>;

interface Qwen2TokenizerConfig extends Record<string, unknown> {
  pad_token: string;
  chat_template?: string;
}

/** Reuse the parsed vocabulary and chat template when reloading the text encoder. */
export class Qwen2Tokenizer {
  private static readonly subfolder = "tokenizer";
  // Only snapshots without an embedded chat template need chat_template.jinja.
  static readonly files = ["tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"] as const;

  readonly tokenizer: Tokenizer;
  readonly config: Qwen2TokenizerConfig;
  readonly chat_template: Template;

  private constructor(tokenizer: Tokenizer, config: Qwen2TokenizerConfig, chat_template: Template) {
    this.tokenizer = tokenizer;
    this.config = config;
    this.chat_template = chat_template;
  }

  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = Qwen2Tokenizer.subfolder, revision, fetch }: FromPretrainedOptions & Pick<ResourceReadOptions, "fetch"> = {}): Promise<Qwen2Tokenizer> {
    const root = await resolveComponentSnapshot("Qwen2Tokenizer", pretrained_model_name_or_path, subfolder,
      Qwen2Tokenizer.subfolder, { revision, pipeline: "Flux2KleinPipeline", files: Qwen2Tokenizer.files });
    return Qwen2Tokenizer.read(root, getPipelineIo(), pipelineIoOptions(fetch));
  }

  static async read(root: ResourceRoot, io: ResourceRootIo, options: ResourceReadOptions): Promise<Qwen2Tokenizer> {
    const [tokenizerFile, configFile] = Qwen2Tokenizer.files;
    const [json, config] = await Promise.all([
      io.readJsonResource<object>(root, tokenizerFile, options),
      io.readJsonResource<Qwen2TokenizerConfig>(root, configFile, options),
    ]);
    const tokenizer = new Tokenizer(json, config);
    const template = config.chat_template ?? await io.readTextResourceOptional(root, "tokenizer/chat_template.jinja", options);
    if (!template) throw new Error("The tokenizer has no chat template: neither tokenizer_config.json nor tokenizer/chat_template.jinja holds one");
    return new Qwen2Tokenizer(tokenizer, config, new Template(template));
  }
}

export function transformerFiles() {
  const { subfolder } = Flux2Transformer2DModel;
  return {
    config: `${subfolder}/config.json`,
    quantization: `${subfolder}/quantization_config.json`,
    weights: `${subfolder}/diffusion_pytorch_model.safetensors`,
  };
}

/** `Flux2Transformer2DModel`: the denoiser, MLX-packed. */
export class Flux2Transformer2DModel extends ComponentBase<FromMlxSafeTensorsOptions["config"], { readonly root: ResourceRoot }> {
  static readonly subfolder = "transformer-packed-mflux";

  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = Flux2Transformer2DModel.subfolder, revision }: FromPretrainedOptions = {}): Promise<Flux2Transformer2DModel> {
    return Flux2Transformer2DModel.read(await resolveComponentSnapshot("Flux2Transformer2DModel", pretrained_model_name_or_path, subfolder,
      Flux2Transformer2DModel.subfolder, { revision, pipeline: "Flux2KleinPipeline", files: Object.values(transformerFiles()) }), readJson);
  }

  static async read(root: ResourceRoot, read: ReadJson): Promise<Flux2Transformer2DModel> {
    const files = transformerFiles();
    const [config, quantization_config] = await Promise.all([
      read<FromMlxSafeTensorsOptions["config"]>(root, files.config),
      read<FromMlxSafeTensorsOptions["config"]["quantization_config"]>(root, files.quantization),
    ]);
    return new Flux2Transformer2DModel({ ...config, quantization_config }, { root });
  }
}

export function textEncoderFiles() {
  const { subfolder } = Qwen3ForCausalLM;
  return {
    config: `${subfolder}/config.json`,
    weights: `${subfolder}/model.safetensors`,
  };
}

/** transformers' `Qwen3ForCausalLM`: the text encoder, 4-bit MLX-quantized. */
export class Qwen3ForCausalLM extends ComponentBase<Qwen3TextEncoderConfig, { readonly root: ResourceRoot }> {
  static readonly subfolder = "text_encoder-mlx-4bit";

  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = Qwen3ForCausalLM.subfolder, revision }: FromPretrainedOptions = {}): Promise<Qwen3ForCausalLM> {
    return Qwen3ForCausalLM.read(await resolveComponentSnapshot("Qwen3ForCausalLM", pretrained_model_name_or_path, subfolder,
      Qwen3ForCausalLM.subfolder, { revision, pipeline: "Flux2KleinPipeline", files: Object.values(textEncoderFiles()) }), readJson);
  }

  static async read(root: ResourceRoot, read: ReadJson): Promise<Qwen3ForCausalLM> {
    return new Qwen3ForCausalLM(await read(root, textEncoderFiles().config), { root });
  }
}

/** Components `Flux2KleinPipeline.from_pretrained` loads from elsewhere than the snapshot, or,
 *  given as null, does not load. */
export interface Flux2Components {
  readonly transformer?: Flux2Transformer2DModel | null;
  readonly text_encoder?: Qwen3ForCausalLM | null;
  readonly tokenizer?: Qwen2Tokenizer;
  readonly vae?: AutoencoderKLFlux2 | null;
  readonly scheduler?: FlowMatchEulerDiscreteScheduler;
}
