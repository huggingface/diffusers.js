/** Qwen-Image 2.1 text-to-image and image editing, with the API of Diffusers' `QwenImage21Pipeline`. */
import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { pinnedKernel } from "../../kernels/pinned-kernel.ts";
import { uploadWeights } from "../../loaders/upload-weights.ts";
import { roundToBf16 } from "../../utils/math/torch-rng.ts";
import { FlowMatchEulerDiscreteScheduler, setImageTimesteps, validateImageShift } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import { AutoencoderTiny, AutoencoderTinyCoder, tinyDecoderWeights } from "../../models/autoencoders/autoencoder-tiny.ts";
import { checkDenoisingOptions, denoiseEuler, type DenoisingOptions } from "../callable.ts";
import { StreamedPipeline, type StreamedLoadOptions } from "../streamed-pipeline.ts";
import { packTokens, resolveGenerator, type Generator } from "../../utils/generator.ts";
import { RawImage, type ImageLike } from "../../utils/raw-image.ts";
import { AutoencoderKLQwenImage21, QwenImage21Transformer2DModel } from "../../models/qwenimage21/qwen-image21-components.ts";
import { loadComponents, resolvePipeline, readPipelineSnapshot, repoFile, resolveRepo, resolveLora, resolveTextEncoderGguf } from "../../loaders/hub.ts";
import { checkStreamedPipelineAvailability, type PipelineAvailability } from "../availability.ts";
import { GGUFQuantizationConfig } from "../../quantizers/quantization.ts";
import { LoraAdapters } from "../../loaders/lora-adapters.ts";
import { loadGgufEmbeddings } from "../../loaders/embedding-table.ts";
import {
  encodeQwen3VLTextStreamed, loadQwen3VLEmbeddings, loadQwen3VLLayers, qwen3VLVisionWeights,
  Qwen3VLForConditionalGeneration, Qwen3VLProcessor, Qwen3VLTextEncoder,
  type Qwen3VLTextPrompt,
} from "../../models/text_encoders/qwen3_vl.ts";
import { QwenImage21Transformer, type SamplingBuffers } from "../../models/qwenimage21/qwen-image21-transformer.ts";
import { readLora, uploadLora, type LoraAdapter } from "../../loaders/lora-weights.ts";
import { QWEN_IMAGE21_CONDITIONING_WEIGHTS, qwenImage21TransformerWeightShapes } from "../../models/qwenimage21/qwen-image21-transformer-config.ts";
import { QwenImage21VaeDecoder } from "../../models/qwenimage21/qwen-image21-vae.ts";
import { loadVaeKernels, type VaeKernels } from "../../models/autoencoders/vae-layers.ts";
import { QwenImage21VaeEncoder } from "../../models/qwenimage21/qwen-image21-vae-encoder.ts";
import { qwenImage21VaeDecoderWeightShapes, qwenImage21VaeEncoderWeightShapes, type QwenImage21VaeConfig } from "../../models/qwenimage21/qwen-image21-vae-config.ts";
import { qwenImage21ConditionSize } from "../../models/qwenimage21/qwen-image21-image.ts";
import { loadQwenImage21VisionEncoder, qwenImage21VisionConfig, type QwenImage21VisionConfig } from "../../models/qwenimage21/qwen-image21-vision.ts";
import { QwenImage21Conditions, type ConditionImage, type ConditionVae, type EncodedPrompt } from "./qwen-image21-conditioning.ts";
import { tokenizeQwenImage21Prompt } from "./qwen-image21-prompt.ts";
import { readComponentWeights } from "../../loaders/component-weights.ts";
import { qwenImage21GgufMap, qwenTextGgufMap } from "../../models/qwenimage21/qwen-image21-gguf.ts";
import { destroyGgufWeights, loadKernelGgufFile, type GgufWeightMapper, type GgufWeights } from "../../loaders/gguf-weights.ts";
import type { ReadCounter } from "../../utils/io/counted-reads.ts";

/** Stream one text layer per group to bound temporary memory during upload and offload. */
const QWEN_IMAGE21_TEXT_LAYERS_PER_GROUP = 1;

/** The keyword arguments of Diffusers' `QwenImage21Pipeline.__call__` that this pipeline takes. */
export interface QwenImage21PipelineCallOptions extends DenoisingOptions<QwenImage21Pipeline> {
  prompt: string;
  /** Condition image(s) to edit or compose from, referred to as "Picture 1", "Picture 2", ...
   *  in the prompt. A RawImage, ImageData or any 8-bit image with 3 or 4 channels. Not in
   *  Diffusers: repeated edits with the same images, output_resolution and VAE reuse image
   *  encodings. A resident text encoder can also reuse the leading image tokens' keys and values. */
  image?: ImageLike | readonly ImageLike[];
  negative_prompt?: string;
  true_cfg_scale?: number;
  height?: number;
  width?: number;
  /** Ignored when the checkpoint saves `sample_sigmas` (Turbo); pass `sigmas` to override that schedule. */
  num_inference_steps?: number;
  sigmas?: readonly number[];
  num_images_per_prompt?: 1;
  /** `new Generator().manual_seed(0)` reproduces Diffusers with `torch.Generator().manual_seed(0)`;
   *  `new Generator("mps")` reproduces Diffusers' BF16 pipeline seeded on Apple's MPS backend. */
  generator?: Generator;
  /** Packed [latentHeight * latentWidth, latentChannels], matching Diffusers. */
  latents?: Float32Array;
  output_type?: "pil" | "latent";
  /** As in Diffusers, `scale` multiplies every active LoRA adapter for this call. */
  attention_kwargs?: { scale?: number };
  /** Side length of the square whose area condition images are resized to, and which
   *  sets the output size when `height`/`width` are omitted (default 1024). */
  output_resolution?: number;
}

export interface QwenImagePipelineOutput<TImages = RawImage[]> {
  images: TImages;
}

/** How a call's output is typed: latents for `output_type: "latent"`, images otherwise. */
export interface QwenImage21Pipeline {
  (options: QwenImage21PipelineCallOptions & { output_type: "latent" }): Promise<QwenImagePipelineOutput<Float32Array>>;
  (options: QwenImage21PipelineCallOptions & { output_type?: "pil" }): Promise<QwenImagePipelineOutput>;
}

type Autoencoder = AutoencoderKLQwenImage21 | AutoencoderTiny;
type Vision = { config: QwenImage21VisionConfig; imageTokenId: number };

const releaseVae = (vae: VaeKernels) => vae.context.destroy();
const releaseTiny = (coder: AutoencoderTinyCoder) => coder.dispose();

interface ImageVae extends ConditionVae {
  model: Autoencoder;
  preload(): Promise<void>;
  decode(planar: Float32Array | KernelGpuTensor, height: number, width: number): Promise<Uint8Array>;
  prepareDecode?(height: number, width: number): Promise<void>;
  decoder: { done(offload: boolean): void };
}

/** Qwen-Image requires a tiny autoencoder with 16× spatial compression. */
export function isTinyVae(vae: Autoencoder): vae is AutoencoderTiny {
  if (!(vae instanceof AutoencoderTiny)) return false;
  if (vae.config.scale_factor_spatial !== 16) throw new Error("vae must be a 16x AutoencoderTiny such as TAEQI2.1");
  return true;
}

export type QwenImage21Components = Pick<QwenImage21Pipeline, "transformer" | "text_encoder" | "processor" | "vae" | "scheduler">;

// Only Turbo checkpoints supply a sampling schedule.
const savedSchedules = new WeakMap<QwenImage21Pipeline, readonly number[]>();
export function isTurbo(pipe: QwenImage21Pipeline) { return savedSchedules.has(pipe); }

/**
 * Diffusers' `QwenImage21Pipeline`. Load it with `from_pretrained`, then call it:
 *
 *   const pipe = await QwenImage21Pipeline.from_pretrained(snapshot);
 *   const { images } = await pipe({ prompt, generator: new Generator().manual_seed(0) });
 *   await images[0].save("image.png");
 *
 * Weights load in `from_pretrained` and stay resident; see `enable_model_cpu_offload`.
 */
export class QwenImage21Pipeline extends StreamedPipeline<[QwenImage21PipelineCallOptions], Promise<QwenImagePipelineOutput<RawImage[] | Float32Array>>, "text_encoder" | "transformer" | "vae"> {
  readonly transformer: QwenImage21Transformer2DModel;
  readonly text_encoder: Qwen3VLForConditionalGeneration;
  #vae: ImageVae;
  #decoderOnly?: AutoencoderKLQwenImage21;
  readonly processor: Qwen3VLProcessor;
  #scheduler!: FlowMatchEulerDiscreteScheduler;
  /** The text encoder's vision tower, for condition images. */
  readonly #vision?: Vision;
  readonly #lora = new LoraAdapters<LoraAdapter>();
  #adapterRevision = 0;
  // The snapshot's denoiser loads as GGUF-shaped weights with no quantized tensors.
  readonly #transformerContext = this.componentContext("transformer");
  readonly #residentTransformer = this.residentWeights<GgufWeights>("transformer", destroyGgufWeights);
  readonly #text;
  readonly #residentVae = this.residentWeights("vae", releaseVae);
  readonly #residentVaeEncoder = this.residentWeights("vae", releaseVae);
  // A tiny autoencoder (as the VAE, or previewing steps) with its compiled graphs, by file.
  readonly #residentTiny = this.residentWeights("vae", releaseTiny);
  #tinyFile = "";
  // With GGUF language weights, only the vision tower comes from safetensors.
  get #visionFiles() {
    return { ...this.text_encoder.source, select: qwen3VLVisionWeights };
  }

  readonly #residentVision = this.component("text_encoder", (context, reads) =>
    readComponentWeights({ ...this.#visionFiles, reads }, "text_encoder", source =>
      loadQwenImage21VisionEncoder(context, source, this.#vision!.config)), tower => tower.dispose());
  // A call borrows the last edit exclusively. Only the newest call can put it back.
  #pictures?: QwenImage21Conditions;
  #generation = 0;

  private constructor(components: QwenImage21Components, load: StreamedLoadOptions, vision?: Vision) {
    super(load);
    this.resident("text_encoder", { release: () => this.#pictures?.textPrefix.release() });
    this.resident("transformer", { release: () => this.#pictures?.imagePrefix.release() });
    this.processor = components.processor;
    this.transformer = components.transformer;
    this.text_encoder = components.text_encoder;
    this.scheduler = components.scheduler;
    this.#vision = vision;
    this.#text = this.#createTextEncoder();
    this.#vae = this.#configureVae(components.vae);
  }

  /** Assign a 16× tiny autoencoder for faster image encoding and decoding. */
  get vae(): Autoencoder { return this.#vae.model; }
  set vae(vae: Autoencoder) {
    if (vae === this.vae) return;
    const next = this.#configureVae(vae);
    this.#clearPictures();
    this.forget("vae");
    this.#residentTiny.release();
    this.#residentVae.release();
    this.#residentVaeEncoder.release();
    this.#vae = next;
  }

  /** Check checkpoint support and WebGPU availability without fetching weights. */
  static checkAvailability(pretrained_model_name_or_path: string, options: { revision?: string; gguf_file?: string } = {}): Promise<PipelineAvailability> {
    return checkStreamedPipelineAvailability(resolvePipeline(pretrained_model_name_or_path, "QwenImage21Pipeline", options));
  }

  /**
   * Diffusers' `QwenImage21Pipeline.from_pretrained`: a supported repo id, or a Diffusers snapshot
   * by URL. A GGUF repo id loads its denoiser from `gguf_file` (default: the
   * repo's first supported file), its text encoder's language model from a Qwen3-VL-8B GGUF
   * (`text_encoder_gguf_file`, by default the first the registry lists, from unsloth's or Qwen's
   * repo; null reads the base snapshot's own), and every other component from its base snapshot. Components
   * passed in replace the snapshot's, e.g. a GGUF denoiser:
   *
   *   const transformer = await QwenImage21Transformer2DModel.from_single_file(gguf, {
   *     config: snapshot, quantization_config: new GGUFQuantizationConfig() });
   *   const pipe = await QwenImage21Pipeline.from_pretrained(snapshot, { transformer });
   *
   * All weights load in `from_pretrained`. Use `progress_callback` to track loading and `signal` to cancel.
   */
  static async from_pretrained(pretrained_model_name_or_path: string, options: StreamedLoadOptions & Partial<QwenImage21Components> & {
    /** For a GGUF repo id: which supported denoiser file to load. */
    gguf_file?: string;
    /** For a GGUF repo id: which supported Qwen3-VL-8B GGUF the text encoder's language model
     *  reads, or null for the base snapshot's BF16 weights. Not in Diffusers. */
    text_encoder_gguf_file?: string | null;
  } = {}): Promise<QwenImage21Pipeline> {
    const { root, componentOptions, repoRoot, entry, gguf, textEncoderGguf, index, readSchedulerConfig } = await readPipelineSnapshot(
      resolvePipeline(pretrained_model_name_or_path, "QwenImage21Pipeline", options), { tokenizer: false });
    const sampleSigmas = index.sample_sigmas;
    if (sampleSigmas !== undefined && (!Array.isArray(sampleSigmas) || sampleSigmas.length === 0
      || !sampleSigmas.every((sigma) => typeof sigma === "number" && sigma > 0 && sigma <= 1))) {
      throw new Error("model_index.json sample_sigmas must be a non-empty list of sigmas in (0, 1]");
    }
    if (gguf && !options.transformer) {
      options = { ...options, transformer: await QwenImage21Transformer2DModel.from_single_file(await repoFile(repoRoot, gguf),
        { ...componentOptions, config: root, quantization_config: new GGUFQuantizationConfig() }) };
    }
    const textGgufFile = options.text_encoder ? undefined : await resolveTextEncoderGguf(textEncoderGguf);
    const textEncoderOptions = { ...componentOptions, gguf_file: textGgufFile };
    const componentRoot = async (name: "text_encoder" | "vae" | "processor") =>
      entry?.components?.[name] ? resolveRepo(entry.components[name]) : root;
    const components = await loadComponents({
      transformer: options.transformer ?? QwenImage21Transformer2DModel.from_pretrained(root, componentOptions),
      text_encoder: options.text_encoder ?? componentRoot("text_encoder").then(path => Qwen3VLForConditionalGeneration.from_pretrained(path, textEncoderOptions)),
      vae: options.vae ?? componentRoot("vae").then(path => AutoencoderKLQwenImage21.from_pretrained(path, componentOptions)),
      processor: options.processor ?? componentRoot("processor").then(path => Qwen3VLProcessor.from_pretrained(path, componentOptions)),
      scheduler: options.scheduler ?? readSchedulerConfig().then(FlowMatchEulerDiscreteScheduler.from_config),
    }, options.signal);
    const textConfig = components.text_encoder.config;
    const imageProcessor = components.processor.image_processor;
    const vision = textConfig.vision_config && imageProcessor && Number.isInteger(textConfig.image_token_id)
      ? { config: qwenImage21VisionConfig(textConfig.vision_config, imageProcessor.image_mean, imageProcessor.image_std),
        imageTokenId: textConfig.image_token_id as number }
      : undefined;
    if (vision && imageProcessor && (imageProcessor.patch_size !== vision.config.patchSize || imageProcessor.merge_size !== vision.config.spatialMergeSize)) {
      throw new Error("Qwen-Image processor and vision tower disagree on the patch grid");
    }
    const pipe = new QwenImage21Pipeline(components, options, vision);
    if (sampleSigmas) savedSchedules.set(pipe, sampleSigmas);
    return pipe.attach(() => pipe.#preload());
  }

  #createTextEncoder() {
    const { source, config: { text_config: c } } = this.text_encoder;
    const gguf = source.gguf_file, group = QWEN_IMAGE21_TEXT_LAYERS_PER_GROUP;
    const destinations = (context: KernelContext, states: KernelGpuTensor[]) =>
      ({ outputs: states.map(t => context.fromGpuBuffer(t.buffer, t)) });
    if (gguf) {
      const mapWeights: GgufWeightMapper = reader => qwenTextGgufMap(reader, c);
      const encoder = this.textEncoder(async reads => {
        const rows = await loadGgufEmbeddings(gguf, c.vocab_size, c.hidden_size, reads, mapWeights);
        // GGUF replaces the language layers only. Prepare the vision tower from the snapshot.
        if (this.cpuPlacement && this.#vision) await readComponentWeights({ ...this.#visionFiles, reads }, "text_encoder", async () => {});
        return rows;
      }, (context, reads) => loadKernelGgufFile(context, gguf, mapWeights, { reads }), destroyGgufWeights);
      return {
        preload: encoder.preload,
        encode: (prompts: Qwen3VLTextPrompt[], states: KernelGpuTensor[]) => encoder.run(({ dense, quant }, context) =>
          new Qwen3VLTextEncoder(context, c, dense, quant).encodeResident(prompts, group, destinations(context, states))),
      };
    }
    const encoder = this.streamedTextEncoder();
    return {
      preload: () => encoder.preload(
        reads => loadQwen3VLEmbeddings({ ...source, reads }, c, { vision: !!this.#vision }),
        (context, layers, reads) => loadQwen3VLLayers(context, { ...source, reads }, c, layers, group)),
      encode: (prompts: Qwen3VLTextPrompt[], states: KernelGpuTensor[]) => encoder.run((context, layers, reads) =>
        encodeQwen3VLTextStreamed(context, { ...source, reads }, c, prompts, group, destinations(context, states), layers)),
    };
  }

  async #preload(): Promise<void> {
    await this.#text.preload();
    if (this.#vision) await this.#residentVision.preload(this.#visionFiles);
    if (this.cpuPlacement) {
      const { source, config } = this.transformer;
      const shapes = qwenImage21TransformerWeightShapes(config);
      await this.prepare("transformer", "gguf" in source
        ? { ...source, selectGguf: gguf => [...qwenImage21GgufMap(gguf, shapes).keys()] }
        : { ...source, select: () => Object.keys(shapes) });
    } else {
      const context = await this.#transformerContext.use();
      await this.#residentTransformer.use(() => this.#loadTransformer(context));
    }
    await this.#vae.preload();
  }

  /** Assign `FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, {...})` to
   *  change the schedule, e.g. `{ use_dynamic_shifting: false, shift: 1, shift_terminal: null }`
   *  to sample explicit `sigmas` exactly as given. */
  get scheduler(): FlowMatchEulerDiscreteScheduler { return this.#scheduler; }
  set scheduler(scheduler: FlowMatchEulerDiscreteScheduler) {
    validateImageShift(scheduler.config);
    this.#scheduler = scheduler;
  }

  /** The denoiser's dense and quantized weights, from the snapshot or its GGUF. */
  #loadTransformer(context: KernelContext): Promise<GgufWeights> {
    const { source, config } = this.transformer;
    const shapes = qwenImage21TransformerWeightShapes(config);
    return this.stream("transformer", async (reads) => "gguf" in source
      ? loadKernelGgufFile(context, source.gguf, reader => qwenImage21GgufMap(reader, shapes), { reads })
      : { dense: await readComponentWeights({ ...source, reads }, "transformer",
        weights => uploadWeights(context, weights, shapes)), quant: {} }, destroyGgufWeights);
  }

  /**
   * Pass a supported Hub repo ID, a `.safetensors` URL, or a
   * snapshot URL holding `weight_name`, by default `pytorch_lora_weights.safetensors`. The
   * adapter is named `adapter_name`, by default `default_<n>`, and becomes the only active
   * adapter, at weight 1. Adapters stay unfused: the denoiser adds each adapted projection's
   * low-rank update in f32.
   */
  async load_lora_weights(path: string, options: { weight_name?: string; adapter_name?: string; revision?: string } = {}): Promise<void> {
    await this.#lora.load(options.adapter_name, async () => {
      const location = await resolveLora(path, "QwenImage21Pipeline", options);
      return this.stream("lora", (reads) => readLora(location, qwenImage21TransformerWeightShapes(this.transformer.config), reads));
    });
    // A reloaded adapter can reuse the old name even while an edit is running.
    ++this.#adapterRevision;
  }

  /** Diffusers' `set_adapters`: activate these adapters, each at its weight (default 1). */
  set_adapters(adapterNames: string | readonly string[], adapterWeights?: number | readonly number[]): void {
    this.#lora.set(adapterNames, adapterWeights);
  }

  /** Diffusers' `get_active_adapters`. */
  get_active_adapters(): string[] { return this.#lora.activeEntries.map(({ name }) => name); }

  /** Diffusers' `get_list_adapters`: loaded adapters per component. */
  get_list_adapters(): { transformer: string[] } { return { transformer: this.#lora.allNames }; }

  /** Diffusers' `delete_adapters`. */
  delete_adapters(adapterNames: string | readonly string[]): void { this.#lora.delete(adapterNames); }

  /** Diffusers' `unload_lora_weights`: drop every adapter. */
  unload_lora_weights(): void { this.#lora.unload(); }

  /** Diffusers' `disable_lora` / `enable_lora`: bypass the adapters without unloading them. */
  disable_lora(): void { this.#lora.enabled = false; }
  enable_lora(): void { this.#lora.enabled = true; }

  #configureVae(model: Autoencoder): ImageVae {
    if (isTinyVae(model)) {
      const use = () => this.#useTiny(model);
      return {
        model, unitRange: true, decoder: this.#residentTiny,
        preload: async () => {
          if (this.cpuPlacement) await this.prepare("vae", { ...model.source, select: this.#vision ? undefined : tinyDecoderWeights });
          else await use();
        },
        encode: async run => {
          try { await run(await use()); } finally { this.#residentTiny.done(); }
        },
        prepareDecode: async (h, w) => (await use()).prepareDecode(h, w, "decodeRgba8"),
        decode: async (pixels, h, w) => (await use()).decodeRgba8(pixels, h, w),
      };
    }

    const { config, source } = model;
    const decoderShapes = () => qwenImage21VaeDecoderWeightShapes(config);
    const encoderShapes = () => qwenImage21VaeEncoderWeightShapes(config);
    // A decoder-only snapshot can still generate images. A partial encoder must fail validation.
    const hasEncoder = (names: readonly string[]) => {
      if (!this.#vision) return false;
      if (names.some(name => name.startsWith("encoder."))) return true;
      this.#decoderOnly = model;
      return false;
    };
    const load = (shapes: ReturnType<typeof decoderShapes>) => this.stream("vae", reads =>
      readComponentWeights({ ...source, reads }, "vae", async weights => loadVaeKernels(await this.newContext(), weights, shapes)), releaseVae);
    return {
      model, unitRange: false, decoder: this.#residentVae,
      preload: () => this.cpuPlacement
        ? this.prepare("vae", { ...source, select: names => Object.keys({ ...decoderShapes(), ...(hasEncoder(names) ? encoderShapes() : {}) }) })
        : this.stream("vae", reads => readComponentWeights({ ...source, reads }, "vae", async weights => {
          if (hasEncoder(weights.names())) {
            await this.#residentVaeEncoder.use(async () => loadVaeKernels(await this.newContext(), weights, encoderShapes()));
          }
          await this.#residentVae.use(async () => loadVaeKernels(await this.newContext(), weights, decoderShapes()));
        })),
      encode: async run => {
        try {
          const kernels = await this.#residentVaeEncoder.use(() => load(encoderShapes()));
          await run(new QwenImage21VaeEncoder(kernels, config));
        } finally { this.#residentVaeEncoder.done(); }
      },
      decode: async (pixels, h, w) => {
        const kernels = await this.#residentVae.use(() => load(decoderShapes()));
        return new QwenImage21VaeDecoder(kernels, config, h, w).decodeRgba8(pixels);
      },
    };
  }

  /** A preview can use the same file as the full VAE while loading only its decoder. */
  #useTiny(vae: AutoencoderTiny): Promise<AutoencoderTinyCoder> {
    const decodeOnly = vae !== this.vae || !this.#vision;
    const file = `${decodeOnly ? "decoder" : "full"}:${vae.source.root}/${vae.source.file}`;
    if (file !== this.#tinyFile) {
      this.#residentTiny.release();
      this.#tinyFile = file;
    }
    return this.#residentTiny.use(async () => {
      // A preview VAE explicitly supplied to decode_latents is outside the pipeline checkpoint.
      const load = async (reads?: ReadCounter) => AutoencoderTinyCoder.load(await this.newContext(), vae, reads, decodeOnly);
      return vae === this.vae ? this.stream("vae", load, releaseTiny) : load();
    });
  }

  #clearPictures() {
    ++this.#generation;
    this.#pictures?.release();
    this.#pictures = undefined;
  }

  override dispose(): Promise<void> {
    this.#clearPictures();
    return super.dispose();
  }

  #prepareInputs(options: QwenImage21PipelineCallOptions) {
    const { image = [], true_cfg_scale = 1, output_resolution = 1024, num_inference_steps = 40, sigmas, latents: inputLatents } = options;
    options.signal?.throwIfAborted();
    checkDenoisingOptions(options);
    const c = this.transformer.config, vae = this.vae.config;
    const divisor = vae.scale_factor_spatial * 2;
    if (!Number.isInteger(output_resolution) || output_resolution < divisor) {
      throw new Error(`output_resolution must be an integer of at least ${divisor}`);
    }
    const inputs: readonly ImageLike[] = Array.isArray(image) ? image : [image as ImageLike];
    const images = inputs.map(input => {
      const { data, width, height } = RawImage.from(input).rgba();
      const size = qwenImage21ConditionSize(input, output_resolution, divisor);
      return { width, height, size, rgba: new Uint8Array(data.buffer, data.byteOffset, data.length) };
    });
    if (images.length && !this.#vision) throw new Error("This snapshot's text encoder has no vision tower for condition images");
    if (images.length && this.vae === this.#decoderOnly) throw new Error("This snapshot has a decoder-only VAE and cannot encode condition images");
    // Diffusers uses the last condition image's aspect ratio for the default output.
    const fitted = images.at(-1)?.size;
    const height = options.height ?? fitted?.height ?? output_resolution, width = options.width ?? fitted?.width ?? output_resolution;
    if (!Number.isInteger(height) || !Number.isInteger(width) || height < divisor || width < divisor) {
      throw new Error(`height and width must be integers of at least ${divisor}`);
    }
    if (c.in_channels !== vae.z_dim || c.out_channels !== vae.z_dim || vae.out_channels !== 4) {
      throw new Error("Qwen-Image transformer/VAE channel configuration mismatch");
    }
    if (!Number.isFinite(true_cfg_scale)) throw new Error("true_cfg_scale must be finite");
    const latentH = Math.floor(height / divisor) * 2, latentW = Math.floor(width / divisor) * 2;
    const tokens = latentH * latentW, count = tokens * c.in_channels;
    if (inputLatents && inputLatents.length !== count) throw new Error(`latents must hold ${tokens} x ${c.in_channels} values`);
    // As in Diffusers, the call sets its schedule on `pipe.scheduler`, where a step callback reads it.
    const schedule = this.#scheduler;
    setImageTimesteps(schedule, tokens, num_inference_steps, sigmas ?? savedSchedules.get(this));
    let latents: Float32Array;
    if (inputLatents) latents = Float32Array.from(inputLatents);
    else {
      // Diffusers draws the noise in the pipeline dtype, so its BF16 pipeline rounds the MPS draw.
      const generator = resolveGenerator(options.generator), noise = generator.randn(count);
      latents = packTokens(generator.device === "mps" ? roundToBf16(noise) : noise, c.in_channels, tokens);
    }
    const loraScale = options.attention_kwargs?.scale ?? 1;
    return { images, resolution: output_resolution, latentH, latentW, tokens, schedule, latents, vae: this.#vae, loraScale };
  }

  async #encodeConditions(options: QwenImage21PipelineCallOptions, images: ConditionImage[], resolution: number) {
    const cached = this.#pictures;
    this.#pictures = undefined;
    if (cached?.matches(images, resolution)) return cached;
    cached?.release();
    if (!images.length) return;
    const vae = this.#vae;
    const edit = new QwenImage21Conditions(this.context, images, resolution, vae.model.config);
    try {
      this.stage(options, "vae_encoder");
      await edit.encode(vae, this.#vision!.config, run => {
        this.stage(options, "vision_encoder");
        return this.#residentVision.run(run);
      });
      return edit;
    } catch (error) {
      edit.release();
      throw error;
    }
  }

  async #encodePrompt(options: QwenImage21PipelineCallOptions, edit?: QwenImage21Conditions) {
    this.stage(options, "text_encoder");
    const { prompt, negative_prompt, true_cfg_scale = 1 } = options;
    const texts = true_cfg_scale > 1 && negative_prompt !== undefined ? [prompt, negative_prompt] : [prompt];
    const slots = edit && { imageTokens: edit.imageTokens, imageTokenId: this.#vision!.imageTokenId };
    const tokens = await Promise.all(texts.map(text => tokenizeQwenImage21Prompt(this.processor.tokenizer, text, slots)));
    const cached = edit?.lookup(tokens);
    if (cached) return cached;
    const rows = await this.embeddings!(tokens.map(t => t.inputIds), this.loadSignal);
    const prompts: EncodedPrompt[] = [];
    try {
      const inputs = tokens.map((token, i) => {
        const shape = [token.inputIds.length - token.dropIndex, this.text_encoder.config.text_config.hidden_size];
        prompts.push({ ...token, states: this.context.zeros({ dtype: "float32", shape }) });
        return { ...token, embeddings: rows[i], ...edit?.textInputs(token, this.#vision!.config.spatialMergeSize, this.offloads("text_encoder")) };
      });
      await this.#text.encode(inputs, prompts.map(p => p.states));
      edit?.remember(prompts);
      return prompts;
    } catch (error) {
      for (const prompt of prompts) prompt.states.destroy();
      throw error;
    }
  }

  async #denoise(options: QwenImage21PipelineCallOptions, context: KernelContext, sample: KernelGpuTensor,
    { latentH, latentW, schedule, vae, loraScale }: {
      latentH: number; latentW: number; schedule: FlowMatchEulerDiscreteScheduler; vae: ImageVae; loraScale: number;
    }, [positive, negative]: EncodedPrompt[], edit?: QwenImage21Conditions) {
    const { dense, quant } = await this.#residentTransformer.use(() => this.#loadTransformer(context));
    let uploaded: ReturnType<typeof uploadLora> | undefined;
    let prediction: KernelGpuTensor | undefined;
    const models: QwenImage21Transformer[] = [];
    try {
      uploaded = uploadLora(context, this.#lora.active, loraScale);
      const { lora } = uploaded;
      const imagePrefix = edit?.prefixFor(JSON.stringify([
        positive.states.shape[0], latentH, latentW, this.#lora.enabled, this.#lora.activeEntries, loraScale, this.#adapterRevision,
      ]));
      const create = (prompt: EncodedPrompt, sampling: SamplingBuffers) => new QwenImage21Transformer(
        context, this.transformer.config, dense, context.fromGpuBuffer(prompt.states.buffer, prompt.states), latentH, latentW,
        { quant, lora, imagePrefix, images: edit?.transformerInputs(prompt), sampling });
      if (negative) {
        prediction = context.zeros(sample);
        const scale = new Uint32Array(new Float64Array([options.true_cfg_scale!]).buffer);
        models.push(create(positive, { mode: "conditional", sample, prediction }));
        models.push(create(negative, { mode: "guided", sample, prediction, scale }));
      } else {
        models.push(create(positive, { mode: "unguided", sample }));
      }

      const timesteps = schedule.timesteps!, offload = this.offloads("transformer");
      for (const model of models) await model.prepareTimesteps(timesteps);
      // These projections are only needed to prepare timestep conditioning.
      if (offload && !("gguf" in this.transformer.source)) {
        for (const name of QWEN_IMAGE21_CONDITIONING_WEIGHTS) {
          dense[name]?.destroy();
          delete dense[name];
        }
      }
      // Overlap compilation with the first and last steps when both graphs fit on the device.
      const warmDecode = !offload && !this.offloads("vae") && options.output_type !== "latent"
        ? vae.prepareDecode?.bind(vae, latentH, latentW) : undefined;
      const [positiveModel, guidedModel] = models;
      return await denoiseEuler(this, options, schedule, sample, async (t, sigmas, step) => {
        const prepareNext = !offload && step === 0 && timesteps.length > 1;
        const prepareDecode = step === timesteps.length - 1 ? warmDecode : undefined;
        // Only the branch that advances the sample needs to prepare the next graph.
        if (guidedModel) await positiveModel.step(t, sigmas);
        await (guidedModel ?? positiveModel).step(t, sigmas, prepareDecode, prepareNext);
      }, { deferFinalWrite: true });
    } finally {
      for (const model of models) model.dispose();
      prediction?.destroy();
      for (const tensor of uploaded?.tensors ?? []) tensor.destroy();
      if (this.offloads("transformer")) await this.#residentTransformer.release();
    }
  }

  async _call({ ...options }: QwenImage21PipelineCallOptions): Promise<QwenImagePipelineOutput<RawImage[] | Float32Array>> {
    const inputs = this.#prepareInputs(options);
    const { latentH, latentW, tokens, latents, vae } = inputs;
    const generation = ++this.#generation;
    const edit = await this.#encodeConditions(options, inputs.images, inputs.resolution);
    let sample: KernelGpuTensor | undefined, planar: KernelGpuTensor | undefined;
    try {
      let prompts: EncodedPrompt[] = [];
      let final: Float32Array | undefined;
      try {
        prompts = await this.#encodePrompt(options, edit);
        this.stage(options, "transformer");
        const context = await this.#transformerContext.use();
        sample = context.zeros({ dtype: "float32", shape: [tokens, this.transformer.config.in_channels] });
        sample.write(latents);
        final = await this.#denoise(options, context, sample, inputs, prompts, edit);
        if (generation === this.#generation) this.#pictures = edit;
      } finally {
        if (!edit) for (const prompt of prompts) prompt.states.destroy();
        if (edit !== this.#pictures) edit?.release();
      }

      if (options.output_type === "latent") return { images: final ?? await sample.read() as Float32Array };
      this.stage(options, "vae");
      if (final) sample.write(final);
      planar = await unpackResidentLatents(sample, vae.model.config);
      return { images: [await this.#decode(vae, planar, latentH, latentW, this.offloads("vae"))] };
    } finally {
      planar?.destroy();
      sample?.destroy();
    }
  }

  /**
   * Not in Diffusers (whose older pipelines had a `decode_latents`): packed latents, as
   * `callback_on_step_end` or `output_type: "latent"` gives them, as an image of `height` x
   * `width`. `vae` (default the pipeline's) may be an `AutoencoderTiny` to preview each step while
   * the VAE makes the final image. The decoder stays on the GPU (a tiny one with its graphs
   * compiled, until another is passed) even under offload, so a preview costs only its decode:
   *
   *   const tiny = await AutoencoderTiny.from_pretrained("madebyollin/taeqi2_1");
   *   await pipe({ prompt, height, width, callback_on_step_end_tensor_inputs: ["latents"],
   *     callback_on_step_end: async (pipe, step, t, { latents }) => {
   *       show(await pipe.decode_latents(latents!, { height, width, vae: tiny })); } });
   */
  async decode_latents(latents: Float32Array, { height, width, vae }: {
    height: number; width: number; vae?: AutoencoderTiny;
  }): Promise<RawImage> {
    const decoder = vae && vae !== this.vae ? this.#configureVae(vae) : this.#vae;
    const c = decoder.model.config, scale = c.scale_factor_spatial, latentH = height / scale, latentW = width / scale;
    const tokens = latentH * latentW;
    if (!Number.isInteger(latentH) || !Number.isInteger(latentW) || latents.length !== tokens * c.z_dim) {
      throw new Error(`latents must hold (height / ${scale}) x (width / ${scale}) x ${c.z_dim} values`);
    }
    return this.#decode(decoder, unpackAndDenormalize(latents, c, tokens), latentH, latentW, false);
  }

  async #decode(vae: ImageVae, planar: Float32Array | KernelGpuTensor, h: number, w: number, offload: boolean) {
    const scale = vae.model.config.scale_factor_spatial;
    try {
      return new RawImage(await vae.decode(planar, h, w), w * scale, h * scale, 4);
    } finally {
      vae.decoder.done(offload);
    }
  }
}

async function unpackResidentLatents(sample: KernelGpuTensor, c: Pick<QwenImage21VaeConfig, "z_dim" | "latents_mean" | "latents_std">) {
  const { z_dim: channels, latents_mean: means, latents_std: scales } = c;
  if (means.length !== channels || scales.length !== channels) throw new Error("Invalid VAE latent statistics");
  const unpack = await pinnedKernel("com.xenova.UnpackAffineLatents");
  // Preserve checkpoint JSON numbers as binary64, including the low bits of each coefficient.
  if (scales.every(x => x === 1) && means.every(x => Object.is(x, 0))) {
    return (await unpack({ packedT: sample }, { output: "gpu" })).outT;
  }
  const pairs = new Float64Array(2 * channels);
  for (let ch = 0; ch < channels; ++ch) {
    pairs[2 * ch] = scales[ch];
    pairs[2 * ch + 1] = means[ch];
  }
  const affineT = { data: new Uint32Array(pairs.buffer), shape: [channels, 4] };
  return (await unpack({ packedT: sample, affineT }, { output: "gpu" })).outT;
}

function unpackAndDenormalize(values: Float32Array, c: Pick<QwenImage21VaeConfig, "z_dim" | "latents_mean" | "latents_std">, tokens: number): Float32Array {
  if (c.latents_mean.length !== c.z_dim || c.latents_std.length !== c.z_dim) throw new Error("Invalid VAE latent statistics");
  const out = new Float32Array(values.length);
  for (let i = 0; i < tokens; ++i) for (let channel = 0; channel < c.z_dim; ++channel) {
    out[channel * tokens + i] = values[i * c.z_dim + channel] * c.latents_std[channel] + c.latents_mean[channel];
  }
  return out;
}
