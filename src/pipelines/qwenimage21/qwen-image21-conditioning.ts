// One edit's VAE latents, vision features and reusable prompt states.
import { compileGraph, type KernelContext, type KernelGpuTensor } from "@huggingface/kernels";
import { PrefixCache } from "../../hooks/prefix_cache.ts";
import { pinnedKernel } from "../../kernels/pinned-kernel.ts";
import { qwen3VLMropePositions } from "../../models/text_encoders/qwen3_vl.ts";
import type { QwenImage21VaeEncoder } from "../../models/qwenimage21/qwen-image21-vae-encoder.ts";
import type { QwenImage21VaeConfig } from "../../models/qwenimage21/qwen-image21-vae-config.ts";
import type { QwenImage21VisionConfig, QwenImage21VisionEncoding } from "../../models/qwenimage21/qwen-image21-vision.ts";
import type { QwenImage21VisionEncoder } from "../../models/qwenimage21/qwen-image21-vision-kernels.ts";
import type { QwenImage21TokenizedPrompt } from "./qwen-image21-prompt.ts";
import { prepareQwenImage21ConditionPixels } from "../../models/qwenimage21/qwen-image21-image-kernels.ts";
import { qwenImage21VaePixels, qwenImage21VisionPixels, resizeQwenImage21Rgba,
  type QwenImage21ImageInput } from "../../models/qwenimage21/qwen-image21-image.ts";

type Encoder = Pick<QwenImage21VaeEncoder, "withEncodedLatents">;
type Grid = { height: number; width: number };
type VaeConfig = Pick<QwenImage21VaeConfig, "scale_factor_spatial" | "z_dim" | "latents_mean" | "latents_std">;
export type ConditionImage = QwenImage21ImageInput & { size: Grid };

export interface EncodedPrompt extends QwenImage21TokenizedPrompt {
  states: KernelGpuTensor;
}

export interface ConditionVae {
  model: { config: VaeConfig };
  unitRange: boolean;
  encode(run: (encoder: Encoder) => Promise<void>): Promise<void>;
}

export class QwenImage21Conditions {
  readonly textPrefix = new PrefixCache();
  readonly imagePrefix = new PrefixCache();
  readonly #vision: QwenImage21VisionEncoding[] = [];
  readonly #images: (ConditionImage & { grid: Grid })[];
  readonly #resolution: number;
  readonly #context: KernelContext;
  readonly #packed: KernelGpuTensor;
  #prefixLora?: string;
  #prompts?: EncodedPrompt[];

  constructor(context: KernelContext, images: ConditionImage[], resolution: number, vae: VaeConfig) {
    this.#resolution = resolution;
    const scale = vae.scale_factor_spatial;
    this.#context = context;
    // Snapshot pixels before a progress callback can change them.
    this.#images = images.map(image => ({
      ...image, rgba: image.rgba.slice(), grid: { height: image.size.height / scale, width: image.size.width / scale },
    }));
    const rows = this.#images.reduce((n, { grid }) => n + grid.height * grid.width, 0);
    this.#packed = context.zeros({ dtype: "float32", shape: [rows, vae.z_dim] });
  }

  matches(images: QwenImage21ImageInput[], resolution: number): boolean {
    return resolution === this.#resolution && images.length === this.#images.length
      && images.every((image, i) => sameImage(image, this.#images[i]));
  }

  /** Finish the VAE pass before loading the vision tower so their weights can offload separately. */
  async encode(vae: ConditionVae, config: QwenImage21VisionConfig,
    useVision: (run: (tower: QwenImage21VisionEncoder) => Promise<void>) => Promise<void>): Promise<void> {
    const inputs: (QwenImage21ImageInput | KernelGpuTensor)[] = [];
    const context = this.#context, { z_dim } = vae.model.config;
    try {
      await vae.encode(async encoder => {
        let elementOffset = 0;
        for (const image of this.#images) {
          const { size: { width, height }, grid } = image;
          const destination = this.#packed.view({ elementOffset, shape: [grid.height * grid.width, z_dim] });
          const gpu = await prepareQwenImage21ConditionPixels(context, image, width, height, config, vae.unitRange);
          let pixels: Float32Array | KernelGpuTensor;
          if (gpu) {
            inputs.push(gpu.vision);
            pixels = gpu.vae;
          } else {
            const resized = resizeQwenImage21Rgba(image, width, height);
            inputs.push(resized);
            pixels = qwenImage21VaePixels(resized);
          }
          try {
            await encodeConditionLatents(context, encoder, pixels, width, height, vae.model.config, destination);
          } finally {
            gpu?.vae.destroy();
          }
          elementOffset += destination.size;
        }
      });
      await useVision(async tower => {
        for (const [i, input] of inputs.entries()) {
          const pixels = "rgba" in input ? qwenImage21VisionPixels(input, config.imageMean, config.imageStd) : input;
          const { width, height } = this.#images[i].size;
          this.#vision.push(await tower.encode(pixels, width, height));
        }
      });
    } finally {
      for (const input of inputs) if (!("rgba" in input)) input.destroy();
    }
  }

  get imageTokens() { return this.#vision.map(image => image.tokens); }

  /** The text encoder sees the entire chat template. The transformer drops its system message. */
  textInputs({ inputIds, imageRuns }: QwenImage21TokenizedPrompt, merge: number, offload: boolean) {
    const last = imageRuns.at(-1)!;
    return {
      images: imageRuns.map(({ start }, i) => ({ start, encoding: this.#vision[i] })),
      positions: qwen3VLMropePositions(inputIds.length, imageRuns.map(({ start }, i) => {
        const { gridH, gridW } = this.#vision[i].grid;
        return { start, gridH: gridH / merge, gridW: gridW / merge };
      })),
      prefix: offload ? undefined : { cache: this.textPrefix, rows: last.start + last.tokens },
    };
  }

  transformerInputs({ imageRuns, dropIndex }: EncodedPrompt) {
    return { packed: this.#packed, placements: this.#images.map(({ grid }, i) => ({ ...grid, start: imageRuns[i].start - dropIndex })) };
  }

  /** The images' keys and values, kept for any prompt and output size while the LoRA weights stay the same. */
  prefixFor(lora: string) {
    if (this.#prefixLora !== lora) this.imagePrefix.release();
    this.#prefixLora = lora;
    return this.imagePrefix;
  }

  /** The pipeline owns the final states, so they survive text encoder offload without a copy. */
  lookup(tokens: QwenImage21TokenizedPrompt[]) {
    const saved = this.#prompts;
    if (saved?.length === tokens.length && tokens.every(({ inputIds, dropIndex }, i) =>
      saved[i].dropIndex === dropIndex && saved[i].inputIds.length === inputIds.length
      && inputIds.every((id, row) => id === saved[i].inputIds[row]))) return saved;
    this.remember(undefined);
  }

  remember(prompts: EncodedPrompt[] | undefined) {
    for (const prompt of this.#prompts ?? []) prompt.states.destroy();
    this.#prompts = prompts;
  }

  release(): void {
    for (const image of this.#vision) {
      image.features.destroy();
      for (const buffer of image.deepstack) buffer.destroy();
    }
    this.remember(undefined);
    this.#packed.destroy();
    this.textPrefix.release();
    this.imagePrefix.release();
  }
}

/** Normalize the planar posterior mode, then place its token rows in the picture cache. */
async function encodeConditionLatents(context: KernelContext, encoder: Encoder,
  pixels: Float32Array | KernelGpuTensor, width: number, height: number,
  vae: Pick<QwenImage21VaeConfig, "latents_mean" | "latents_std">, destination: KernelGpuTensor) {
  const [tokens, channels] = destination.shape, shape = [channels, tokens];
  const pack = await pinnedKernel("com.xenova.PackNormalizedLatents");
  const direct = destination.byteOffset % context.device.limits.minStorageBufferOffsetAlignment === 0;
  const graph = await compileGraph({ context, inputs: { mode: { dtype: "float32", shape } } }, (g, { mode }) => {
    const identity = vae.latents_mean.every(v => Object.is(v, 0)) && vae.latents_std.every(v => v === 1);
    const stats = identity ? undefined : {
      shape: [channels, 2], data: Float32Array.from(vae.latents_mean.flatMap((mean, i) => [mean, vae.latents_std[i]])),
    };
    return { packed: g.op(pack, { planarT: mode, statsT: stats }, {
      outputs: direct ? { outT: destination } : undefined,
    }).outT };
  });
  try {
    const consume = (mode: KernelGpuTensor) => {
      const input = context.fromGpuBuffer(mode.buffer, { dtype: "float32", shape, byteOffset: mode.byteOffset });
      graph.run({ mode: input });
      if (!direct) {
        const src = graph.outputs.packed, copy = context.device.createCommandEncoder();
        copy.copyBufferToBuffer(src.buffer, src.byteOffset, destination.buffer, destination.byteOffset, destination.byteLength);
        context.device.queue.submit([copy.finish()]);
      }
    };
    await encoder.withEncodedLatents(pixels, height, width, consume);
  } finally {
    graph.destroy();
  }
}

function sameImage(a: QwenImage21ImageInput, b: QwenImage21ImageInput): boolean {
  if (a.width !== b.width || a.height !== b.height || a.rgba.length !== b.rgba.length) return false;
  for (let i = 0; i < a.rgba.length; ++i) if (a.rgba[i] !== b.rgba[i]) return false;
  return true;
}
