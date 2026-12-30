/** Denoiser LoRAs stay unfused. PEFT scales come from adapter metadata and Kohya scales from each layer's alpha. */
import { assertSourceDtype, convertBytes, type SourceDtype } from "../utils/dtypes/float.ts";
import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import type { ReadCounter } from "../utils/io/counted-reads.ts";
import { openPipelineSafe } from "./component-weights.ts";

/** One adapted linear: `y += scale * up(down(x))`. */
interface LoraLayer {
  /** `lora_A`, f32 `[rank, inFeatures]`. */
  readonly down: Float32Array;
  /** `lora_B`, f32 `[outFeatures, rank]`. */
  readonly up: Float32Array;
  readonly rank: number;
  readonly scale: number;
}

/** An adapter's layers, keyed by the denoiser module they adapt (for example
 *  `transformer_blocks.0.attn.to_q`). */
export type LoraAdapter = ReadonlyMap<string, LoraLayer>;

/** Module names of the original checkpoint that Diffusers splits or renames: the end of a name, and the
 *  denoiser linears whose output rows it stacks, in order. */
export type LoraModuleNames = Readonly<Record<string, readonly string[]>>;

/** The denoiser linears a LoRA file's module adapts. */
export function loraTargets(module: string, names: LoraModuleNames): string[] {
  for (const [end, targets] of Object.entries(names)) {
    if (module.endsWith(`.${end}`)) return targets.map((target) => module.slice(0, -end.length) + target);
  }
  return [module];
}

/** One tensor of a LoRA state dict, already widened to f32. */
export interface LoraTensor {
  readonly shape: readonly number[];
  readonly data: Float32Array;
}

const PARTS = [
  [".lora_A.weight", "down", "peft"], [".lora_B.weight", "up", "peft"],
  [".lora.down.weight", "down", "diffusers"], [".lora.up.weight", "up", "diffusers"],
  [".lora_down.weight", "down", "kohya"], [".lora_up.weight", "up", "kohya"],
  [".alpha", "alpha", undefined],
] as const;

interface PeftMetadata {
  readonly alpha?: number;
  readonly rank?: number;
  readonly rsLora: boolean;
  readonly alphaPattern: Readonly<Record<string, number>>;
  readonly rankPattern: Readonly<Record<string, number>>;
}

/** The denoiser half of Diffusers' `lora_adapter_metadata` (a PEFT `LoraConfig`). */
function peftMetadata(metadata: Readonly<Record<string, string>> | null): PeftMetadata | undefined {
  const raw = metadata?.lora_adapter_metadata;
  if (raw === undefined) return undefined;
  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(raw) as Record<string, unknown>;
  } catch {
    throw new Error("LoRA lora_adapter_metadata is not valid JSON");
  }
  const field = (key: string): unknown => parsed[`transformer.${key}`] ?? parsed[key];
  if (field("use_dora") === true) throw new Error("DoRA adapters are not supported");
  const number = (key: string): number | undefined => {
    const value = field(key);
    if (value === undefined || value === null) return undefined;
    if (typeof value !== "number" || !Number.isFinite(value)) throw new Error(`LoRA metadata ${key} must be a number`);
    return value;
  };
  const pattern = (key: string): Record<string, number> => {
    const value = field(key);
    if (value === undefined || value === null) return {};
    if (typeof value !== "object" || Object.values(value).some((v) => typeof v !== "number")) {
      throw new Error(`LoRA metadata ${key} must map module patterns to numbers`);
    }
    return value as Record<string, number>;
  };
  return { alpha: number("lora_alpha"), rank: number("r"), rsLora: field("use_rslora") === true,
    alphaPattern: pattern("alpha_pattern"), rankPattern: pattern("rank_pattern") };
}

/** PEFT matches a pattern key against the end of the module name, at a dot boundary. */
function patternValue(patterns: Readonly<Record<string, number>>, module: string): number | undefined {
  for (const [key, value] of Object.entries(patterns)) {
    if (new RegExp(`(^|\\.)${key}$`).test(module)) return value;
  }
  return undefined;
}

/** Match complete matrix pairs against the denoiser's linear layers. */
export function loraFromStateDict(
  tensors: Iterable<readonly [string, LoraTensor]>,
  metadata: Readonly<Record<string, string>> | null,
  baseShapes: Readonly<Record<string, readonly number[]>>,
  moduleNames: LoraModuleNames = {},
): LoraAdapter {
  const peft = peftMetadata(metadata);
  const byModule = new Map<string, { down?: LoraTensor; up?: LoraTensor; alpha?: LoraTensor; format?: typeof PARTS[number][2] }>();
  for (const [name, tensor] of tensors) {
    // A raw PEFT state dict names its adapter, "default" unless told otherwise.
    const key = name.replace(/\.default\.weight$/, ".weight");
    if (key.includes("dora_scale") || key.includes("lora_magnitude_vector")) throw new Error("DoRA adapters are not supported");
    if (/^(text_encoder|te\d?|lora_te\d?)[._]/.test(key)) {
      throw new Error(`LoRA key ${key} adapts the text encoder; only the denoiser takes adapters`);
    }
    if (key.startsWith("lora_unet_")) throw new Error(`Flattened Kohya LoRA keys (${key}) are not supported; use dotted module names`);
    if (/\.(diff|diff_b|bias)$/.test(key)) {
      throw new Error(`LoRA key ${key} carries a full weight or bias difference, which is not supported`);
    }
    const part = PARTS.find(([suffix]) => key.endsWith(suffix));
    if (!part) throw new Error(`Unrecognized LoRA key ${key}`);
    const [suffix, role, format] = part;
    const module = key.slice(0, -suffix.length).replace(/^(transformer|(?:model\.)?diffusion_model)\./, "");
    const entry = byModule.get(module) ?? {};
    if (entry[role]) throw new Error(`LoRA module ${module} has two ${role} weights`);
    if (role === "alpha" && tensor.data.length !== 1) throw new Error(`LoRA ${key} must be a scalar`);
    if (format && entry.format && format !== entry.format) throw new Error(`LoRA module ${module} has mixed matrix formats`);
    entry.format ??= format;
    entry[role] = tensor;
    byModule.set(module, entry);
  }

  const layers = new Map<string, LoraLayer>();
  for (const [module, { down, up, alpha, format }] of byModule) {
    if (!down || !up) throw new Error(`LoRA module ${module} needs both its down (A) and up (B) weights`);
    const targets = loraTargets(module, moduleNames), bases = targets.map((target) => baseShapes[`${target}.weight`]);
    if (bases.some((base) => base?.length !== 2)) {
      throw new Error(`LoRA module ${module} is not a linear of the denoiser`);
    }
    const inFeatures = bases[0]![1]!, outFeatures = bases.reduce((sum, base) => sum + base![0]!, 0);
    const rank = down.shape[0];
    if (down.shape.length !== 2 || up.shape.length !== 2 || down.shape[1] !== inFeatures
      || up.shape[0] !== outFeatures || up.shape[1] !== rank || rank <= 0) {
      throw new Error(`LoRA module ${module}: down [${down.shape}] and up [${up.shape}] do not adapt a [${outFeatures},${inFeatures}] weight`);
    }
    // Diffusers folds a Kohya alpha into the weights and reads only metadata for PEFT keys.
    let scale = 1;
    if (format === "kohya") {
      if (alpha) scale = alpha.data[0] / rank;
    } else if (peft) {
      const r = patternValue(peft.rankPattern, module) ?? peft.rank ?? rank;
      const a = patternValue(peft.alphaPattern, module) ?? peft.alpha ?? r;
      if (r !== rank) throw new Error(`LoRA module ${module} has rank ${rank}, but its metadata says ${r}`);
      scale = peft.rsLora ? a / Math.sqrt(r) : a / r;
    }
    if (!Number.isFinite(scale)) throw new Error(`LoRA module ${module} has a non-finite scale`);
    let row = 0;
    targets.forEach((target, i) => {
      layers.set(target, { down: down.data, up: up.data.subarray(row * rank, (row += bases[i]![0]!) * rank), rank, scale });
    });
  }
  if (layers.size === 0) throw new Error("LoRA file has no adapter weights");
  return layers;
}

/** A LoRA safetensors file's tensors, widened to f32, and its metadata. */
export async function readLoraStateDict(location: { root: string; file: string }, reads?: ReadCounter):
Promise<{ tensors: Map<string, LoraTensor>; metadata: Readonly<Record<string, string>> | null }> {
  const source = await openPipelineSafe(location.root, location.file, reads);
  try {
    const names = source.names();
    for (const name of names) assertSourceDtype(source.info(name).dtype);
    // One streamed pass, coalesced and several reads at once: an adapter holds a thousand small
    // tensors, and a read apiece is a round trip apiece. A chunk's bytes last only for its callback.
    const read = new Map<string, LoraTensor>();
    await source.streamAll(({ bytes, tensors }) => {
      for (const { name, offset, length } of tensors) {
        const { dtype, shape } = source.info(name);
        const data = convertBytes(dtype as SourceDtype, "float32", bytes.subarray(offset, offset + length)) as Float32Array;
        read.set(name, { shape, data });
      }
    }, { signal: reads?.signal });
    return { tensors: new Map(names.map((name) => [name, read.get(name)!])), metadata: source.metadata };
  } finally {
    await source.close();
  }
}

/** Read a LoRA safetensors file into an adapter for these denoiser weights. */
export async function readLora(
  location: { root: string; file: string },
  baseShapes: Readonly<Record<string, readonly number[]>>,
  moduleNames: LoraModuleNames,
  reads?: ReadCounter,
): Promise<LoraAdapter> {
  const { tensors, metadata } = await readLoraStateDict(location, reads);
  return loraFromStateDict(tensors, metadata, baseShapes, moduleNames);
}

/** One active adapter layer on the device: `y += scale * up(down(x))`. */
export interface LoraGpuLayer {
  /** f32 `[rank, inFeatures]`. */
  readonly down: KernelGpuTensor;
  /** f32 `[outFeatures, rank]`. */
  readonly up: KernelGpuTensor;
  readonly scale: number;
}

/** The active adapters' layers keyed by the module they adapt, applied in order. */
export type LoraGpuLayers = Readonly<Record<string, readonly LoraGpuLayer[]>>;

/** Upload the active adapters' layers, scaled by their weights and `callScale` (Diffusers'
 *  `attention_kwargs["scale"]`). The caller destroys `tensors` once its graphs are done with them. */
export function uploadLora(context: KernelContext, active: readonly { adapter: LoraAdapter; weight: number }[],
  callScale: number): { lora: LoraGpuLayers; tensors: KernelGpuTensor[] } {
  const lora: Record<string, LoraGpuLayer[]> = {};
  const tensors: KernelGpuTensor[] = [];
  try {
    for (const { adapter, weight } of active) {
      for (const [module, layer] of adapter) {
        const down = context.constant({ shape: [layer.rank, layer.down.length / layer.rank], data: layer.down });
        tensors.push(down);
        const up = context.constant({ shape: [layer.up.length / layer.rank, layer.rank], data: layer.up });
        tensors.push(up);
        (lora[module] ??= []).push({ down, up, scale: layer.scale * weight * callScale });
      }
    }
    return { lora, tensors };
  } catch (error) {
    for (const tensor of tensors) tensor.destroy();
    throw error;
  }
}
