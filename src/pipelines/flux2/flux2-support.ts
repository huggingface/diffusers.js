/**
 * Flux2-Klein device support: can the device allocate every weight buffer the load would? Every
 * kernel has an f32 fallback, so buffer fit is the constraint. The buffers are read from each
 * component's declared weight-spec outputs over the (ranged) safetensors headers: no weight body,
 * no host crunch, no GPU dispatch. Device-dependent, since the loaders pick f16 and subgroup-matrix
 * layouts from `device.features`.
 */

import { allocations, type Weight, type WeightOptions } from "../../loaders/weight-plan.ts";
import { alignTo4, asDataTypeName, elementCount, tensorStorageByteLength } from "../../utils/tensor.ts";
import { Qwen3TextEncoderGpu } from "../../models/flux2/components/qwen3-text-encoder-gpu.ts";
import { Flux2Transformer2DModelGpu } from "../../models/flux2/flux2-transformer-gpu.ts";
import { AutoencoderKLFlux2Gpu } from "../../models/autoencoders/autoencoder_kl_flux2_gpu.ts";
import { AutoencoderKLFlux2 } from "../../models/autoencoders/autoencoder_kl_flux2.ts";
import { Flux2Transformer2DModel, Qwen3ForCausalLM, type ReadJson } from "../../models/flux2/flux2-components.ts";
import { pipelineIoOptions, type PipelineLoadGpuOptions } from "../../models/flux2/pipeline-loader-gpu.ts";
import type { ResourceRoot, ResourceRootIo } from "../../utils/model-io/resource-root-io.ts";
import type { LazySafeTensors } from "../../utils/safetensors/lazy-reader.ts";
import type { DeviceCapabilities } from "../../utils/device.ts";

/** The load's read options, its component overrides, and the components it leaves out: the verdict is
 *  "can THIS load's buffers exist on the device", so a staged generation's two loads each check
 *  their own half instead of reading and planning every header twice. */
type Flux2SupportOptions = Pick<PipelineLoadGpuOptions, "signal" | "force" | "requireRangeRequests" | "fetch" | "cache"
  | "cacheStorage" | "cacheName" | "components">;

/** The verdict: `reason` is the message to show when the device cannot hold the load. */
export interface Flux2SupportResult {
  readonly ok: boolean;
  readonly reason: string | null;
}

/** The device-support verdict for `device` (a GPUAdapter, a GPUDevice, or a description of one), with a
 *  one-line reason. */
export async function flux2CheckSupport(
  modelRoot: ResourceRoot,
  io: ResourceRootIo,
  device: object,
  options: Flux2SupportOptions = {},
): Promise<Flux2SupportResult> {
  const ioOptions = pipelineIoOptions(options);
  // The device the specs are built for, so the loaders' `device.features.has(...)` branches resolve.
  const rt = { device: supportDevice(device) };

  // Availability checks have no upload. Use the same fit check on a metadata-only plan.
  const check = async (root: ResourceRoot, rel: string, plan: (header: LazySafeTensors) => { weightSpecs: Weight[]; release(): void }) => {
    const header = await io.openSafeTensorsResource(root, rel, ioOptions);
    try {
      const weights = plan(header);
      try {
        return flux2BufferFit(weights.weightSpecs, header, rt.device.limits);
      } finally {
        weights.release();
      }
    } finally {
      await header.close();
    }
  };

  const read: ReadJson = (root, rel) => io.readJsonResource(root, rel, ioOptions);
  const given = options.components;
  let reason: string | null = null;
  if (given?.text_encoder !== null) {
    const { config, source } = given?.text_encoder ?? await Qwen3ForCausalLM.read(modelRoot, read);
    reason = await check(source.root, `${Qwen3ForCausalLM.subfolder}/model.safetensors`, () => Qwen3TextEncoderGpu.planWeights(rt, config));
  }

  if (!reason && given?.transformer !== null) {
    const { config, source } = given?.transformer ?? await Flux2Transformer2DModel.read(modelRoot, read);
    reason = await check(source.root, `${Flux2Transformer2DModel.subfolder}/diffusion_pytorch_model.safetensors`, (header) =>
      Flux2Transformer2DModelGpu.planWeights(rt, config, header));
  }

  if (!reason && given?.vae !== null) {
    const { config, source } = given?.vae ?? await AutoencoderKLFlux2.read(modelRoot, read);
    reason = await check(source.root, "vae/diffusion_pytorch_model.safetensors", (header) =>
      AutoencoderKLFlux2Gpu.planWeights(rt, config, header));
  }

  return { ok: !reason, reason };
}

/** Check one component before any upload. Prefer a buffer-size error to a binding-size error. */
export function flux2BufferFit(weights: readonly Weight[], header: WeightOptions["safeTensors"],
  { maxBufferSize, maxStorageBufferBindingSize }: DeviceCapabilities["limits"]): string | null {
  let gap: string | undefined;
  for (const decl of allocations(weights, header)) {
    const name = decl.name ?? "flux2.weight";
    const bytes = alignTo4(tensorStorageByteLength(asDataTypeName(decl.dtype), elementCount(decl.shape)));
    if (!Number.isSafeInteger(bytes)) throw new Error(`support tensor ${name} byte length exceeds safe integer storage`);
    if (bytes > maxBufferSize) {
      gap = `tensor ${name} needs a ${megabytes(bytes)} buffer, over this device's ${megabytes(maxBufferSize)} maxBufferSize`;
      break;
    }
    if (!gap && bytes > maxStorageBufferBindingSize) {
      gap = `tensor ${name} needs a ${megabytes(bytes)} storage binding, over this device's ${megabytes(maxStorageBufferBindingSize)} maxStorageBufferBindingSize`;
    }
  }
  return gap ? `${gap} — it can't run here. Try Chrome or Edge with up-to-date GPU drivers.` : null;
}

function megabytes(bytes: number): string {
  const mb = bytes / (1024 * 1024);
  // One decimal so a just-over-the-limit buffer doesn't read as "256 MB over 256 MB".
  return `${mb.toFixed(mb < 10000 ? 1 : 0)} MB`;
}

/** WebGPU's default limits, for a description that leaves one out. */
const DEFAULT_LIMITS: DeviceCapabilities["limits"] = {
  maxBufferSize: 256 * 1024 * 1024,
  maxStorageBufferBindingSize: 128 * 1024 * 1024,
  minStorageBufferOffsetAlignment: 256,
};

/**
 * The device as the loaders read it: its features, the identity of its adapter (a GPUDevice's
 * `adapterInfo`, a GPUAdapter's `info`; own fields only) and its buffer limits.
 */
function supportDevice(device: object): DeviceCapabilities {
  const { features, adapterInfo, info, limits } = device as { features?: unknown; adapterInfo?: unknown; info?: unknown; limits?: unknown };
  const record = (value: unknown): Record<string, unknown> | undefined =>
    value !== null && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
  const limit = (name: keyof DeviceCapabilities["limits"]): number => {
    const value = record(limits)?.[name];
    return typeof value === "number" && Number.isFinite(value) ? value : DEFAULT_LIMITS[name];
  };
  return {
    features: new Set(featureNames(features)),
    adapterInfo: { ...(record(adapterInfo) ?? record(info)) },
    limits: {
      maxBufferSize: limit("maxBufferSize"),
      maxStorageBufferBindingSize: limit("maxStorageBufferBindingSize"),
      minStorageBufferOffsetAlignment: limit("minStorageBufferOffsetAlignment"),
    },
  };
}

/** Read feature names from arrays, sets and other iterable feature lists. */
function featureNames(features: unknown): string[] {
  if (features === null || features === undefined) return [];
  const values = Array.isArray(features) ? features
    : typeof (features as { [Symbol.iterator]?: unknown })[Symbol.iterator] === "function" ? Array.from(features as Iterable<unknown>)
    : typeof (features as { values?: unknown }).values === "function" ? Array.from((features as { values(): Iterable<unknown> }).values())
    : [];
  return values.filter((value): value is string => typeof value === "string");
}
