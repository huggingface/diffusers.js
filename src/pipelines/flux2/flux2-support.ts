/** Check the same buffer plans as a FLUX.2 load using only the checkpoint headers. */
import { vaeFiles } from "../../loaders/component-weights.ts";
import { allocations, type Weight, type WeightOptions } from "../../loaders/weight-plan.ts";
import { alignTo4, asDataTypeName, elementCount, tensorStorageByteLength } from "../../utils/tensor.ts";
import { Qwen3TextEncoderGpu } from "../../models/flux2/components/qwen3-text-encoder-gpu.ts";
import { Flux2Transformer2DModelGpu } from "../../models/flux2/flux2-transformer-gpu.ts";
import { AutoencoderKLFlux2Gpu } from "../../models/autoencoders/autoencoder_kl_flux2_gpu.ts";
import { AutoencoderKLFlux2 } from "../../models/autoencoders/autoencoder_kl_flux2.ts";
import { Flux2Transformer2DModel, Qwen3ForCausalLM, textEncoderFiles, transformerFiles, type ReadJson } from "../../models/flux2/flux2-components.ts";
import { pipelineIoOptions } from "./stage.ts";
import type { ResourceReadOptions, ResourceRoot, ResourceRootIo } from "../../utils/model-io/resource-root-io.ts";
import type { LazySafeTensors } from "../../utils/safetensors/lazy-reader.ts";
import { SafeTensorsError } from "../../utils/safetensors/metadata.ts";
import type { DeviceCapabilities } from "../../utils/device.ts";

/** Return the first buffer limit that would prevent loading the default components. */
export async function flux2CheckSupport(modelRoot: ResourceRoot, io: ResourceRootIo,
  device: DeviceCapabilities, fetch?: ResourceReadOptions["fetch"]): Promise<string | null> {
  const rt = { device };
  const options = pipelineIoOptions(fetch);
  const read: ReadJson = (root, rel) => io.readJsonResource(root, rel, options);
  const check = async (file: string, plan: (header: LazySafeTensors) => { weightSpecs: Weight[]; release(): void }) => {
    // Defer network failures to the load. Corrupt headers and invalid plans still fail preflight.
    const header = await io.openSafeTensorsResource(modelRoot, file, options).catch(error => {
      if (error instanceof SafeTensorsError) throw error;
      return null;
    });
    if (!header) return null;
    try {
      const weights = plan(header);
      try {
        return flux2BufferFit(weights.weightSpecs, header, device.limits);
      } finally {
        weights.release();
      }
    } finally {
      await header.close();
    }
  };

  const text = await Qwen3ForCausalLM.read(modelRoot, read);
  const textError = await check(textEncoderFiles().weights, () => Qwen3TextEncoderGpu.planWeights(rt, text.config));
  if (textError) return textError;
  const transformer = await Flux2Transformer2DModel.read(modelRoot, read);
  const transformerError = await check(transformerFiles().weights, header => Flux2Transformer2DModelGpu.planWeights(rt, transformer.config, header));
  if (transformerError) return transformerError;
  const vae = await AutoencoderKLFlux2.read(modelRoot, read);
  return check(vaeFiles.weights, header => AutoencoderKLFlux2Gpu.planWeights(rt, vae.config, header));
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
