// Create a WebGPU context for pipelines without a supplied device and read weights over HTTP.
import { createContext, type KernelContext } from "@huggingface/kernels";
export { getKernel } from "@huggingface/kernels";
export { getHttpResourceRootIo as getPipelineIo } from "../utils/model-io/http-resource-reader.ts";

/** A context on a device made for one pipeline. `release` destroys both. */
export async function createPipelineDevice(): Promise<{ readonly context: KernelContext; release(): Promise<void> }> {
  const context = await createContext();
  return { context, release: () => context.destroy() };
}

/** A GPU to check a checkpoint against, released after the check, or why this browser has none. */
export async function pipelineDevice(): Promise<{ readonly device: object; release(): Promise<unknown> } | { readonly reason: string }> {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) return { reason: "WebGPU isn't available in this browser. Try a recent Chrome or Edge." };
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" }).catch(() => null);
  return adapter ? { device: adapter, release: async () => {} } : { reason: "No WebGPU adapter is available on this device." };
}
