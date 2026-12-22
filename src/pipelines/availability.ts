// Check whether a streamed pipeline recognizes the checkpoint and can get a
// WebGPU device. The output dimensions determine the eventual activation sizes.
import { pipelineDevice } from "./pipeline-runtime.ts";
import type { DeviceCapabilities } from "../utils/device.ts";

export interface PipelineAvailability {
  readonly ok: boolean;
  /** Why not, to show the user. */
  readonly reason?: string;
}

export async function checkStreamedPipelineAvailability<T>(checkpoint: Promise<T>,
  check?: (snapshot: T, device: DeviceCapabilities) => Promise<string | null>): Promise<PipelineAvailability> {
  try {
    const snapshot = await checkpoint;
    const gpu = await pipelineDevice();
    if ("reason" in gpu) return { ok: false, reason: gpu.reason };
    try {
      const reason = await check?.(snapshot, gpu.device);
      return reason ? { ok: false, reason } : { ok: true };
    } finally {
      await gpu.release();
    }
  } catch (error) {
    return { ok: false, reason: error instanceof Error ? error.message : String(error) };
  }
}
