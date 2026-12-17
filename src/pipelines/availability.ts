// Check whether a streamed pipeline recognizes the checkpoint and can get a
// WebGPU device. The output dimensions determine the eventual activation sizes.
import { pipelineDevice } from "./pipeline-runtime.ts";

export interface PipelineAvailability {
  readonly ok: boolean;
  /** Why not, to show the user. */
  readonly reason?: string;
}

export async function checkStreamedPipelineAvailability(checkpoint: Promise<unknown>): Promise<PipelineAvailability> {
  try {
    await checkpoint;
  } catch (error) {
    return { ok: false, reason: error instanceof Error ? error.message : String(error) };
  }
  const gpu = await pipelineDevice();
  return "reason" in gpu ? { ok: false, reason: gpu.reason } : gpu.release().then(() => ({ ok: true }));
}
