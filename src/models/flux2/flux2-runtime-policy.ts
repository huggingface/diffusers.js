import type { KernelContext } from "@huggingface/kernels";
import { computeDtype, type ComputeOptions } from "../../utils/device.ts";
import type { Flux2Quantization } from "./flux2-transformer-utils.ts";

/** What a FLUX.2 component loads and runs with. It keeps its weights on a context of its own. */
export interface Flux2Runtime extends ComputeOptions {
  /** The pipeline's context, where the tensors that pass between components live. */
  readonly context: KernelContext;
}

/** Weight packing and projection kernels must agree on the layout and which biases to read.
 *  The loader has validated the MLX format (1 or 2 bits, groups of 128). */
export function flux2TransformerPolicy(rt: ComputeOptions, { bits, groupSize, quantSolver }: Flux2Quantization) {
  const actDtype = computeDtype(rt);
  const f16 = actDtype === "float16";
  const useBinaryLutMatmul = f16 && bits === 1;
  const useSubgroupMatrix = !useBinaryLutMatmul && rt.device.features.has("chromium-experimental-subgroup-matrix");
  const assumeTernaryBias = bits === 2 && quantSolver === "ternary";
  return {
    bits, groupSize, actDtype, useBinaryLutMatmul, useSubgroupMatrix, assumeTernaryBias,
    scaleBiasLayout: useSubgroupMatrix && f16 ? "group-out" : "out-group",
    // Ternary weights must stay packed. The dense conversion assumes an affine bias.
    useDenseF16Fallback: f16 && !useBinaryLutMatmul && !useSubgroupMatrix && !assumeTernaryBias,
  } as const;
}

export type Flux2TransformerPolicy = ReturnType<typeof flux2TransformerPolicy>;
