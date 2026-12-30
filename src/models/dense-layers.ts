// Layers shared by models that keep PyTorch's parameter names: linear projections, LayerNorm,
// RMSNorm and attention over token-major `[tokens, width]` activations. A linear layer computes
// in the precision of its weights, and the activation and attention after it in the precision of
// what it wrote. Norms and the sums between layers compute in float32; values convert where the
// precision changes.
import type { KernelContext, KernelGpuTensor, KernelGraphBuilder, KernelSymbolicTensor } from "@huggingface/kernels";
import { assertSourceDtype, convertBytes, sourceBytesToFloat32 } from "../utils/dtypes/float.ts";
import type { ResourceReadOptions } from "../utils/model-io/resource-root-io.ts";
import type { KernelGroup, LoadedKernels } from "../kernels/pinned-kernel.ts";
import type { PipelineReads } from "../loaders/checkpoints.ts";
import { checkedWeightDtype, openPipelineSafe, requireWeight } from "../loaders/component-weights.ts";

/** One weight file and, for a checkpoint that holds several models, the prefix of this model's names. */
export interface WeightFile {
  readonly root: string;
  readonly file: string;
  readonly prefix?: string;
  readonly fetch?: ResourceReadOptions["fetch"];
}

export type WeightShapes = Readonly<Record<string, readonly number[]>>;

/** Collects weight shapes under the parameter names of `nn.Linear` and `nn.LayerNorm` modules. */
export function weightShapes() {
  const shapes: Record<string, readonly number[]> = {};
  const linear = (name: string, out: number, input: number, bias = true) => {
    shapes[`${name}.weight`] = [out, input];
    if (bias) shapes[`${name}.bias`] = [out];
  };
  const norm = (name: string, width: number) => {
    shapes[`${name}.weight`] = [width];
    shapes[`${name}.bias`] = [width];
  };
  return { shapes, linear, norm };
}

/** A model's weights on the device, and the small tables the CPU computes with. */
export interface DenseWeights {
  readonly weights: Readonly<Record<string, KernelGpuTensor>>;
  readonly host: Readonly<Record<string, Float32Array>>;
}

/** The weight matrix of the linear layer that `name` belongs to among `shapes`, as its `.weight` or the `.bias` beside it. */
function linearWeight(shapes: WeightShapes, name: string): string | undefined {
  const weight = name.replace(/\.bias$/, ".weight");
  return weight.endsWith(".weight") && shapes[weight]?.length === 2 ? weight : undefined;
}

export interface DenseWeightOptions {
  /** Small tables the CPU computes with: they come back as arrays. */
  readonly host?: WeightShapes;
  /** The precision of the linear layers. Without it, the precision the file stores each one's weight matrix in. */
  readonly dtype?: "float32" | "float16";
  /** Names the linear layers that stay float32. */
  readonly float32?: (name: string) => boolean;
}

/** Read the planned weights in file order and put the `upload` weights on the device. They upload as float32,
 *  except the linear layers that `dtype` puts in float16 on a device with `shader-f16`: a bias takes the
 *  precision of its layer's weight matrix. Half floats widen exactly. */
export async function loadDenseWeights(context: KernelContext, file: WeightFile, reads: PipelineReads | undefined,
  upload: WeightShapes, { host = {}, dtype, float32 = () => false }: DenseWeightOptions = {}): Promise<DenseWeights> {
  const { prefix = "" } = file, shapes = { ...upload, ...host }, names = Object.keys(shapes).map(name => prefix + name);
  const source = await openPipelineSafe(file.root, file.file, reads, reads?.signal, file.fetch, () => names);
  const weights: Record<string, KernelGpuTensor> = {}, values: Record<string, Float32Array> = {};
  const half = context.device.features.has("shader-f16");
  try {
    for (const name of Object.keys(shapes)) checkedWeightDtype(source, prefix + name, shapes[name]!, ["F32", "F16"]);
    await source.streamAll(({ bytes, tensors }) => {
      for (const { name: stored, offset, length } of tensors) {
        const name = stored.slice(prefix.length), { dtype: saved } = source.info(stored);
        assertSourceDtype(saved);
        const raw = bytes.subarray(offset, offset + length);
        const matrix = half && !float32(name) ? linearWeight(upload, name) : undefined;
        if (Object.hasOwn(host, name)) values[name] = sourceBytesToFloat32(saved, raw).slice();
        else if (matrix && (dtype ? dtype === "float16" : source.info(prefix + matrix).dtype === "F16")) {
          weights[name] = context.constant({ shape: upload[name]!, dtype: "float16", data: convertBytes(saved, "float16", raw) });
        } else weights[name] = context.constant({ shape: upload[name]!, data: sourceBytesToFloat32(saved, raw) });
      }
    }, { names, signal: reads?.signal });
    return { weights, host: values };
  } catch (error) {
    for (const tensor of Object.values(weights)) tensor.destroy();
    throw error;
  } finally {
    await source.close();
  }
}

export const denseOps = {
  gemm: "ai.onnx.Gemm", add: "ai.onnx.Add", mul: "ai.onnx.Mul", concat: "ai.onnx.Concat", transpose: "ai.onnx.Transpose",
  layerNorm: "ai.onnx.LayerNormalization", rms: "co.huggingface.RMSNorm", attention: "com.xenova.Attention",
  gelu: "ai.onnx.Gelu", siluMul: "com.xenova.SiLUMul", cast: "ai.onnx.Cast",
} satisfies KernelGroup;
type DenseOps = LoadedKernels<typeof denseOps>;

export type DenseTensor = KernelGpuTensor | KernelSymbolicTensor;
type Operand = DenseTensor | { data: Float32Array; shape: readonly number[] };
type Precision = "float32" | "float16";
const precisionOf = (x: Operand): Precision => "dtype" in x && x.dtype === "float16" ? "float16" : "float32";

/** Bind a model's weights to a graph. Names are the module names of the checkpoint. */
export function denseLayers(g: KernelGraphBuilder, ops: DenseOps, weights: Readonly<Record<string, KernelGpuTensor>>, label: string) {
  const weight = requireWeight(weights, label);
  /** The precision a linear layer computes in. */
  const precision = (name: string) => precisionOf(weight(`${name}.weight`));
  const converted = new Map<Operand, KernelSymbolicTensor>();
  /** `x` in `dtype`: itself, or one conversion that every use of `x` shares. */
  function as(x: Operand, dtype: Precision): Operand {
    if (precisionOf(x) === dtype) return x;
    let y = converted.get(x);
    if (!y) converted.set(x, y = g.op(ops.cast, { input: x }, { attrs: { to: dtype === "float16" ? 10 : 1 } }).output);
    return y;
  }
  const float32 = (x: DenseTensor) => as(x, "float32") as DenseTensor;
  /** Operands in one precision: their own when they agree, else float32. */
  const alike = <T extends Operand[]>(...xs: T) => xs.map(x => as(x, xs.every(y => precisionOf(y) === "float16") ? "float16" : "float32")) as T;
  const add = (a: Operand, b: Operand) => { [a, b] = alike(a, b); return g.op(ops.add, { a, b }).c; };
  const mul = (a: Operand, b: Operand) => { [a, b] = alike(a, b); return g.op(ops.mul, { a, b }).c; };
  const concat = (inputs: DenseTensor[], axis: number) => g.op(ops.concat, { inputs: alike(...inputs) }, { attrs: { axis } }).concat_result;

  /** `nn.Linear`, or rows `[part, part + 1) * outputs / parts` of one that fuses `parts` projections. */
  function linear(x: Operand, name: string, { bias = true, part = 0, parts = 1 } = {}): KernelSymbolicTensor {
    const matrix = weight(`${name}.weight`), [rows, inputs] = matrix.shape as [number, number], outputs = rows / parts;
    const a = as(x, precisionOf(matrix)), b = matrix.view({ elementOffset: part * outputs * inputs, shape: [outputs, inputs] });
    const c = bias ? weight(`${name}.bias`).view({ elementOffset: part * outputs, shape: [outputs] }) : undefined;
    return g.op(ops.gemm, c ? { a, b, c } : { a, b }, { attrs: { transB: 1 } }).y;
  }

  /** `nn.LayerNorm` over the last axis. */
  const layerNorm = (x: DenseTensor, name: string, epsilon: number) =>
    g.op(ops.layerNorm, { x: float32(x), scale: weight(`${name}.weight`), b: weight(`${name}.bias`) }, { attrs: { axis: -1, epsilon } }).y;

  /** `x * rsqrt(mean(x^2) + eps) * scale` over each row, written in `dtype`: by default the precision of `x`. */
  const rms = (x: DenseTensor, name: string, eps: number, dtype = precisionOf(x)) =>
    g.op(ops.rms, { xT: x, wT: weight(`${name}.scale`) }, { args: { rows: x.shape[0]!, dim: x.shape[1]!, eps }, outputs: { yT: { dtype } } }).yT;

  const gelu = (x: DenseTensor, approximate: "none" | "tanh") => g.op(ops.gelu, { x }, { attrs: { approximate } }).y;

  /** `silu(gate) * up`. */
  const siluMul = (gateT: DenseTensor, upT: DenseTensor) => { [gateT, upT] = alike(gateT, upT); return g.op(ops.siluMul, { gateT, upT }).gateT; };

  /** Scaled dot-product attention of `q` rows over all `k` and `v` rows, split into `heads`, in the precision of `q`. */
  function attention(q: DenseTensor, k: DenseTensor, v: DenseTensor, heads: number): KernelSymbolicTensor {
    const [seq, width] = q.shape as [number, number], headDim = width / heads, dtype = precisionOf(q);
    return g.op(ops.attention, { qT: q, kT: as(k, dtype) as DenseTensor, vT: as(v, dtype) as DenseTensor }, {
      args: { seq, keySeq: k.shape[0]!, qHeads: heads, kvHeads: heads, headDim, scale: 1 / Math.sqrt(headDim), causal: false },
      outputs: { outT: { dtype, shape: [seq, width] } },
    }).outT;
  }

  return { weight, precision, float32, add, mul, concat, linear, layerNorm, rms, gelu, siluMul, attention };
}
export type DenseLayers = ReturnType<typeof denseLayers>;
