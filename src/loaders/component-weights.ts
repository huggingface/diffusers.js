/** Stream a Diffusers component's safetensors weights one shard at a time. */

import type { TensorByteSource } from "../utils/weights/stream.ts";
import type { ResourceReadOptions, ResourceRoot } from "../utils/model-io/resource-root-io.ts";
import type { LazySafeTensors } from "../utils/safetensors/lazy-reader.ts";
import { ShardedSafeTensors } from "../utils/safetensors/sharded-reader.ts";
import { openGguf, type GgufSelection, type PipelineReads } from "./checkpoints.ts";
import { getPipelineIo } from "../pipelines/pipeline-runtime.ts";
import { readComponentConfig, readOptionalJson, type FromPretrainedOptions, type SnapshotReads } from "./hub.ts";
import type { SupportedPipeline } from "./registry.ts";
import type { StreamedComponent as Component } from "../pipelines/streamed-pipeline.ts";
import { sameShape } from "../utils/tensor.ts";
import type { ReadCounter } from "../utils/io/counted-reads.ts";

type WeightDtype = "BF16" | "F16" | "F32" | "U8";

/** The weight's dtype, once its dtype and shape (or total element count) are what the caller expects. */
export function checkedWeightDtype<D extends WeightDtype>(
  source: Pick<TensorByteSource, "has" | "info">,
  name: string,
  expected: readonly number[] | number,
  dtypes: readonly D[],
): D {
  if (!source.has(name)) throw new Error(`Missing weight ${name}`);
  const info = source.info(name);
  const shapeOk = typeof expected === "number"
    ? info.shape.reduce((a, b) => a * b, 1) === expected
    : sameShape(expected, info.shape);
  if (!dtypes.includes(info.dtype as D) || !shapeOk) {
    const want = typeof expected === "number" ? `with ${expected} values` : `[${expected}]`;
    throw new Error(`Weight ${name}: expected ${dtypes.join(" or ")} ${want}, got ${info.dtype} [${info.shape}]`);
  }
  return info.dtype as D;
}

/** Look up a weight by name, throwing `Missing <label> weight <name>` when absent. */
export function requireWeight<T>(weights: Readonly<Record<string, T>>, label: string): (name: string) => T {
  return (name) => {
    const value = weights[name];
    if (value === undefined) throw new Error(`Missing ${label} weight ${name}`);
    return value;
  };
}

/** A component's safetensors weights: the snapshot root holding its folder, and the tensor-to-shard
 *  map of its `*.safetensors.index.json`, or null when the component is one file. */
export interface ComponentWeightFiles {
  readonly root: string;
  readonly weight_map: Readonly<Record<string, string>> | null;
  /** Diffusers' `variant` of a one-file component: `diffusion_pytorch_model.<variant>.safetensors`. */
  readonly variant?: string;
  /** Required safetensors, derived from the same plan used for upload. */
  readonly select?: (available: readonly string[]) => readonly string[];
  /** Told what is read from them, for a download's progress. */
  readonly reads?: PipelineReads;
  /** Per-prompt reads can be cancelled independently of weight-loading progress. */
  readonly signal?: AbortSignal;
  /** Reads the files, e.g. with a gated repo's `token`. */
  readonly fetch?: ResourceReadOptions["fetch"];
}

/** Resolve the upload plan only when preparing local weights. Some components
 * also read host tensors, such as a token table or a silence latent. */
export function weightsFromShapes<C>({ source, config }: { source: ComponentWeightFiles; config: C },
  shapes: (config: C) => Readonly<Record<string, readonly number[]>>, ...extra: string[]): ComponentWeightFiles {
  return { ...source, select: () => [...extra, ...Object.keys(shapes(config))] };
}

function weightFilename(component: Component, variant?: string): string {
  const base = component === "text_encoder" ? "model" : "diffusion_pytorch_model";
  return `${base}${variant ? `.${variant}` : ""}.safetensors`;
}

/** Read a component's shard index once, as it loads; null for a single-file component. In a
 *  browser the Hub's file list says which, so a single file never draws a 404 for the index. */
export async function readComponentWeightMap(root: string, component: Component,
  reads?: SnapshotReads): Promise<Readonly<Record<string, string>> | null> {
  const path = `${component}/${weightFilename(component)}.index.json`;
  const index = await readOptionalJson<{ weight_map?: Record<string, string> }>(root, path, reads);
  if (!index?.weight_map) return null;
  for (const filename of Object.values(index.weight_map)) {
    if (!/^[A-Za-z0-9._-]+\.safetensors$/.test(filename)) throw new Error(`Invalid safetensors shard name in ${component} index`);
  }
  return index.weight_map;
}

/** A component's `from_pretrained`: its config and weight files, from a snapshot of a supported checkpoint. */
export async function readComponentFiles<C>(name: string, path: string, expected: Component,
  options: FromPretrainedOptions & { token?: string; files?: readonly string[] }, pipeline?: SupportedPipeline): Promise<{ config: C; source: ComponentWeightFiles }> {
  const { config, root, reads } = await readComponentConfig<C>(name, path, expected, { ...options, pipeline });
  return { config, source: { root, weight_map: await readComponentWeightMap(root, expected, reads), fetch: reads.fetch } };
}

export function openPipelineSafe(root: ResourceRoot, file: string, reads?: PipelineReads, signal = reads?.signal,
  fetch?: ResourceReadOptions["fetch"], select?: (reader: LazySafeTensors) => readonly string[]): Promise<LazySafeTensors> {
  const open = () => getPipelineIo().openSafeTensorsResource(root, file, { reads: reads?.checkpoints ? undefined : reads, signal, fetch });
  return reads?.checkpoints ? reads.checkpoints.safe(`${root}/${file}`, open, reads, select) : open();
}

function selectFromHeader(select?: ComponentWeightFiles["select"]) {
  return select && ((reader: LazySafeTensors) => select(reader.names()));
}

/** The caller owns the opened shards, including when a later preparation fails. */
export function openComponentWeights(
  { root, weight_map, reads, variant, signal = reads?.signal, fetch, select }: ComponentWeightFiles,
  component: Component,
): Promise<ShardedSafeTensors> {
  // Resolve the plan against the complete index before opening shards. A
  // later upload can reopen the same files without rebuilding the plan.
  const selections = reads?.checkpoints?.selectedWeights;
  let selected = weight_map && selections?.get(weight_map);
  if (weight_map && select && !selected) {
    selected = new Set(select(Object.keys(weight_map)));
    for (const name of selected) {
      if (!Object.hasOwn(weight_map, name)) throw new Error(`Missing weight ${name}`);
    }
    selections?.set(weight_map, selected);
  }
  const names = selected ? (all: readonly string[]) => all.filter(name => selected.has(name)) : select;
  return ShardedSafeTensors.open({
    weightMap: weight_map, exclude: selected ? name => !selected.has(name) : undefined,
    filename: weightFilename(component, variant),
    openShard: file => openPipelineSafe(root, `${component}/${file}`, reads, signal, fetch, selectFromHeader(names)),
  });
}

/** Open a component's weights for `read`, and close them once it settles. */
export async function readComponentWeights<T>(
  files: ComponentWeightFiles,
  component: Component,
  read: (source: ShardedSafeTensors) => Promise<T>,
): Promise<T> {
  const source = await openComponentWeights(files, component);
  try {
    return await read(source);
  } finally {
    await source.close();
  }
}

export const vaeFiles = { config: "vae/config.json", weights: "vae/diffusion_pytorch_model.safetensors" } as const;

export function openVaeSafeTensors({ root, fetch }: { readonly root: ResourceRoot; readonly fetch?: ResourceReadOptions["fetch"] },
  signal?: AbortSignal, reads?: ReadCounter, select?: (reader: LazySafeTensors) => readonly string[]): Promise<LazySafeTensors> {
  return openPipelineSafe(root, vaeFiles.weights, reads, signal, fetch, select);
}

/** Read a single-file VAE checkpoint and close it once the uploads settle. */
export async function withVaeSafeTensors<T>({ root, fetch }: { readonly root: ResourceRoot; readonly fetch?: ResourceReadOptions["fetch"] },
  reads: ReadCounter, load: (source: LazySafeTensors) => Promise<T>): Promise<T> {
  const source = await openVaeSafeTensors({ root, fetch }, reads.signal, reads);
  try {
    return await load(source);
  } finally {
    await source.close();
  }
}

export type ComponentSource = ComponentWeightFiles | { readonly gguf: string; readonly selectGguf?: GgufSelection }
  | { readonly root: ResourceRoot; readonly file: string; readonly fetch?: ResourceReadOptions["fetch"]; readonly select?: ComponentWeightFiles["select"] };

/** Open exactly the selected checkpoint. A CPU placement prepares each file before returning its reader. */
export async function prepareComponent(component: Component, source: ComponentSource, reads: ReadCounter): Promise<void> {
  const file = "gguf" in source ? await openGguf(source.gguf, reads, source.selectGguf)
    : "file" in source ? await openPipelineSafe(source.root, source.file, reads, reads.signal, source.fetch, selectFromHeader(source.select))
    : await openComponentWeights({ ...source, reads }, component);
  await file.close();
}
