import type { Kernel } from "@huggingface/kernels";
import { getKernel } from "../pipelines/pipeline-runtime.ts";
import { kernelRevisions, type PinnedKernelContracts } from "./revisions.ts";

type KernelId = keyof PinnedKernelContracts;
/** Distribute over IDs so each handle keeps its own call signature. */
export type PinnedKernel<Id extends KernelId> = { [K in Id]: Kernel<PinnedKernelContracts[K]> }[Id];

// Each ID has one fixed revision and contract. Share handles across groups and direct loads.
const handles = new Map<KernelId, Promise<unknown>>();

export function pinnedKernel<K extends KernelId>(id: K): Promise<PinnedKernel<K>> {
  let pending = handles.get(id);
  if (!pending) {
    pending = getKernel(`webgpu-kernels/${id}`, {
      revision: kernelRevisions[id], expectedOpId: id,
    }).catch(error => { handles.delete(id); throw error; });
    handles.set(id, pending);
  }
  return pending as Promise<PinnedKernel<K>>;
}

/** Describe kernels as data so bundlers can drop unused groups. */
export interface KernelGroup { readonly [name: string]: KernelId | KernelGroup }
export type LoadedKernels<T> = T extends KernelId ? PinnedKernel<T>
  : T extends KernelGroup ? { [K in keyof T]: LoadedKernels<T[K]> } : never;

const groups = new WeakMap<KernelGroup, Promise<unknown>>();

/** Share loads by group identity. A failed group can retry without reloading its successful children. */
export function loadKernels<G extends KernelGroup>(group: G): Promise<LoadedKernels<G>> {
  let pending = groups.get(group);
  if (!pending) {
    pending = Promise.all(Object.entries(group).map(async ([name, source]) =>
      [name, await (typeof source === "string" ? pinnedKernel(source) : loadKernels(source))] as const))
      .then(Object.fromEntries)
      .catch(error => { groups.delete(group); throw error; });
    groups.set(group, pending);
  }
  return pending as Promise<LoadedKernels<G>>;
}
