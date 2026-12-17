import { ComponentCheckpoints, pipelineReads, type DeviceMap } from "../../loaders/checkpoints.ts";
import { ResidentWeights } from "../../loaders/resident-weights.ts";
import { plannedWeightNames, type Weight, type WeightOptions } from "../../loaders/weight-plan.ts";
import type { Flux2Component } from "../../pipelines/flux2/flux2-klein-pipeline.ts";
import type { ResourceReadOptions, ResourceRoot, ResourceRootIo } from "../../utils/model-io/resource-root-io.ts";
import type { SafeTensorsOpenOptions } from "../../utils/safetensors/lazy-open.ts";
import type { Flux2Components } from "./flux2-components.ts";
import type { LoadProgressEvent } from "../../pipelines/progress.ts";

/** The browser cache the checkpoints' files are kept in. */
export const FLUX2_CACHE_NAME = "bonsai-image-v1";

// The safetensors open options, since all three components load from safetensors; `onProgress`
// reports pipeline-shaped progress rather than per-file bytes.
export interface PipelineLoadGpuOptions extends Omit<SafeTensorsOpenOptions, "onProgress" | "fetch" | "cacheStorage" | "cacheName" | "signal"> {
  device_map?: DeviceMap;
  onProgress?: ((event: LoadProgressEvent) => void) | null;
  fetch?: ResourceReadOptions["fetch"] | null;
  cacheStorage?: CacheStorage | null;
  cacheName?: string | null;
  signal?: AbortSignal | null;
  /** Supplied components replace the snapshot defaults. Set a component to null to skip it.
   *  Load the text encoder separately to release its buffers before loading the denoiser. */
  components?: Flux2Components | null;
}

/** The read options every resource of one pipeline load is fetched with. */
export function pipelineIoOptions(options: Pick<PipelineLoadGpuOptions,
  "fetch" | "cacheStorage" | "cacheName" | "cache" | "force" | "signal" | "requireRangeRequests">): SafeTensorsOpenOptions {
  const ioOptions: SafeTensorsOpenOptions = {
    force: options.force ?? false,
    requireRangeRequests: options.requireRangeRequests ?? true,
  };
  if (options.fetch) ioOptions.fetch = options.fetch;
  if (options.cacheStorage) ioOptions.cacheStorage = options.cacheStorage;
  if (options.cacheName) ioOptions.cacheName = options.cacheName;
  if (options.cache !== undefined) ioOptions.cache = options.cache;
  if (options.signal) ioOptions.signal = options.signal;
  return ioOptions;
}

type StageOptions = {
  io: ResourceRootIo;
  ioOptions: SafeTensorsOpenOptions;
  cpu: boolean;
  signal: AbortSignal;
  report(event: LoadProgressEvent): void;
  checkPlan: NonNullable<WeightOptions["checkPlan"]>;
};

export type Flux2Stage<T extends { destroy(): void }> = ReturnType<typeof flux2Stage<T>>;

/** Each Bonsai component owns its GPU context. Only the pipeline owns the checkpoint,
 * so offloading leaves the header, local weights and prompt states available. */
export function flux2Stage<T extends { destroy(): void }>(
  { io, ioOptions, cpu, signal, report, checkPlan }: StageOptions,
  component: Flux2Component, root: ResourceRoot, rel: string,
  plan: (header: WeightOptions["safeTensors"]) => { weightSpecs: Weight[]; release(): void },
  load: (options: WeightOptions) => Promise<T>,
) {
  const files = new ComponentCheckpoints(cpu);
  let current: T | null = null;
  const weights = new ResidentWeights<T>(value => {
    current = null;
    value.destroy();
  });

  function open(stop: AbortSignal) {
    stop.throwIfAborted();
    report({ component, phase: "open" });
    const reads = pipelineReads(files, stop, progress => report({ phase: "download", component, ...progress }));
    return files.safe(rel, () => io.openSafeTensorsResource(root, rel, ioOptions), reads,
      header => plannedWeightNames(plan(header), header, { checkPlan }));
  }

  function use(callSignal?: AbortSignal) {
    return weights.use(async () => {
      const stop = callSignal ? AbortSignal.any([signal, callSignal]) : signal;
      const safeTensors = await open(stop);
      let loaded: T | undefined;
      let timings: Pick<LoadProgressEvent, "wallMs" | "hostMs"> | undefined;
      try {
        loaded = await load({ safeTensors, signal: stop, checkPlan: files.sealed ? undefined : checkPlan,
          onProgress(event) {
            if (event.phase === "loaded") timings = { wallMs: event.wallMs, hostMs: event.hostMs };
            else if (event.phase === "tensor") report({ phase: "download", component, processed: event.processed, total: event.total, name: event.name });
          },
        });
        // The weight stream can finish before kernel resolution and GPU setup.
        stop.throwIfAborted();
        report({ component, phase: "loaded", ...timings });
        current = loaded;
        return current;
      } catch (error) {
        loaded?.destroy();
        throw error;
      } finally {
        await safeTensors.close();
      }
    });
  }

  return {
    name: component, use,
    get current() { return current; },
    async preload() {
      if (cpu) {
        const header = await open(signal);
        await header.close();
        report({ component, phase: "loaded" });
      } else await use();
      files.seal();
    },
    requireLocal: () => files.requireLocal(component),
    release: () => weights.release(),
    async close() {
      try { await weights.release(); }
      finally { await files.close(); }
    },
  };
}
