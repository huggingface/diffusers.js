import { ComponentCheckpoints, pipelineReads } from "../../loaders/checkpoints.ts";
import { ResidentWeights } from "../../loaders/resident-weights.ts";
import { plannedWeightNames, type Weight, type WeightOptions } from "../../loaders/weight-plan.ts";
import type { Flux2Component } from "../../pipelines/flux2/flux2-klein-pipeline.ts";
import type { ResourceReadOptions, ResourceRoot, ResourceRootIo } from "../../utils/model-io/resource-root-io.ts";
import type { SafeTensorsOpenOptions } from "../../utils/safetensors/lazy-open.ts";
import type { LoadProgressEvent } from "../../pipelines/progress.ts";

/** The browser cache the checkpoints' files are kept in. */
export const FLUX2_CACHE_NAME = "bonsai-image-v1";

/** Configs, tokenizers and weights share the same cache and cancellation signal. */
export function pipelineIoOptions(fetch?: ResourceReadOptions["fetch"], signal?: AbortSignal): SafeTensorsOpenOptions {
  return { fetch, signal, cacheName: FLUX2_CACHE_NAME, requireRangeRequests: true };
}

type StageOptions = {
  io: ResourceRootIo;
  ioOptions: SafeTensorsOpenOptions;
  cpu: boolean;
  signal: AbortSignal;
  report(event: LoadProgressEvent): void;
  checkPlan: NonNullable<WeightOptions["checkPlan"]>;
};

type Component = { destroy(): Promise<void> };
export type Flux2Stage<T extends Component = Component> = ReturnType<typeof flux2Stage<T>>;

/** Each Bonsai component owns its GPU context. Only the pipeline owns the checkpoint,
 * so offloading leaves the header, local weights and prompt states available. */
export function flux2Stage<T extends Component>(
  { io, ioOptions, cpu, signal, report, checkPlan }: StageOptions,
  component: Flux2Component, root: ResourceRoot, rel: string,
  plan: (header: WeightOptions["safeTensors"]) => { weightSpecs: Weight[]; release(): void },
  load: (options: WeightOptions) => Promise<T>,
) {
  const files = new ComponentCheckpoints(cpu);
  let current: T | null = null;
  const weights = new ResidentWeights<T>(value => {
    current = null;
    return value.destroy();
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
        return loaded;
      } catch (error) {
        try { await loaded?.destroy(); } catch { /* Preserve the load error. */ }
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
