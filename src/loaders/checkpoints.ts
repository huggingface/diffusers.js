// Pipeline-owned readers keep headers and local files alive across GPU offloads.
// A borrowed reader has its own progress, cancellation and (for GGUF) read plan.
import { GGUFRangeReader } from "../utils/gguf/range-reader.ts";
import type { LazySafeTensors } from "../utils/safetensors/lazy-reader.ts";
import { countReads, readProgress, type ReadCounter, type ReadProgress } from "../utils/io/counted-reads.ts";
import { CachedSpans } from "../utils/io/local-weights.ts";
import { closeSources } from "../utils/io/drain.ts";

export type DeviceMap = "webgpu" | "cpu";

export function placement(value: DeviceMap = "webgpu"): DeviceMap {
  if (value !== "webgpu" && value !== "cpu") throw new TypeError('device_map must be "webgpu" or "cpu"');
  return value;
}

export type GgufSelection = (reader: GGUFRangeReader) => readonly string[];

type Reader = LazySafeTensors | GGUFRangeReader;
type File<T extends Reader> = { reader: T; spans: CachedSpans };

/** A loader can also run independently, without a pipeline-owned checkpoint. */
export type PipelineReads = ReadCounter & { readonly checkpoints?: ComponentCheckpoints };

export function pipelineReads(files: ComponentCheckpoints | undefined, signal: AbortSignal | undefined,
  report: (progress: ReadProgress) => void): PipelineReads {
  const local = files?.sealed;
  const reads = readProgress(local ? progress => report({ ...progress, fromCache: true }) : report, signal);
  return { ...reads, checkpoints: files };
}

/** One component may have several files (shards, or a separate GGUF and vision tower). */
export class ComponentCheckpoints {
  readonly cpu: boolean;
  // Reuse a shard selection only for the index it was resolved against.
  readonly selectedWeights = new WeakMap<Readonly<Record<string, string>>, ReadonlySet<string>>();
  readonly #safe = new Map<string, Promise<File<LazySafeTensors>>>();
  readonly #gguf = new Map<string, Promise<File<GGUFRangeReader>>>();
  readonly #spans: CachedSpans[] = [];
  #preparing = Promise.resolve();
  #sealed = false;

  constructor(cpu: boolean) { this.cpu = cpu; }

  get sealed() { return this.#sealed; }

  seal(): void { this.#sealed = true; }

  requireLocal(component: string): void {
    if (this.#spans.some(spans => !spans.available)) {
      throw new Error(`Cannot offload ${component}: weights could not be cached. Check local storage and reload with device_map: "cpu".`);
    }
  }

  safe(key: string, open: () => Promise<LazySafeTensors>, reads: ReadCounter, select?: (reader: LazySafeTensors) => readonly string[]) {
    return this.#borrow(this.#safe, key, open, reads, select);
  }

  gguf(key: string, open: () => Promise<GGUFRangeReader>, reads: ReadCounter, select?: GgufSelection) {
    return this.#borrow(this.#gguf, key, open, reads, select);
  }

  async #borrow<T extends Reader>(files: Map<string, Promise<File<T>>>, key: string,
    open: () => Promise<T>, reads: ReadCounter, select?: (reader: T) => readonly string[]): Promise<T> {
    reads.signal?.throwIfAborted();
    let file = files.get(key);
    if (!file) {
      if (this.#sealed) throw new Error(`Checkpoint was not prepared in from_pretrained: ${key}`);
      file = this.#open(open, reads, select);
      files.set(key, file);
      file.catch(() => files.delete(key));
    }
    const { reader, spans } = await file;
    reads.signal?.throwIfAborted();
    return reader.borrow(source => {
      if (!this.cpu && /^https?:/i.test(source.url)) {
        source = this.#sealed ? spans.replay(source) : spans.track(source);
      }
      return this.cpu && !this.#sealed ? source : countReads(source, reads);
    }) as T;
  }

  async #open<T extends Reader>(open: () => Promise<T>, reads: ReadCounter, select?: (reader: T) => readonly string[]): Promise<File<T>> {
    const reader = await open();
    try {
      if (this.cpu) {
        // Shard headers can open concurrently. Only one shard at a time gets
        // the download byte budget, even for models with many shards.
        const names = select ? select(reader) : reader.names();
        if (!names.length) throw new Error("Checkpoint contains no selected weights");
        const ready = this.#preparing.then(() => reader.prepareLocal(names, reads));
        this.#preparing = ready.catch(() => {}); // Only this caller should see the failure.
        await ready;
      }
      const spans = new CachedSpans();
      this.#spans.push(spans);
      return { reader, spans };
    } catch (error) {
      await reader.close();
      throw error;
    }
  }

  async close(): Promise<void> {
    const files = await Promise.allSettled([...this.#safe.values(), ...this.#gguf.values()]);
    this.#safe.clear();
    this.#gguf.clear();
    this.#spans.length = 0;
    await closeSources(files.flatMap(file => file.status === "fulfilled" ? [file.value.reader] : []));
  }
}

export function openGguf(path: string, reads?: PipelineReads, select?: GgufSelection) {
  const open = () => GGUFRangeReader.open(path, {
    requireRangeRequests: true, signal: reads?.signal, reads: reads?.checkpoints ? undefined : reads,
  });
  return reads?.checkpoints ? reads.checkpoints.gguf(path, open, reads, select) : open();
}
