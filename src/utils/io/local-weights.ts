// Prepare and replay checkpoint bytes without network access during inference.
import type { ByteSource } from "./byte-source.ts";
import { packIntoChunks, type RangeEntry } from "./chunking.ts";
import { countReads, type ReadCounter } from "./counted-reads.ts";
import { wrapByteSource } from "./direct-byte-destination.ts";
import { DEFAULT_CHUNK_LIMITS, readWeightRange, runChunks } from "./stream-range-chunks.ts";

type Span = Pick<RangeEntry, "begin" | "end">;

/** Finish the download before any upload. Keep an open file or a cache-only reader,
 * never a second copy of the checkpoint or a network fallback for inference. */
export async function prepareLocalWeights(
  source: ByteSource, dataStart: number, entries: readonly RangeEntry[], reads: ReadCounter,
): Promise<ByteSource> {
  const { url, size } = source;
  const { signal } = reads;
  signal?.throwIfAborted();
  for (const { name, begin, end } of entries) {
    if (!Number.isSafeInteger(begin) || !Number.isSafeInteger(end) || begin < dataStart || end < begin
      || (size != null && end > size)) throw new Error(`Invalid or truncated weight range for ${name} in ${url}`);
  }
  const remote = /^https?:/i.test(url);
  const counted = countReads(source, reads);
  reads.read(url, 0, dataStart, !remote);
  if (!remote) {
    // The file is already local. Check its extent and keep readRangeInto for mapped uploads.
    if (size == null) throw new Error(`Cannot verify the size of ${url}`);
    for (const { begin, end } of entries) {
      signal?.throwIfAborted();
      reads.read(url, begin, end, true);
    }
    return source;
  }
  if (!source.retainsWrittenTensors) throw new Error(`Local storage is unavailable for ${url}. Enable IndexedDB and retry.`);

  // Coalesce once and bound even an oversized tensor. Verification must complete
  // before the next range is admitted against the download budget.
  const ranges: Span[] = [];
  const { maxBytes } = DEFAULT_CHUNK_LIMITS;
  for (const chunk of packIntoChunks(entries, { maxBytes, maxGap: 0 })) {
    for (let begin = chunk.begin; begin < chunk.end; begin += maxBytes) {
      ranges.push({ begin, end: Math.min(chunk.end, begin + maxBytes) });
    }
  }
  await runChunks(ranges, async ({ begin, end }) => {
    const hit = await counted.readTensor(begin, end);
    signal?.throwIfAborted();
    if (hit?.length === end - begin) return;
    const bytes = await readWeightRange(counted, begin, end, { signal });
    // An unreadable Blob marks this range for ArrayBuffer storage. Repair it
    // once from the bytes still in flight, without retrying a failed write.
    for (let attempt = 0; attempt < 2; attempt++) {
      const stored = await source.writeTensor(begin, end, bytes);
      signal?.throwIfAborted();
      if (stored === false) throw new Error(`Could not save weights to local storage for ${url} [${begin}, ${end}). Check available storage and reload.`);
      if ((await source.readTensor(begin, end))?.length === bytes.length) return;
      signal?.throwIfAborted();
    }
    throw unavailable(source, begin, end);
  }, signal);
  signal?.throwIfAborted();
  return localCacheSource(source, ranges);
}

function unavailable(source: ByteSource, begin: number, end: number): Error {
  return new Error(`Weights unavailable in local storage for ${source.url} [${begin}, ${end}). Check available storage and reload.`);
}

async function cachedWeightBytes(source: ByteSource, begin: number, end: number): Promise<Uint8Array> {
  const bytes = await source.readTensor(begin, end);
  if (bytes?.length !== end - begin) throw unavailable(source, begin, end);
  return bytes;
}

/** Upload only from known cached spans. A subsequent eviction must never start a download. */
function localCacheSource(source: ByteSource, ranges: readonly Span[]): ByteSource {
  // Discard duplicates and contained spans. Both starts and ends now increase,
  // so a row lookup can jump to its first span without scanning every preceding tensor.
  const spans: Span[] = [];
  for (const range of ranges) {
    if (!spans.length || range.end > spans[spans.length - 1].end) spans.push(range);
  }
  function firstSpan(begin: number): number {
    let lo = 0, hi = spans.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (spans[mid].end <= begin) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }
  // GGUF pack boundaries and mapped destinations can cut across cached spans.
  const readRangeInto: NonNullable<ByteSource["readRangeInto"]> = async (begin, end, out, options) => {
    if (out.length !== end - begin) throw new RangeError("Wrong destination length");
    let cursor = begin;
    for (let i = firstSpan(begin); cursor < end && i < spans.length; i++) {
      const range = spans[i];
      if (range.begin > cursor) break;
      options?.signal?.throwIfAborted();
      const stop = Math.min(range.end, end);
      const slice = out.subarray(cursor - begin, stop - begin);
      if (!await source.readTensorInto?.(cursor, stop, slice, options?.signal)) slice.set(await cachedWeightBytes(source, cursor, stop));
      options?.onByteProgress?.(stop - cursor);
      cursor = stop;
    }
    if (cursor !== end) throw new Error(`Unprepared weight range [${begin}, ${end}) in ${source.url}`);
  };
  return {
    // Local reads can isolate mapped destinations without adding HTTP round trips.
    url: `cache:${source.url}`, size: source.size, resourceIdentity: source.resourceIdentity,
    writeTensorAcceptsEphemeralBytes: true,
    readRangeInto: source.readTensorInto ? readRangeInto : undefined,
    async readRange(begin, end, options) {
      const span = !source.readTensorInto && spans[firstSpan(begin)];
      if (span && span.begin <= begin && end <= span.end) {
        options?.signal?.throwIfAborted();
        const bytes = await cachedWeightBytes(source, begin, end);
        options?.onByteProgress?.(bytes.length);
        return bytes;
      }
      const bytes = new Uint8Array(end - begin);
      await readRangeInto(begin, end, bytes, options);
      return bytes;
    },
    async readTensor() { return null; },
    async writeTensor() {},
    close: () => source.close(),
  };
}

// Eager uploads use the ordinary network -> GPU path. Remember just the boundaries
// of successful reads/writes, since another pass may group the same tensors differently.
export class CachedSpans {
  #ranges: Span[] = [];
  #local?: ByteSource;
  available = true;

  replay(source: ByteSource): ByteSource {
    if (!this.#local) {
      this.#ranges.sort((a, b) => a.begin - b.begin || b.end - a.end);
      this.#local = localCacheSource(source, this.#ranges);
      this.#ranges = [];
    }
    return this.#local;
  }

  track(source: ByteSource): ByteSource {
    if (!source.retainsWrittenTensors) {
      this.available = false;
      return source;
    }
    return wrapByteSource(source, {
      readTensor: async (begin, end) => {
        const bytes = await source.readTensor(begin, end);
        if (bytes?.length === end - begin) this.#ranges.push({ begin, end });
        return bytes;
      },
      writeTensor: async (begin, end, bytes) => {
        try {
          if (await source.writeTensor(begin, end, bytes) !== false) {
            this.#ranges.push({ begin, end });
            return;
          }
        } catch {
          // A resident pipeline still works when the browser refuses persistence.
        }
        this.available = false;
      },
    });
  }
}
