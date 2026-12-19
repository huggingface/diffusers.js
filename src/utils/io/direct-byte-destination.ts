import type { ByteSource } from "./byte-source.ts";

/**
 * Caller-owned byte storage that a range source may fill directly. The
 * transport treats committed values as opaque. The destination owns both
 * sides of its transaction: abort discards an open destination, while rollback
 * discards the exact value returned by a successful commit if a later consumer
 * step rejects.
 */
export interface DirectByteDestination {
  readonly bytes: Uint8Array;
  commit(): unknown | Promise<unknown>;
  rollback(value: unknown): unknown | Promise<unknown>;
  abort(): unknown | Promise<unknown>;
}

export type DirectByteDestinationFactory =
  () => DirectByteDestination | null;

/** A direct transport learned, before consuming response bytes, that it cannot
 * fill caller-owned storage. The range streamer aborts the destination and
 * retries through the unchanged buffered path. */
export class DirectByteReadUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "DirectByteReadUnavailableError";
  }
}

/** A non-streaming response disables direct reads for every view of the source.
 * Check again at call time in case another read disabled them during a cache probe. */
export function wrapByteSource(source: ByteSource, overrides: Partial<ByteSource>): ByteSource {
  const readInto: ByteSource["readRangeInto"] = async (...args) => {
    const read = source.readRangeInto;
    if (!read) throw new DirectByteReadUnavailableError("The source disabled direct reads");
    return (overrides.readRangeInto ?? read).call(source, ...args);
  };
  return {
    ...source, ...overrides,
    get readRangeInto() { return source.readRangeInto && readInto; },
  };
}

/** Cleanup is idempotent and must preserve the original read or upload failure. */
export async function abortDirectDestination(destination: DirectByteDestination): Promise<void> {
  try {
    await destination.abort();
  } catch {}
}
