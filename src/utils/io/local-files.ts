// Serve picked files under a virtual URL.

// `.invalid` never resolves.
const ORIGIN = "https://local.invalid";
const roots = new Map<string, ReadonlyMap<string, Blob>>();
let count = 0;

export function isLocalUrl(url: string | URL): boolean {
  return String(url).startsWith(`${ORIGIN}/`);
}

export function createLocalUrl(files: Iterable<File> | Readonly<Record<string, Blob>>): string {
  const entries: Iterable<readonly [string, Blob]> = Symbol.iterator in files
    // Drop the picked folder's own name.
    ? Array.from(files as Iterable<File>, (file) => [file.webkitRelativePath?.replace(/^[^/]*\//, "") || file.name, file] as const)
    : Object.entries(files);
  const id = String(++count);
  roots.set(id, new Map(entries));
  return `${ORIGIN}/${id}/`;
}

export function revokeLocalUrl(url: string): void {
  if (isLocalUrl(url)) roots.delete(new URL(url).pathname.split("/")[1]!);
}

/** `fetch` for a local URL, with HEAD and Range support. */
export async function localFetch(input: string, init?: RequestInit): Promise<Response> {
  init?.signal?.throwIfAborted();
  const [, id, ...segments] = new URL(input).pathname.split("/");
  const path = segments.map(decodeSegment).join("/");
  const blob = roots.get(id!)?.get(path);
  const range = /^bytes=(\d+)-(\d+)$/.exec(new Headers(init?.headers).get("range") ?? "");
  if (!blob) {
    // Status text must be Latin-1.
    const missing = `Not among the picked files: ${segments.join("/")}`;
    // Only whole-file reads are optional.
    if (init?.method === "HEAD" || range) throw new Error(missing);
    return new Response(null, { status: 404, statusText: missing });
  }
  const headers = { "accept-ranges": "bytes", "content-length": String(blob.size) };
  if (init?.method === "HEAD") return new Response(null, { headers });
  if (!range) return new Response(blob, { headers });
  const begin = Number(range[1]), end = Math.min(Number(range[2]) + 1, blob.size);
  return new Response(blob.slice(begin, end), {
    status: 206,
    headers: { "content-length": String(end - begin), "content-range": `bytes ${begin}-${end - 1}/${blob.size}` },
  });
}

// A file name can hold a `%` that was never an escape.
function decodeSegment(segment: string): string {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}
