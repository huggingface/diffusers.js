import { dequantizeOrWidenGGUF } from "../utils/gguf/reader.ts";
import { openGguf, type PipelineReads } from "./checkpoints.ts";
import { bf16BytesToFloat32Into } from "../utils/dtypes/float.ts";
import { checkedWeightDtype, readComponentWeights, type ComponentWeightFiles } from "./component-weights.ts";
import { checkGgufEntry, GGUF_EMBEDDING, type GgufWeightMapper } from "./gguf-weights.ts";

/** Tables can exceed a single ArrayBuffer. Retain whole rows in their checkpoint format,
 *  widening only the tokens in each prompt. */
export async function loadEmbeddingRows(vocab: number, dim: number, stride: number,
  read: (begin: number, end: number, signal?: AbortSignal) => Promise<Uint8Array>,
  decode: (row: Uint8Array, out: Float32Array, offset: number) => void, local: boolean) {
  if (!Number.isSafeInteger(stride) || stride <= 0) throw new Error("Invalid embedding row size");
  if (local) {
    // The pipeline owns a prepared local reader. Gather each requested row once,
    // including repeated padding tokens, without retaining a second embedding table.
    return async (prompts: readonly Uint32Array[], signal?: AbortSignal) => {
      const seen = new Map<number, Float32Array>();
      const outputs: Float32Array[] = [];
      for (const ids of prompts) {
        const out = new Float32Array(ids.length * dim);
        for (let i = 0; i < ids.length; i++) {
          const row = Math.min(ids[i], vocab - 1), offset = i * dim;
          const previous = seen.get(row);
          if (previous) out.set(previous, offset);
          else {
            signal?.throwIfAborted();
            decode(await read(row * stride, (row + 1) * stride, signal), out, offset);
            seen.set(row, out.subarray(offset, offset + dim));
          }
        }
        outputs.push(out);
      }
      return outputs;
    };
  }
  const perChunk = Math.max(1, Math.floor((32 * 1024 * 1024) / stride));
  const chunks: Uint8Array[] = [];
  for (let start = 0; start < vocab; start += perChunk) {
    const end = Math.min(start + perChunk, vocab);
    const bytes = await read(start * stride, end * stride);
    if (bytes.byteLength !== (end - start) * stride) throw new Error("Incomplete embedding table");
    chunks.push(bytes);
  }
  return async (prompts: readonly Uint32Array[]) => prompts.map(ids => {
    const out = new Float32Array(ids.length * dim);
    ids.forEach((id, i) => {
      const row = Math.min(id, vocab - 1);
      const chunk = chunks[Math.floor(row / perChunk)]!;
      const offset = (row % perChunk) * stride;
      decode(chunk.subarray(offset, offset + stride), out, i * dim);
    });
    return out;
  });
}

export function loadBf16Embeddings(files: ComponentWeightFiles, name: string, config: { vocab_size: number; hidden_size: number }) {
  const { vocab_size: vocab, hidden_size: dim } = config;
  return readComponentWeights(files, "text_encoder", async source => {
    checkedWeightDtype(source, name, [vocab, dim], ["BF16"]);
    return loadEmbeddingRows(vocab, dim, dim * 2, (begin, end, signal) => source.tensorByteRange(name, begin, end, { signal }),
      bf16BytesToFloat32Into, !!files.reads?.checkpoints?.cpu);
  });
}

/** Prepare the host table alongside the encoder weights for later GPU uploads. */
export async function loadGgufEmbeddings(path: string, vocab: number, dim: number, reads: PipelineReads, mapWeights: GgufWeightMapper) {
  const source = await openGguf(path, reads, reader => [GGUF_EMBEDDING, ...mapWeights(reader).keys()]);
  try {
    const info = checkGgufEntry(source, GGUF_EMBEDDING, [vocab, dim], "Text encoder", "embedding");
    return await loadEmbeddingRows(vocab, dim, info.byteLength / vocab,
      (begin, end, signal) => source.tensorByteRange(GGUF_EMBEDDING, begin, end, { signal: signal ?? reads.signal }),
      (row, out, offset) => out.set(dequantizeOrWidenGGUF(info.type, row), offset), !!reads.checkpoints?.cpu);
  } finally {
    await source.close();
  }
}
