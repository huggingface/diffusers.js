import { Q4_0_BLOCK_ELEMENTS, ggmlBlockLayout } from "./block-layout.ts";

export const TRANSCODE_BATCH_MAX_SOURCE_BYTES = 64 * 1024 * 1024;

export interface BlockQuantSourceChunk {
  /** Byte offsets relative to the start of this GGUF tensor. */
  readonly relBegin: number;
  readonly relEnd: number;
  /** Offset/count in the transcode kernels' 32-element output-block units. */
  readonly outputBlockBegin: number;
  readonly outputBlockCount: number;
  /** Both endpoints are suitable for a caller-owned u32-mapped destination. */
  readonly directMappable: boolean;
}

function gcd(a: number, b: number): number {
  while (b !== 0) [a, b] = [b, a % b];
  return a;
}

/**
 * Partition one block-quant tensor into sequential, whole-source-block ranges. Non-final boundaries
 * are aligned to four bytes so every eligible range can be filled directly into a u32 GPU upload;
 * an intrinsically unaligned tensor tail remains a valid buffered chunk. `maxSourceBytes` can
 * lower the 64 MiB limit for a single read.
 */
export function planBlockQuantSourceChunks(
  type: number,
  elementCount: number,
  byteLength: number,
  maxSourceBytes = TRANSCODE_BATCH_MAX_SOURCE_BYTES,
): BlockQuantSourceChunk[] {
  if (!Number.isSafeInteger(elementCount) || elementCount <= 0) {
    throw new Error(`Invalid block-quant element count ${elementCount}`);
  }
  if (!Number.isSafeInteger(byteLength) || byteLength <= 0) {
    throw new Error(`Invalid block-quant byte length ${byteLength}`);
  }
  if (!Number.isSafeInteger(maxSourceBytes) || maxSourceBytes <= 0) {
    throw new Error(`Invalid block-quant chunk byte cap ${maxSourceBytes}`);
  }
  const cap = Math.min(maxSourceBytes, TRANSCODE_BATCH_MAX_SOURCE_BYTES);
  const [blockElements, blockBytes] = ggmlBlockLayout(type);
  const outputBlocksPerSource = blockElements / Q4_0_BLOCK_ELEMENTS;
  if (!Number.isInteger(outputBlocksPerSource)) {
    throw new Error(`GGML type ${type} source block cannot form whole ${Q4_0_BLOCK_ELEMENTS}-element output blocks`);
  }
  if (elementCount % blockElements !== 0) {
    throw new Error(`GGML type ${type} element count ${elementCount} is not divisible by source block ${blockElements}`);
  }
  const sourceBlocks = elementCount / blockElements;
  const expectedBytes = sourceBlocks * blockBytes;
  if (expectedBytes !== byteLength) {
    throw new Error(`GGML type ${type} byte length ${byteLength} does not match expected ${expectedBytes}`);
  }

  // A group of this many whole source blocks has a 4-byte size, hence leaves the next range aligned.
  const alignmentBlocks = 4 / gcd(blockBytes, 4);
  const blocksWithinCap = Math.floor(cap / blockBytes);
  const alignedBlocksWithinCap = blocksWithinCap - (blocksWithinCap % alignmentBlocks);
  if (alignedBlocksWithinCap <= 0 && sourceBlocks > blocksWithinCap) {
    throw new Error(
      `GGML type ${type} source block cannot form a 4-byte-aligned chunk within ${cap} bytes`,
    );
  }

  const chunks: BlockQuantSourceChunk[] = [];
  let sourceBlockBegin = 0;
  while (sourceBlockBegin < sourceBlocks) {
    const remaining = sourceBlocks - sourceBlockBegin;
    const sourceBlockCount = remaining <= blocksWithinCap ? remaining : alignedBlocksWithinCap;
    const relBegin = sourceBlockBegin * blockBytes;
    const relEnd = relBegin + sourceBlockCount * blockBytes;
    chunks.push({
      relBegin,
      relEnd,
      outputBlockBegin: sourceBlockBegin * outputBlocksPerSource,
      outputBlockCount: sourceBlockCount * outputBlocksPerSource,
      directMappable: relBegin % 4 === 0 && relEnd % 4 === 0,
    });
    sourceBlockBegin += sourceBlockCount;
  }
  return chunks;
}
