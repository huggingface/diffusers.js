// FLUX.3 Klein prompt embeddings, as Diffusers' Flux3TextEncoderStep computes them: the prompt
// goes through Qwen3-VL's chat template, is right-padded to a multiple of 80 tokens (the padding
// is masked inside Qwen3-VL but the transformer attends to it, so the window size is part of the
// recipe), and the hidden states after layers 4, 8, ..., 32 are stacked per token.
//
// Padding takes position id 1, as in the transformers version FLUX.3 was trained with.
import { encodeQwen3VLTextStreamed, type Qwen3VLProcessor, type Qwen3VLTextConfig } from "../text_encoders/qwen3_vl.ts";
import type { ComponentWeightFiles } from "../../loaders/component-weights.ts";
import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import type { ResidentLayerGroups } from "../../loaders/resident-weights.ts";

/** `text_encoder_out_layers`: the `hidden_states` indices stacked into the prompt embedding. */
export const FLUX3_TEXT_OUT_LAYERS: readonly number[] = [4, 8, 12, 16, 20, 24, 28, 32];
/** The text window is the prompt's length rounded up to this many tokens. */
const FLUX3_TEXT_PAD_MULTIPLE = 80;
/** Layers streamed per group: one keeps the resident set small. */
export const FLUX3_TEXT_LAYERS_PER_GROUP = 1;

export function tokenizeFlux3Prompt(processor: Qwen3VLProcessor, prompt: string, maxSequenceLength = 8192) {
  if (!Number.isInteger(maxSequenceLength) || maxSequenceLength <= 0) throw new Error("max_sequence_length must be a positive integer");
  const { ids, padId } = processor.encodeUserMessage(prompt, maxSequenceLength);
  const padded = Math.min(Math.ceil(ids.length / FLUX3_TEXT_PAD_MULTIPLE) * FLUX3_TEXT_PAD_MULTIPLE, maxSequenceLength);
  const inputIds = new Uint32Array(padded).fill(padId);
  inputIds.set(ids);
  return { inputIds, realLength: ids.length };
}

type Flux3TokenizedPrompt = ReturnType<typeof tokenizeFlux3Prompt>;

/** Position ids: `0..realLength-1`, then 1 for every padding token, the same on all three MRoPE axes. */
export function flux3TextPositions(tokens: Flux3TokenizedPrompt): Int32Array {
  const seq = tokens.inputIds.length, positions = new Int32Array(3 * seq);
  for (let axis = 0; axis < 3; ++axis) {
    for (let i = 0; i < seq; ++i) positions[axis * seq + i] = i < tokens.realLength ? i : 1;
  }
  return positions;
}

/**
 * Write the selected hidden states into the caller's GPU tensor in
 * `[seq, FLUX3_TEXT_OUT_LAYERS.length * hidden]` order as the text encoder runs.
 */
export async function encodeFlux3Prompt(context: KernelContext, weights: ComponentWeightFiles, config: Qwen3VLTextConfig,
  tokens: Flux3TokenizedPrompt, output: KernelGpuTensor, embeddings: Float32Array,
  /** Keeps the layer groups for the next call; without it each group is destroyed once it has run. */
  resident?: ResidentLayerGroups<KernelGpuTensor>): Promise<void> {
  await encodeQwen3VLTextStreamed(context, weights, config, [{
    inputIds: tokens.inputIds, dropIndex: 0, embeddings, positions: flux3TextPositions(tokens), keyLimit: tokens.realLength,
  }], FLUX3_TEXT_LAYERS_PER_GROUP, { layers: FLUX3_TEXT_OUT_LAYERS, outputs: [output] }, resident);
}
