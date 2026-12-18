import type { GGUFTensorIndex } from "../../utils/gguf/reader.ts";
import { sameShape } from "../../utils/tensor.ts";
import { PACK_LAYOUTS } from "../../loaders/gguf-pack.ts";
import { checkGgufEntry, GGUF_EMBEDDING, type GgufWeightMap } from "../../loaders/gguf-weights.ts";
import { qwen3VLDecoderShapes, type Qwen3VLTextConfig } from "../text_encoders/qwen3_vl.ts";

/** GGUF stores the gate rows first, then the up projection, regardless of declaration order. */
export function qwenImage21GgufMap(source: GGUFTensorIndex, shapes: Readonly<Record<string, readonly number[]>>): GgufWeightMap {
  const mapped: GgufWeightMap = new Map();
  for (const [name, shape] of Object.entries(shapes)) {
    const prefix = /^(.+\.img_mlp)\.(?:gate_layer|proj)\.weight$/.exec(name)?.[1];
    if (!prefix) {
      const key = `model.diffusion_model.${name}`;
      checkGgufEntry(source, key, shape, "Qwen");
      mapped.set(key, [name]);
      continue;
    }
    const key = `model.diffusion_model.${prefix}.gate_up.weight`;
    if (mapped.has(key)) continue;
    const gate = `${prefix}.gate_layer.weight`, up = `${prefix}.proj.weight`;
    if (shape.length !== 2 || !shapes[gate] || !shapes[up] || !sameShape(shapes[gate], shapes[up])) {
      throw new Error(`Qwen GGUF ${key}: expected matching gate and up projections`);
    }
    const [rows, width] = shape;
    const info = checkGgufEntry(source, key, [2 * rows, width], "Qwen");
    if (!PACK_LAYOUTS.has(info.type)) throw new Error(`Qwen GGUF ${key}: dense fused gate/up is not supported`);
    mapped.set(key, [gate, up]);
  }
  return mapped;
}

const TEXT_LAYER_NAMES = {
  input_layernorm: "attn_norm", post_attention_layernorm: "ffn_norm",
  "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
  "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
  "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
};

/** Validate the full text checkpoint. The host reads embedding rows, so only decoder weights upload. */
export function qwenTextGgufMap(source: GGUFTensorIndex, text: Qwen3VLTextConfig): GgufWeightMap {
  if (source.metadata["general.architecture"] !== "qwen3vl") throw new Error("Qwen-Image text GGUF must have qwen3vl architecture");
  checkGgufEntry(source, GGUF_EMBEDDING, [text.vocab_size, text.hidden_size], "Qwen", "embedding");
  const mapped: GgufWeightMap = new Map();
  const shapes = qwen3VLDecoderShapes(text);
  for (let i = 0; i < text.num_hidden_layers; ++i) {
    for (const [layer, suffix] of Object.entries(TEXT_LAYER_NAMES)) {
      const name = `model.language_model.layers.${i}.${layer}.weight`, key = `blk.${i}.${suffix}.weight`;
      checkGgufEntry(source, key, shapes[name], "Qwen");
      mapped.set(key, [name]);
    }
  }
  return mapped;
}
