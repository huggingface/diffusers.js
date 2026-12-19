// Decoder shapes and embedding names shared by Qwen3 and Qwen3-VL.

export interface Qwen3Config {
  readonly vocab_size: number;
  readonly hidden_size: number;
  readonly intermediate_size: number;
  readonly num_attention_heads: number;
  readonly num_key_value_heads: number;
  readonly head_dim: number;
  readonly num_hidden_layers: number;
  readonly rope_theta: number;
  readonly rms_norm_eps: number;
}

/** Names of a Qwen3-style layer's attention weights below `self_attn`. */
export interface Qwen3AttentionNames {
  readonly q: string; readonly k: string; readonly v: string; readonly o: string;
  readonly qNorm: string; readonly kNorm: string;
}
/** transformers' Qwen3 names. */
export const QWEN3_ATTENTION: Qwen3AttentionNames = { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj", qNorm: "q_norm", kNorm: "k_norm" };

/** Qwen3 decoder layers [first, end). Checkpoints may quantize the projections independently of the norms. */
export function qwen3LayerShapes(prefix: string,
  c: Pick<Qwen3Config, "hidden_size" | "intermediate_size" | "num_attention_heads" | "num_key_value_heads" | "head_dim">,
  first: number, end: number, names = QWEN3_ATTENTION) {
  // The attention width can differ from the hidden size.
  const h = c.hidden_size, hd = c.head_dim;
  const q = c.num_attention_heads * hd, kv = c.num_key_value_heads * hd, inter = c.intermediate_size;
  const norms: Record<string, readonly [number]> = {}, projections: Record<string, readonly [number, number]> = {};
  for (let i = first; i < end; ++i) {
    const p = `${prefix}.${i}`, attn = `${p}.self_attn`;
    norms[`${p}.input_layernorm.weight`] = [h];
    norms[`${p}.post_attention_layernorm.weight`] = [h];
    norms[`${attn}.${names.qNorm}.weight`] = [hd];
    norms[`${attn}.${names.kNorm}.weight`] = [hd];
    projections[`${attn}.${names.q}.weight`] = [q, h];
    projections[`${attn}.${names.k}.weight`] = [kv, h];
    projections[`${attn}.${names.v}.weight`] = [kv, h];
    projections[`${attn}.${names.o}.weight`] = [h, q];
    projections[`${p}.mlp.gate_proj.weight`] = [inter, h];
    projections[`${p}.mlp.up_proj.weight`] = [inter, h];
    projections[`${p}.mlp.down_proj.weight`] = [h, inter];
  }
  return { norms, projections };
}

// Qwen3VLForConditionalGeneration wraps Qwen3VLModel under `model`.
export const QWEN3_VL_BASE_EMBEDDING = "language_model.embed_tokens.weight";
export const QWEN3_VL_TEXT_EMBEDDING = `model.${QWEN3_VL_BASE_EMBEDDING}`;
