// Qwen-Image 2.1 uses the language model from Qwen3-VL-8B-Instruct.
// The first file of the first repository is the default.
const QWEN3_VL_8B_GGUF = [{
  repo: "unsloth/Qwen3-VL-8B-Instruct-GGUF",
  files: ["UD-Q4_K_XL", "UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_M", "Q2_K", "UD-IQ3_XXS", "Q2_K_L", "UD-Q2_K_XL",
    "Q3_K_S", "Q3_K_M", "UD-Q3_K_XL", "IQ4_XS", "IQ4_NL", "Q4_0", "Q4_K_S", "Q4_K_M", "Q4_1", "Q5_K_S", "Q5_K_M",
    "UD-Q5_K_XL", "Q6_K", "UD-Q6_K_XL", "Q8_0", "UD-Q8_K_XL", "BF16"].map((quant) => `Qwen3-VL-8B-Instruct-${quant}.gguf`),
}, {
  repo: "Qwen/Qwen3-VL-8B-Instruct-GGUF",
  files: ["Q4_K_M", "Q8_0", "F16"].map((quant) => `Qwen3VL-8B-Instruct-${quant}.gguf`),
}] as const;

// List the default denoiser first. F16 would expand to 28 GB of float32 weights.
const qwenImage21Quants = (prefix: string): [string, ...string[]] =>
  ["Q4_K_M", "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_XL", "Q4_K_S", "Q5_K_S", "Q5_K_M", "Q6_K", "Q6_K_XL", "Q8_0"]
    .map((quant) => `${prefix}-${quant}.gguf`) as [string, ...string[]];

const TURBO = "Qwen/Qwen-Image-2.1-Turbo";

export const checkpoints = {
  [TURBO]: { kind: "pipeline", pipeline: "QwenImage21Pipeline" },
  "Qwen/Qwen-Image-2.1": { kind: "pipeline", pipeline: "QwenImage21Pipeline" },
  "unsloth/Qwen-Image-2.1-Turbo-GGUF": {
    kind: "pipeline", pipeline: "QwenImage21Pipeline", base: TURBO,
    gguf: qwenImage21Quants("qwen-image-2.1-turbo"), text_encoder_gguf: QWEN3_VL_8B_GGUF,
  },
  "unsloth/Qwen-Image-2.1-GGUF": {
    kind: "pipeline", pipeline: "QwenImage21Pipeline", base: "Qwen/Qwen-Image-2.1",
    gguf: qwenImage21Quants("qwen-image-2.1"), text_encoder_gguf: QWEN3_VL_8B_GGUF,
    // Turbo ships the same text encoder and processor, and the base VAE cast to BF16, so one
    // download serves both checkpoints. The scheduler and denoiser config stay the base's.
    components: { text_encoder: TURBO, vae: TURBO, processor: TURBO },
  },
  "linoyts/Qwen-Image-2.1-DMD2-2steps": {
    kind: "lora", pipeline: "QwenImage21Pipeline",
    weight_names: ["pytorch_lora_weights.safetensors", "pytorch_lora_weights_v1_5.safetensors"],
  },
  // One step at sigma 1, without guidance.
  "linoyts/Qwen-Image-2.1-DMD2-1step": {
    kind: "lora", pipeline: "QwenImage21Pipeline",
    weight_names: ["qwen21_1step_dual_critic.safetensors", "qwen21_1step_dual_critic_warmstart.safetensors"],
  },
  // The number of steps in a file's name is the only one it supports, with its own sigmas and no guidance.
  "PrunaAI/P-Q-Image-2.1": {
    kind: "lora", pipeline: "QwenImage21Pipeline",
    weight_names: ["p_q_image_2.1_6_steps_v0.2.safetensors", "p_q_image_2.1_6_steps_upsampled_v0.2.safetensors",
      "p_q_image_2.1_8_steps_v0.1.safetensors", "p_q_image_2.1_5_steps_v0.1.safetensors"],
    revision: "b479282ea5ca0d17eb8b415bc09c1394dc29f6c5",
  },
  // The 6- and 8-step adapters run on top of P-Q-Image-2.1's, the default on the base model.
  "PrunaAI/P-Q-Image-2.1-Remove-Object": {
    kind: "lora", pipeline: "QwenImage21Pipeline",
    weight_names: ["p_q_image_2.1_remove_object_base_v0.1.safetensors", "p_q_image_2.1_remove_object_6_steps_v0.1.safetensors",
      "p_q_image_2.1_remove_object_8_steps_v0.1.safetensors"],
    revision: "7394b745965c014f0e4c8d613992f6e2d8591523",
  },
  // As above, and the turbo adapter runs on Qwen-Image-2.1-Turbo.
  "PrunaAI/P-Q-Image-2.1-Outpaint": {
    kind: "lora", pipeline: "QwenImage21Pipeline",
    weight_names: ["p_q_image_2.1_outpaint_base_v0.1.safetensors", "p_q_image_2.1_outpaint_6_steps_v0.2.safetensors",
      "p_q_image_2.1_outpaint_8_steps_v0.2.safetensors", "p_q_image_2.1_outpaint_turbo_v0.2.safetensors"],
    revision: "e292b13ea282a014378690341719b143bbc6ec9c",
  },
  "ausboss/Qwen-Image-2.1-Consistency-LoRA": {
    kind: "lora", pipeline: "QwenImage21Pipeline",
    weight_names: ["qwen-image-2.1-consistency.safetensors", "qwen-image-2.1-consistency-2000.safetensors"],
    revision: "58897a02f4f60f88376eab5676738dd45e5ed1a2",
  },
  "prithivMLmods/Qwen-Image-2.1-Natural-Exposure-LoRA": {
    kind: "lora", pipeline: "QwenImage21Pipeline", weight_names: ["Qwen-Image-2.1-Natural-Exposure-LoRA-4000.safetensors"],
    revision: "382d066d079854a86c9513f3c5a4026ada21ddbe",
  },
  "gribbliest/qwen-image-2.1-qma-camera-angles": {
    kind: "lora", pipeline: "QwenImage21Pipeline", weight_names: ["qwen-image-2.1-qma-camera-angles.safetensors"],
    revision: "13007eec2648c09529e930164c2ccc9c8c12428c",
  },
  "madebyollin/taeqi2_1": { kind: "vae", pipeline: "QwenImage21Pipeline", weight_names: ["taeqi2_1.safetensors", "taeqi2_1_tinier.safetensors"] },
} as const;
