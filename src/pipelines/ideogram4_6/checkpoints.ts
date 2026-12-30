export const checkpoints = {
  // The bitsandbytes NF4 quantization of the denoiser and text encoder, which a browser can hold.
  "ideogram-ai/Ideogram-4.6-dev-nf4": { kind: "pipeline", pipeline: "Ideogram46Pipeline" },
  // Two steps of the pipeline's own schedule, without guidance.
  "linoyts/Ideogram-4.6-dev-DMD2-2steps": { kind: "lora", pipeline: "Ideogram46Pipeline", weight_names: ["pytorch_lora_weights.safetensors"] },
  "ausboss/Ideogram-4.6-Dev-Outpaint-LoRA": {
    kind: "lora", pipeline: "Ideogram46Pipeline", weight_names: ["ideogram-4.6-dev-outpaint.safetensors"],
    revision: "7eee6039e254ba9fb2556d18899e59a52d6c93b9",
  },
  "siraxe/FUSION_ideogram_4.6": {
    kind: "lora", pipeline: "Ideogram46Pipeline", weight_names: ["IG46_FUSION_v0.1.safetensors"],
    revision: "5d7278e833eb93a53bf3540aa25598399ad7cfa7",
  },
  "Mayradai/ID4.6_Upscale_lora": {
    kind: "lora", pipeline: "Ideogram46Pipeline", weight_names: ["ID4.6_Up_lora.safetensors"],
    revision: "77b2282c12e0a1102a1b9784c17119142e34b9a1",
  },
} as const;
