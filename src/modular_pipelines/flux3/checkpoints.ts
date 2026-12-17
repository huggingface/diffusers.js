export const checkpoints = {
  "unsloth/flux-3-image-klein-GGUF": {
    kind: "pipeline", pipeline: "Flux3DistilledModularPipeline", base: "unsloth/flux-3-image-klein",
    gguf: ["UD-Q4_K_XL", "UD-Q2_K_XL", "Q3_K_M", "UD-Q3_K_XL", "Q4_K_M", "Q5_K_M", "UD-Q5_K_XL", "Q6_K", "Q8_0", "BF16"]
      .map(quant => `flux-3-image-klein-${quant}.gguf`) as [string, ...string[]],
  },
  // Supply a GGUF denoiser with `gguf_file` for the base checkpoints: the
  // ungated copy, which the GGUF repo uses, and Black Forest Labs' gated original (the same files),
  // which needs a `token`.
  "unsloth/flux-3-image-klein": { kind: "pipeline", pipeline: "Flux3DistilledModularPipeline" },
  "black-forest-labs/flux-3-image-klein": { kind: "pipeline", pipeline: "Flux3DistilledModularPipeline" },
} as const;
