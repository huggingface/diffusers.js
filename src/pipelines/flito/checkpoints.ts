export const checkpoints = {
  // The generator distilled to one step. Its checkpoint also holds the RGBA patch encoder and the latent decoders; the
  // image backbone and the sparse-structure decoder are the public weights it was trained against.
  // The pinned revision holds the checkpoint as safetensors, in half precision but for its small tensors.
  "apple/FLiTo": {
    kind: "pipeline", pipeline: "FLiToPipeline",
    transformer: { revision: "8b58a07bd11ba7c484c7eacc0efd3e80652d91b3", variant: "fp16" },
    components: { image_encoder: "facebook/dinov2-with-registers-large", structure_decoder: "microsoft/TRELLIS-image-large" },
  },
} as const;
