import { packTokens } from "../../utils/generator.ts";

/** FLUX.2 and FLUX.3 pack 2x2 latent patches into each image token. */
export function fluxImageGrid(height: number, width: number, vaeScale: number) {
  const tokenPixels = vaeScale * 2;
  if (!Number.isInteger(height) || !Number.isInteger(width) || height < tokenPixels || width < tokenPixels) {
    throw new Error(`height and width must be integers of at least ${tokenPixels}`);
  }
  const patchH = Math.floor(height / tokenPixels), patchW = Math.floor(width / tokenPixels);
  return { patchH, patchW, imageSeq: patchH * patchW };
}

interface Flux2PackedLatentsOptions {
  generator: { randn(count: number): Float32Array };
  grid: ReturnType<typeof fluxImageGrid>;
  latentChannels: number;
  /** Channel-major `[latentChannels * 4, patchH, patchW]` latents to use instead of drawing noise. */
  latents?: Float32Array | null;
}

export type Flux2PackedLatents = ReturnType<typeof makeFlux2PackedLatents>;

export function makeFlux2PackedLatents({ generator, grid, latentChannels, latents }: Flux2PackedLatentsOptions) {
  if (!Number.isInteger(latentChannels) || latentChannels <= 0) throw new Error("latentChannels must be a positive integer");
  const { patchH, patchW, imageSeq } = grid;
  const patchedC = latentChannels * 4;
  if (latents && latents.length !== imageSeq * patchedC) throw new Error(`latents must hold ${patchedC} x ${patchH} x ${patchW} values`);
  return {
    ...grid,
    values: packTokens(latents ?? generator.randn(patchedC * imageSeq), patchedC, imageSeq),
    shape: [imageSeq, patchedC] as [number, number],
    patchedC,
    latentH: patchH * 2,
    latentW: patchW * 2,
  };
}
