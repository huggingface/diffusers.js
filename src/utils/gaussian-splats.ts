// The pipelines' 3D output type: a set of 3D Gaussians with spherical-harmonic color, in the
// conventions of 3D Gaussian Splatting, and its PLY file for splat viewers.
import { isNodeRuntime } from "./platform.ts";
import { toArrayBuffer } from "./io/bytes.ts";
import { writeFile } from "./io/file-io.ts";
import { downloadBlob } from "./raw-image.ts";

export interface GaussianSplatsData {
  /** Centers, `[count, 3]` xyz. */
  readonly positions: Float32Array;
  /** Unit quaternions, `[count, 4]`, real part first. */
  readonly rotations: Float32Array;
  /** Standard deviations along each Gaussian's own axes, `[count, 3]`. */
  readonly scales: Float32Array;
  /** Opacities before the sigmoid, `[count]`. */
  readonly opacity_logits: Float32Array;
  /** Spherical-harmonic color coefficients, `[count, coefficients, 3]` RGB: the constant term, then higher degrees. */
  readonly sh: Float32Array;
}

export class GaussianSplats implements GaussianSplatsData {
  readonly positions: Float32Array;
  readonly rotations: Float32Array;
  readonly scales: Float32Array;
  readonly opacity_logits: Float32Array;
  readonly sh: Float32Array;
  /** Number of Gaussians. */
  readonly count: number;
  /** Spherical-harmonic coefficients per color channel: `(degree + 1)^2`. */
  readonly sh_coefficients: number;

  constructor({ positions, rotations, scales, opacity_logits, sh }: GaussianSplatsData) {
    const count = opacity_logits.length, coefficients = count ? sh.length / (count * 3) : 1;
    if (positions.length !== count * 3 || rotations.length !== count * 4 || scales.length !== count * 3) {
      throw new Error(`Gaussian attributes disagree on the count: ${count} opacities, ${positions.length / 3} positions, `
        + `${rotations.length / 4} rotations, ${scales.length / 3} scales`);
    }
    if (!Number.isInteger(Math.sqrt(coefficients))) throw new Error(`${sh.length} color values are not (degree + 1)^2 RGB coefficients for ${count} Gaussians`);
    this.positions = positions;
    this.rotations = rotations;
    this.scales = scales;
    this.opacity_logits = opacity_logits;
    this.sh = sh;
    this.count = count;
    this.sh_coefficients = coefficients;
  }

  /** The Gaussians as a binary PLY file in the layout 3D Gaussian Splatting viewers read. */
  ply(): Uint8Array {
    const { count, sh_coefficients: coefficients } = this, rest = (coefficients - 1) * 3;
    const names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", ...Array.from({ length: rest }, (_, i) => `f_rest_${i}`),
      "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"];
    const header = new TextEncoder().encode(["ply", "format binary_little_endian 1.0", `element vertex ${count}`,
      ...names.map(name => `property float ${name}`), "end_header", ""].join("\n"));
    const out = new Uint8Array(header.length + count * names.length * 4), view = new DataView(out.buffer);
    out.set(header);
    let at = header.length;
    const put = (value: number) => {
      if (!Number.isFinite(value)) throw new Error("A Gaussian attribute is not finite");
      view.setFloat32(at, value, true);
      at += 4;
    };
    for (let i = 0; i < count; ++i) {
      for (let c = 0; c < 3; ++c) put(this.positions[i * 3 + c]!);
      at += 12; // Normals, which splats do not use, stay zero.
      const sh = i * coefficients * 3;
      for (let c = 0; c < 3; ++c) put(this.sh[sh + c]!);
      // Higher degrees are stored one color channel after another.
      for (let c = 0; c < 3; ++c) for (let k = 1; k < coefficients; ++k) put(this.sh[sh + k * 3 + c]!);
      put(this.opacity_logits[i]!);
      for (let c = 0; c < 3; ++c) put(Math.log(this.scales[i * 3 + c]!));
      for (let c = 0; c < 4; ++c) put(this.rotations[i * 4 + c]!);
    }
    return out;
  }

  /** The PLY file as a Blob. */
  async toBlob(): Promise<Blob> {
    return new Blob([toArrayBuffer(this.ply())], { type: "application/octet-stream" });
  }

  /** Save a PLY file using the file name from `path`. */
  async save(path: string): Promise<void> {
    if (isNodeRuntime()) return writeFile(path, this.ply());
    downloadBlob(await this.toBlob(), path.split("/").pop() || "gaussians.ply");
  }
}
