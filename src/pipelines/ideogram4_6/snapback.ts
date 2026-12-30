/** Diffusers' `diff_snapback`: an edit keeps the reference's own pixels wherever it did not change them.
 *  OpenCV's steps are reproduced on the CPU; only its table-driven Lab conversion is replaced, by the formula. */

const CHANGE_THRESHOLD = 15;
const BLUR = 8;
const FEATHER = 60;

const f32 = Math.fround;

/** `cv2.GaussianBlur(plane, (0, 0), sigma)` of a float32 plane, reflecting at the borders without repeating the edge. */
function gaussianBlur(plane: Float32Array, width: number, height: number, sigma: number): Float32Array {
  const radius = Math.round(sigma * 8 + 1) >> 1;
  const weights = Float64Array.from({ length: 2 * radius + 1 }, (_, i) => Math.exp(-((i - radius) ** 2) / (2 * sigma * sigma)));
  const total = weights.reduce((sum, w) => sum + w, 0);
  const kernel = Float32Array.from(weights, w => w / total);
  const reflect = (i: number, size: number): number => {
    const period = Math.max(1, 2 * (size - 1)), j = ((i % period) + period) % period;
    return j < size ? j : period - j;
  };
  const rows = new Float32Array(plane.length), out = new Float32Array(plane.length), line = new Float32Array(width + 2 * radius);
  for (let y = 0; y < height; ++y) {
    for (let x = -radius; x < width + radius; ++x) line[x + radius] = plane[y * width + reflect(x, width)]!;
    for (let x = 0; x < width; ++x) {
      let sum = line[x + radius]! * kernel[radius]!;
      for (let k = 0; k < radius; ++k) sum += (line[x + k]! + line[x + 2 * radius - k]!) * kernel[k]!;
      rows[y * width + x] = sum;
    }
  }
  for (let y = 0; y < height; ++y) {
    const to = y * width;
    for (let x = 0; x < width; ++x) out[to + x] = rows[to + x]! * kernel[radius]!;
    for (let k = 0; k < radius; ++k) {
      const above = reflect(y + k - radius, height) * width, below = reflect(y + radius - k, height) * width, w = kernel[k]!;
      for (let x = 0; x < width; ++x) out[to + x]! += (rows[above + x]! + rows[below + x]!) * w;
    }
  }
  return out;
}

/** `cv2.distanceTransform(1 - core, DIST_L2, 5)`: each pixel's distance to the core along steps of 1, 1.4 and
 *  2.1969 pixels, in OpenCV's 16-bit fixed point. */
function distanceTo(core: Uint8Array, width: number, height: number): Float32Array {
  const [hv, diagonal, long] = [1, 1.4, 2.1969].map(d => Math.round(d * 65536)) as [number, number, number];
  const stride = width + 4, FAR = 2 ** 31;
  const distance = new Uint32Array(stride * (height + 4)).fill(FAR);
  // The neighbours already visited by a raster scan; the scan back reads their mirror images.
  const steps = [-2 * stride - 1, -2 * stride + 1, -stride - 2, -stride - 1, -stride, -stride + 1, -stride + 2, -1];
  const costs = [long, long, long, diagonal, hv, diagonal, long, hv];
  const relax = (at: number, sign: 1 | -1): void => {
    let best = distance[at]!;
    for (let i = 0; i < 8; ++i) {
      const through = distance[at + sign * steps[i]!]! + costs[i]!;
      if (through < best) best = through;
    }
    distance[at] = best;
  };
  for (let y = 0; y < height; ++y) {
    for (let x = 0; x < width; ++x) {
      const at = (y + 2) * stride + x + 2;
      if (core[y * width + x]) distance[at] = 0;
      else relax(at, 1);
    }
  }
  const out = new Float32Array(width * height);
  for (let y = height - 1; y >= 0; --y) {
    for (let x = width - 1; x >= 0; --x) {
      const at = (y + 2) * stride + x + 2;
      relax(at, -1);
      out[y * width + x] = distance[at]! / 65536;
    }
  }
  return out;
}

/** The pixels `cv2.dilate` adds to the core with a `MORPH_ELLIPSE` of this radius. */
function ringAround(core: Uint8Array, width: number, height: number, radius: number): Uint8Array {
  const reach = Array.from({ length: 2 * radius + 1 }, (_, i) => Math.round(Math.sqrt(radius * radius - (i - radius) ** 2)));
  // Each run of core pixels covers a span of every row in range: count the spans that open and close at each pixel.
  const edges = new Int32Array((width + 1) * height), ring = new Uint8Array(core.length);
  for (let y = 0; y < height; ++y) {
    for (let x = 0, start = 0; x < width; ++x) {
      if (!core[y * width + x]) continue;
      if (x === 0 || !core[y * width + x - 1]) start = x;
      if (x + 1 < width && core[y * width + x + 1]) continue;
      for (let row = Math.max(0, y - radius); row <= Math.min(height - 1, y + radius); ++row) {
        const spread = reach[row - y + radius]!, at = row * (width + 1);
        edges[at + Math.max(0, start - spread)]! += 1;
        edges[at + Math.min(width, x + 1 + spread)]! -= 1;
      }
    }
  }
  for (let y = 0; y < height; ++y) {
    for (let x = 0, open = 0; x < width; ++x) {
      open += edges[y * (width + 1) + x]!;
      if (open && !core[y * width + x]) ring[y * width + x] = 1;
    }
  }
  return ring;
}

type Triple = [number, number, number];
const LINEAR = Float64Array.from({ length: 256 }, (_, i) => i <= 0.04045 * 255 ? i / 255 / 12.92 : ((i / 255 + 0.055) / 1.055) ** 2.4);

/** sRGB bytes to CIE Lab under D65, with OpenCV's constants. */
function toLab(rgb: Uint8Array, at: number, out: Triple): void {
  const r = LINEAR[rgb[at]!]!, g = LINEAR[rgb[at + 1]!]!, b = LINEAR[rgb[at + 2]!]!;
  const f = (v: number) => v > 0.008856 ? Math.cbrt(v) : 7.787 * v + 16 / 116;
  const x = f((0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456);
  const y = f(0.212671 * r + 0.715160 * g + 0.072169 * b);
  const z = f((0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754);
  out[0] = 116 * y - 16;
  out[1] = 500 * (x - y);
  out[2] = 200 * (y - z);
}

function fromLab([l, a, b]: Triple, out: Triple): void {
  const fy = (l + 16) / 116;
  const cube = (f: number) => f > 6 / 29 ? f * f * f : (f - 16 / 116) / 7.787;
  const x = 0.950456 * cube(fy + a / 500), y = cube(fy), z = 1.088754 * cube(fy - b / 200);
  const byte = (linear: number) => {
    const v = Math.min(Math.max(linear, 0), 1);
    return Math.round(255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055));
  };
  out[0] = byte(3.240479 * x - 1.537150 * y - 0.498535 * z);
  out[1] = byte(-0.969256 * x + 1.875991 * y + 0.041556 * z);
  out[2] = byte(0.055648 * x - 0.204043 * y + 1.057311 * z);
}

/** Restore the RGB pixels of `output` that the edit did not change from `reference`, an image of the same size. */
export function diffSnapback(output: Uint8Array, reference: Uint8Array, width: number, height: number): Uint8Array {
  const pixels = width * height;
  const difference = new Float32Array(pixels);
  for (let i = 0; i < pixels; ++i) {
    difference[i] = (Math.abs(output[3 * i]! - reference[3 * i]!) + Math.abs(output[3 * i + 1]! - reference[3 * i + 1]!)
      + Math.abs(output[3 * i + 2]! - reference[3 * i + 2]!)) / 3;
  }
  const blurred = gaussianBlur(difference, width, height, BLUR), core = new Uint8Array(pixels);
  for (let i = 0; i < pixels; ++i) if (blurred[i]! >= CHANGE_THRESHOLD) core[i] = 1;
  const distance = distanceTo(core, width, height);

  // Match the edit's color to the reference around the change.
  const ring = ringAround(core, width, height, FEATHER);
  const shift: Triple = [0, 0, 0], mine: Triple = [0, 0, 0], theirs: Triple = [0, 0, 0];
  let count = 0;
  for (let i = 0; i < pixels; ++i) {
    if (!ring[i]) continue;
    ++count;
    toLab(output, 3 * i, mine);
    toLab(reference, 3 * i, theirs);
    for (let c = 0; c < 3; ++c) shift[c]! += theirs[c]! - mine[c]!;
  }
  const matched = count > 50;

  const out = reference.slice(), edited: Triple = [0, 0, 0];
  for (let i = 0; i < pixels; ++i) {
    if (distance[i]! >= FEATHER) continue;
    const near = f32(1 - f32(distance[i]! / FEATHER));
    const a = f32(f32(near * near) * f32(3 - f32(2 * near)));
    if (matched) {
      toLab(output, 3 * i, mine);
      for (let c = 0; c < 3; ++c) mine[c]! += shift[c]! / count;
      fromLab(mine, edited);
    } else for (let c = 0; c < 3; ++c) edited[c] = output[3 * i + c]!;
    // Diffusers blends in float32 and truncates to 8 bits.
    for (let c = 0; c < 3; ++c) out[3 * i + c] = f32(f32(reference[3 * i + c]! * f32(1 - a)) + f32(edited[c]! * a));
  }
  return out;
}
