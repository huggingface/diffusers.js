import assert from "node:assert/strict";
import test from "node:test";
import { wanRopeTables } from "../src/models/wan/wan-transformer.ts";

test("Wan rotary tables match per-token angles in frame, row, column order", () => {
  const frames = 3, height = 4, width = 5;
  // The 128 lanes split unevenly. The frame receives the extra pair.
  const { cos, sin } = wanRopeTables(frames, height, width, 128);
  let at = 0;
  for (let f = 0; f < frames; ++f) for (let h = 0; h < height; ++h) for (let w = 0; w < width; ++w) {
    for (const [position, dim] of [[f, 44], [h, 42], [w, 42]]) {
      for (let j = 0; j < dim; j += 2) {
        const angle = position * (1 / Math.pow(10000, j / dim));
        assert.equal(cos[at], Math.fround(Math.cos(angle)));
        assert.equal(sin[at], Math.fround(Math.sin(angle)));
        ++at;
      }
    }
  }
  assert.equal(cos.length, at);
  assert.equal(sin.length, at);
});
