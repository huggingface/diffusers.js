import assert from "node:assert/strict";
import test from "node:test";
import { denoise, denoiseEuler } from "../src/pipelines/callable.ts";

const sample = { size: 1, write: () => assert.fail("unexpected latent write") };
const schedule = {
  timesteps: Float32Array.of(1),
  sigmas: Float32Array.of(1, 0),
  stepCpu: prediction => prediction,
};

for (const [name, run] of [
  ["CPU scheduler", options => denoise(null, options, schedule, Float32Array.of(0), async x => x)],
  ["Euler", options => denoiseEuler(null, options, schedule, sample, async () => {})],
  ["Euler with deferred write", options => denoiseEuler(null, {
    callback_on_step_end: () => ({ latents: Float32Array.of(1) }), ...options,
  }, schedule, sample, async () => {}, { deferFinalWrite: true })],
]) {
  test(`${name} rejects when the last step callback aborts before returning latents`, async () => {
    const controller = new AbortController();
    const reason = new Error("cancelled");
    await assert.rejects(run({
      signal: controller.signal,
      async callback_on_step_end() {
        controller.abort(reason);
        return { latents: Float32Array.of(1) };
      },
      progress_callback: () => assert.fail("unexpected progress after cancellation"),
    }), error => error === reason);
  });

  test(`${name} rejects when the final progress callback aborts`, async () => {
    const controller = new AbortController();
    const reason = new Error("cancelled");
    await assert.rejects(run({
      signal: controller.signal,
      progress_callback(stage, step, total) {
        if (stage === "denoise" && step === total) controller.abort(reason);
      },
    }), error => error === reason);
  });
}

test("Euler still returns the deferred latents when the final step completes", async () => {
  const latents = Float32Array.of(42);
  const result = await denoiseEuler(null, {
    signal: new AbortController().signal,
    callback_on_step_end: () => ({ latents }),
  }, schedule, sample, async () => {}, { deferFinalWrite: true });
  assert.equal(result, latents);
});
