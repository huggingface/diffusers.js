import assert from "node:assert/strict";
import test from "node:test";
import { setImmediate } from "node:timers/promises";
import { ResidentLayerGroups } from "../src/loaders/resident-weights.ts";
import { StreamedPipeline } from "../src/pipelines/streamed-pipeline.ts";

class TestPipeline extends StreamedPipeline {
  layers = this.resident("text_encoder", new ResidentLayerGroups());
}

test("disposal waits for text layers still uploading when CPU offload started", async () => {
  const pipe = new TestPipeline({});
  const upload = Promise.withResolvers();
  const { loadLayers } = pipe.layers.stream(() => upload.promise);
  const original = loadLayers(0, 1);
  assert.equal(loadLayers(0, 1), original);

  pipe.enable_model_cpu_offload();
  assert.ok(pipe.layers.empty);
  const events = [];
  const disposal = pipe.dispose().then(() => events.push("disposed"));
  await setImmediate();
  upload.resolve({ weight: { destroy: () => events.push("freed") } });
  await disposal;
  assert.deepEqual(events, ["freed", "disposed"]);
});

test("a failed tensor release does not skip siblings or hide the error from disposal", async () => {
  const pipe = new TestPipeline({});
  const failure = new Error("destroy failed");
  const freed = [];
  const { loadLayers } = pipe.layers.stream(async first => ({
    weight: { destroy() { if (first === 0) throw failure; } },
    bias: { destroy() { freed.push(first); } },
  }));
  await loadLayers(0, 1);
  await loadLayers(1, 2);

  pipe.enable_model_cpu_offload();
  await setImmediate();
  await assert.rejects(pipe.dispose(), error => error === failure);
  assert.deepEqual(freed, [0, 1]);
});

test("a rejected upload does not invalidate its replacement or fail disposal", async () => {
  const layers = new ResidentLayerGroups();
  const upload = Promise.withResolvers();
  const first = layers.stream(() => upload.promise).loadLayers(0, 1);
  void layers.release();
  let releases = 0;
  const replacement = layers.stream(async () => ({ weight: { destroy() { ++releases; } } }));
  const second = replacement.loadLayers(0, 1);
  upload.reject(new Error("upload failed"));
  await assert.rejects(first, /upload failed/);
  assert.equal(replacement.loadLayers(0, 1), second);
  await layers.release();
  await layers.release();
  assert.equal(releases, 1);
});
