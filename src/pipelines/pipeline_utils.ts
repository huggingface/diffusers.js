import { factoryOptions, pipelineClassOf } from "../loaders/hub.ts";
import { SUPPORTED_MODELS, type ForCheckpoint } from "../loaders/registry.ts";
import type { PipelineAvailability } from "./availability.ts";
import { PIPELINES } from "./registry.ts";

type Pipelines = typeof PIPELINES;
type PipelineOptions = { [Name in keyof Pipelines]: NonNullable<Parameters<Pipelines[Name]["from_pretrained"]>[1]> };
type PipelineClasses = { [Name in keyof Pipelines]: Pipelines[Name]["prototype"] };

/** `DiffusionPipeline.from_pretrained`'s options: for a supported repo id written as a literal,
 *  those of that checkpoint's pipeline; for any other string, those of any of the pipelines. */
export type PipelineOptionsOf<Id extends string> = ForCheckpoint<Id, PipelineOptions>;

/** Any pipeline `DiffusionPipeline.from_pretrained` loads; tell them apart with `instanceof`. */
export type AnyDiffusionPipeline = PipelineClasses[keyof PipelineClasses];

/** What `DiffusionPipeline.from_pretrained` resolves to: for a supported repo id written as a
 *  literal, that checkpoint's pipeline (never, for a modular one); for any other string, a
 *  pipeline to tell apart with `instanceof`. */
export type PipelineOf<Id extends string> = ForCheckpoint<Id, PipelineClasses>;

async function pipelineClass(path: string, options: PipelineOptions[keyof PipelineOptions] = {}) {
  const className = await pipelineClassOf(path, options);
  if (typeof className === "string" && Object.hasOwn(PIPELINES, className)) return PIPELINES[className as keyof Pipelines];
  if (Object.values(SUPPORTED_MODELS).some(model => model.kind === "pipeline" && model.pipeline === className)) {
    throw new Error(`${path} is a modular pipeline: load it with ModularPipeline`);
  }
  throw new Error(`${path} is a ${String(className)}, which is not supported`);
}

export class DiffusionPipeline {
  private constructor() {}

  /** As in Diffusers, the pipeline the checkpoint's `model_index.json` names. */
  static async from_pretrained<Id extends string>(path: Id, options?: PipelineOptionsOf<Id>): Promise<PipelineOf<Id>> {
    const load = factoryOptions(options);
    const pipeline = await pipelineClass(path, load);
    return pipeline.from_pretrained(path, load) as Promise<PipelineOf<Id>>;
  }

  /** Resolve the pipeline and report whether the device supports the checkpoint. */
  static async checkAvailability(path: string, options: { revision?: string; gguf_file?: string } = {}): Promise<PipelineAvailability> {
    try {
      const pipeline = await pipelineClass(path, options);
      return await pipeline.checkAvailability(path, options);
    } catch (error) {
      return { ok: false, reason: error instanceof Error ? error.message : String(error) };
    }
  }

  /** As in Python, a pipeline `from_pretrained` loads is a DiffusionPipeline; a modular pipeline is not. */
  static [Symbol.hasInstance](value: unknown): boolean {
    return Object.values(PIPELINES).some((pipeline) => value instanceof pipeline);
  }
}
