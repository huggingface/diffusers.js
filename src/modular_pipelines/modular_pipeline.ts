import { factoryOptions, pipelineClassOf } from "../loaders/hub.ts";
import type { ForCheckpoint } from "../loaders/registry.ts";
import type { PipelineAvailability } from "../pipelines/availability.ts";
import { MODULAR } from "../pipelines/registry.ts";

type Modular = typeof MODULAR;
type ModularClasses = { [Name in keyof Modular]: Modular[Name]["prototype"] };

/** Any pipeline `ModularPipeline.from_pretrained` loads; `instanceof` tells them apart. */
export type AnyModularPipeline = ModularClasses[keyof ModularClasses];

/** What `ModularPipeline.from_pretrained` resolves to: for a supported repo id written as a literal,
 *  that checkpoint's modular pipeline; for any other string, one to tell apart with `instanceof`. */
export type ModularPipelineOf<Id extends string> = ForCheckpoint<Id, ModularClasses>;

type ModularOptions = { [Name in keyof Modular]: NonNullable<Parameters<Modular[Name]["from_pretrained"]>[1]> };

/** `ModularPipeline.from_pretrained`'s options: for a supported repo id written as a literal, those
 *  of that checkpoint's modular pipeline; for any other string, those of any of them. */
export type ModularPipelineOptionsOf<Id extends string> = ForCheckpoint<Id, ModularOptions>;

async function modularClass(path: string, options: ModularOptions[keyof ModularOptions] = {}) {
  const className = await pipelineClassOf(path, options, MODULAR);
  if (typeof className === "string" && Object.hasOwn(MODULAR, className)) return MODULAR[className as keyof Modular];
  throw new Error(`${path} is a ${String(className)}, which has no supported modular pipeline`);
}

export class ModularPipeline {
  private constructor() {}

  /** Resolve the modular pipeline and report whether the device supports the checkpoint. */
  static async checkAvailability(path: string, options: { revision?: string; gguf_file?: string } = {}): Promise<PipelineAvailability> {
    try {
      const pipeline = await modularClass(path, options);
      return await pipeline.checkAvailability(path, options);
    } catch (error) {
      return { ok: false, reason: error instanceof Error ? error.message : String(error) };
    }
  }

  static async from_pretrained<Id extends string>(path: Id, options?: ModularPipelineOptionsOf<Id>): Promise<ModularPipelineOf<Id>> {
    const load = factoryOptions(options);
    const pipeline = await modularClass(path, load);
    return pipeline.from_pretrained(path, load) as Promise<ModularPipelineOf<Id>>;
  }

  static [Symbol.hasInstance](value: unknown): boolean {
    return Object.values(MODULAR).some((modular) => value instanceof modular);
  }
}
