import { LoraAdapters } from "../loaders/lora-adapters.ts";
import type { LoraAdapter } from "../loaders/lora-weights.ts";
import { StreamedPipeline, type StreamedComponent, type StreamedLoadOptions } from "./streamed-pipeline.ts";

/** Share adapter state with model loaders without exposing it on the public API. */
export const loraAdapters = Symbol();

/** Pipelines with transformer LoRAs share adapter selection. Each model loads its own projections. */
export abstract class LoraPipeline<Args extends unknown[], Result, Component extends StreamedComponent>
  extends StreamedPipeline<Args, Result, Component> {
  declare protected readonly [loraAdapters]: LoraAdapters<LoraAdapter>;

  constructor(options: StreamedLoadOptions) {
    super(options);
    // A computed class member keeps the whole pipeline in utility-only bundles.
    Object.defineProperty(this, loraAdapters, { value: new LoraAdapters<LoraAdapter>() });
  }

  /** Activate the named adapters in order, each at its weight (default 1). */
  set_adapters(adapterNames: string | readonly string[], adapterWeights?: number | readonly number[]): void {
    this[loraAdapters].set(adapterNames, adapterWeights);
  }

  get_active_adapters(): string[] { return this[loraAdapters].activeEntries.map(({ name }) => name); }
  get_list_adapters(): { transformer: string[] } { return { transformer: this[loraAdapters].allNames }; }
  delete_adapters(adapterNames: string | readonly string[]): void { this[loraAdapters].delete(adapterNames); }
  unload_lora_weights(): void { this[loraAdapters].unload(); }

  /** Bypass the adapters without unloading them or changing the selection. */
  disable_lora(): void { this[loraAdapters].enabled = false; }
  enable_lora(): void { this[loraAdapters].enabled = true; }
}
