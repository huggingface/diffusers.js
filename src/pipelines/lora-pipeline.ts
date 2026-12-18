import { LoraAdapters } from "../loaders/lora-adapters.ts";
import type { LoraAdapter } from "../loaders/lora-weights.ts";
import { StreamedPipeline, type StreamedComponent } from "./streamed-pipeline.ts";

/** Share adapter state with model loaders without exposing it on the public API. */
export const loraAdapters = Symbol();

/** Pipelines with transformer LoRAs share adapter selection. Each model loads its own projections. */
export abstract class LoraPipeline<Args extends unknown[], Result, Component extends StreamedComponent>
  extends StreamedPipeline<Args, Result, Component> {
  readonly #lora = new LoraAdapters<LoraAdapter>();
  protected get [loraAdapters]() { return this.#lora; }

  /** Activate the named adapters in order, each at its weight (default 1). */
  set_adapters(adapterNames: string | readonly string[], adapterWeights?: number | readonly number[]): void {
    this.#lora.set(adapterNames, adapterWeights);
  }

  get_active_adapters(): string[] { return this.#lora.activeEntries.map(({ name }) => name); }
  get_list_adapters(): { transformer: string[] } { return { transformer: this.#lora.allNames }; }
  delete_adapters(adapterNames: string | readonly string[]): void { this.#lora.delete(adapterNames); }
  unload_lora_weights(): void { this.#lora.unload(); }

  /** Bypass the adapters without unloading them or changing the selection. */
  disable_lora(): void { this.#lora.enabled = false; }
  enable_lora(): void { this.#lora.enabled = true; }
}
