// A modular wrapper loads its standard pipeline before returning.
import { Callable, type StepEndCallback } from "../pipelines/callable.ts";
import { readCheckedModelIndex, resolveSnapshot, tokenFetch } from "../loaders/hub.ts";
import type { SupportedPipeline } from "../loaders/registry.ts";

/** Diffusers reads the checkpoint's `model_index.json` to pick its modular pipeline; it must name `pipeline`. */
export async function readPipelineIndex(pretrained_model_name_or_path: string, pipeline: SupportedPipeline,
  options: { revision?: string; signal?: AbortSignal; token?: string }): Promise<Record<string, unknown>> {
  const root = await resolveSnapshot(pretrained_model_name_or_path, { revision: options.revision, pipeline });
  return readCheckedModelIndex(root, "model_index.json", pipeline, options.signal, tokenFetch(options.token));
}

interface ModularCall<Pipe> { output?: string; callback_on_step_end?: StepEndCallback<Pipe> }

type ComponentsOf<Components> = { readonly [Name in keyof Components]: Components[Name] | null };

export abstract class StandardModularPipeline<
  Components extends object,
  LoadOptions extends object,
  Pipe extends ComponentsOf<Components> & {
    dispose(): Promise<void>;
    enable_model_cpu_offload(): void;
    _exclude_from_cpu_offload: readonly Exclude[];
  },
  Args extends unknown[],
  Result,
  Exclude extends string = string,
> extends Callable<Args, Result> {
  readonly #loadPipeline: (extra?: Record<string, unknown>) => Promise<Pipe>;
  /** The components a loaded standard pipeline can replace. */
  readonly #replaceable: readonly (keyof Components)[];
  #pipe: Pipe | null = null;
  #offload = false;
  #excluded: readonly Exclude[] = [];
  #loading?: Promise<void>;
  /** What `update_components` supplied before (or replaced after) `load_components`, passed to the standard pipeline. */
  readonly #pending: Partial<Components> = {};

  protected constructor(pipeline: { from_pretrained(path: string, options: LoadOptions & Partial<Components>): Promise<Pipe> },
    path: string, options: LoadOptions, replaceable: readonly (keyof Components)[]) {
    super();
    this.#loadPipeline = extra => pipeline.from_pretrained(path, Object.assign({}, options, extra, this.#pending));
    this.#replaceable = replaceable;
  }

  /** Factories return a runnable pipeline. Repeated load_components() calls reuse it. */
  protected async initialize(): Promise<this> {
    await this.load_components();
    return this;
  }

  /** The standard pipeline, once `load_components` has made it. */
  protected get loaded(): Pipe | null { return this.#pipe; }

  protected get pipe(): Pipe {
    if (!this.#pipe) throw new Error("Call load_components() first");
    return this.#pipe;
  }

  protected async load(extra?: Record<string, unknown>): Promise<void> {
    if (this.#pipe) return;
    if (this.#loading) return this.#loading;
    const loading = this.#loadPipeline(extra).then(async pipe => {
      // Disposal invalidates this load even if a new one has already started.
      if (this.#loading !== loading) return pipe.dispose();
      try {
        pipe._exclude_from_cpu_offload = this.#excluded;
        if (this.#offload) pipe.enable_model_cpu_offload();
        this.#pipe = pipe;
      } catch (error) {
        await pipe.dispose();
        throw error;
      }
    }).finally(() => {
      if (this.#loading === loading) this.#loading = undefined;
    });
    this.#loading = loading;
    return loading;
  }

  /** Diffusers' `load_components`: those `update_components` did not supply. */
  load_components(): Promise<void> { return this.load(); }

  /** Null (Diffusers' None) until `load_components` or `update_components` supplies it. */
  protected component<Name extends keyof Components>(name: Name): Components[Name] | null {
    return (this.#pipe ? this.#pipe[name] : this.#pending[name]) as Components[Name] | undefined ?? null;
  }

  /** A call: the standard pipeline's, with `extra` options, returning its `field` (`"images"` or `"frames"`). */
  protected async run(options: ModularCall<this>,
    extra: Record<string, unknown> = {}, field: "images" | "frames" = "images"): Promise<Awaited<Result>> {
    const { output: _output, callback_on_step_end: callback, ...call } = options;
    const invoke = this.pipe as unknown as (args: object) => Promise<Record<string, Awaited<Result>>>;
    const stepEnd: StepEndCallback<unknown> | undefined = callback &&
      ((_pipe, step, timestep, kwargs) => callback(this, step, timestep, kwargs));
    const result = await invoke({ ...call, ...extra, output_type: "pil", callback_on_step_end: stepEnd });
    return result[field]!;
  }

  /** Diffusers' `update_components`, for the standard pipeline's components: those a loaded one
   *  cannot replace are supplied before `load_components`. Each is kept for the next `load_components`. */
  update_components(components: Partial<Components>): void {
    for (const [name, value] of Object.entries(components) as [keyof Components, Components[keyof Components]][]) {
      if (value === undefined) continue;
      if (this.#pipe) {
        if (!this.#replaceable.includes(name)) throw new Error(`To replace the ${String(name)}, dispose the pipeline, then call update_components() and load_components()`);
        (this.#pipe as unknown as Components)[name] = value;
      }
      this.#pending[name] = value;
    }
  }

  /** Not in Diffusers: release the GPU resources. `load_components` loads again. */
  async dispose(): Promise<void> {
    const pipe = this.#pipe;
    this.#pipe = null;
    this.#loading = undefined;
    await pipe?.dispose();
  }

  /** Diffusers' `enable_model_cpu_offload` (its modular pipelines offload through a ComponentsManager):
   *  each component's weights are freed after the stage that uses them and streamed again on the
   *  next call, except those in `_exclude_from_cpu_offload`. */
  enable_model_cpu_offload(): void {
    this.loaded?.enable_model_cpu_offload();
    this.#offload = true;
  }

  get _exclude_from_cpu_offload(): readonly Exclude[] { return this.#excluded; }
  set _exclude_from_cpu_offload(names: readonly Exclude[]) {
    this.#excluded = names;
    if (this.loaded) this.loaded._exclude_from_cpu_offload = names;
  }
}
