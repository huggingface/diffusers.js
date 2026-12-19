// A modular wrapper loads its standard pipeline before returning.
import { Callable, type StepEndCallback } from "../pipelines/callable.ts";

interface ModularCall<Pipe, Output extends string> {
  output?: Output;
  callback_on_step_end?: StepEndCallback<Pipe>;
}

/** Return the selected field and pass the modular pipeline to step callbacks. */
export type ModularOptions<Pipe, Options, Output extends string = "images"> =
  Omit<Options, "output_type" | "callback_on_step_end"> & ModularCall<Pipe, Output>;

export function checkModularOutput({ output, output_type }: { output?: string; output_type?: string }, expected = "images") {
  if (output !== undefined && output !== expected) throw new Error(`output must be "${expected}"`);
  if (output_type !== undefined && output_type !== "pil") throw new Error('output_type must be "pil"');
}

type ComponentsOf<Components> = { readonly [Name in keyof Components]: Components[Name] | null };

export function assertCanUpdate(loading: boolean) {
  if (loading) throw new Error("Wait for load_components() to finish before calling update_components()");
}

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
  readonly #loadPipeline: (extra?: Partial<LoadOptions>) => Promise<Pipe>;
  /** Apply replacements in declaration order so validating setters run first. */
  readonly #replaceable: readonly string[];
  #pipe: Pipe | null;
  #offload = false;
  #excluded: readonly Exclude[] = [];
  #loading?: Promise<void>;
  /** Overrides supplied by update_components survive disposal and reload. */
  readonly #pending: Partial<Components> = {};

  protected constructor(pipeline: { from_pretrained(path: string, options: LoadOptions & Partial<Components>): Promise<Pipe> },
    path: string, options: LoadOptions, replaceable: readonly (keyof Components & string)[], initial: Pipe | null = null) {
    super();
    this.#pipe = initial;
    this.#loadPipeline = extra => pipeline.from_pretrained(path, { ...options, ...extra, ...this.#pending });
    this.#replaceable = replaceable;
  }

  /** Factories return a runnable pipeline. Repeated load_components() calls reuse it. */
  protected async initialize(): Promise<this> {
    await this.load_components();
    return this;
  }

  protected get loaded(): Pipe | null { return this.#pipe; }

  protected get pipe(): Pipe {
    if (!this.#pipe) throw new Error("Call load_components() first");
    return this.#pipe;
  }

  protected async load(extra?: Partial<LoadOptions>): Promise<void> {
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

  load_components(): Promise<void> { return this.load(); }

  protected supplied<Name extends keyof Components>(name: Name) { return this.#pending[name]; }

  protected component<Name extends keyof Components>(name: Name): Components[Name] | null {
    return (this.#pipe ? this.#pipe[name] : this.#pending[name]) as Components[Name] | undefined ?? null;
  }

  /** Give step callbacks the modular pipeline the caller invoked. */
  protected callOptions<T extends ModularCall<this, string>>(call: T, expected?: string) {
    checkModularOutput(call, expected);
    const { output: _output, callback_on_step_end: callback, ...options } = call;
    const stepEnd: StepEndCallback<Pipe> | undefined = callback &&
      ((_pipe, step, timestep, kwargs) => callback(this, step, timestep, kwargs));
    return { ...options, output_type: "pil" as const, callback_on_step_end: stepEnd };
  }

  /** Check the entire update before changing any live component or saving it for reload. */
  update_components(components: Partial<Components>): void {
    assertCanUpdate(!!this.#loading);
    const changes = Object.fromEntries(Object.entries(components).filter(([, value]) => value !== undefined));
    if (this.#pipe) {
      const blocked = Object.keys(changes).find(name => !this.#replaceable.includes(name));
      if (blocked !== undefined) throw new Error(`To replace the ${blocked}, dispose the pipeline, then call update_components() and load_components()`);
      for (const name of this.#replaceable) if (Object.hasOwn(changes, name)) Object.assign(this.#pipe, { [name]: changes[name] });
    }
    Object.assign(this.#pending, changes);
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
