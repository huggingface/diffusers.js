# AGENTS.md

Guidance for coding agents that build apps with Diffusers.js (`@huggingface/diffusers`). It runs diffusion models locally in the browser, on WebGPU, with the API of 🤗 Diffusers: it generates, edits and upscales images, makes videos and songs, and turns a picture into a 3D object.

The package's type declarations (`index.d.ts`) are the authoritative reference: they document every option, default and return type. Read them when this file doesn't answer a question. To work on Diffusers.js itself, see the README's Development section instead.

## Setup

```bash
npm install --save-exact @huggingface/diffusers@preview
```

For a page without a bundler, replace `VERSION` with the exact package version you use.

```html
<script type="module">
  import { DiffusionPipeline, Generator } from "https://cdn.jsdelivr.net/npm/@huggingface/diffusers@VERSION";
</script>
```

- It is an ES module for browsers with WebGPU. Recommend Chrome or Edge. Serve the page over HTTPS or from `localhost`.
- **Optional in Chromium-based browsers.** Enabling the experimental **Unsafe WebGPU Support** flag at `chrome://flags/#enable-unsafe-webgpu` (or your browser’s equivalent) can significantly improve performance on some devices. Relaunch the browser after changing the flag.
- It runs in the browser only. In a framework that renders on a server (such as Next.js, Nuxt or SvelteKit), load it in client-only code, for example with `await import("@huggingface/diffusers")` in an event handler.

## Rules

1. **Choose a supported repository.** `SUPPORTED_MODELS` lists repository IDs for pipelines (`kind: "pipeline"`), LoRAs (`kind: "lora"`) and tiny autoencoders (`kind: "vae"`). For GGUF models, choose `gguf_file` from the repository's `gguf` list.
2. **Check before downloading.** `await Pipeline.checkAvailability(id)` returns `{ ok, reason }` without downloading the full checkpoint. Bonsai reads weight headers to check GPU buffer limits. Show `reason` to the user when `ok` is false.
3. **Load on a user action.** Models are several gigabytes. Show [progress](#progress-and-cancellation) while loading and enable generation once `Pipeline.from_pretrained(...)` resolves.
4. **Run one call at a time per pipeline.** `await` each call before starting the next. Disable the button or queue requests in your app.
5. **Free the GPU.** Call `await pipe.dispose()` when a pipeline is no longer needed, and before loading another large one.
6. **Never hard-code, bundle or store a Hugging Face token.** Gated repositories such as Ideogram 4.6 and the original Black Forest Labs FLUX.3 Klein checkpoint need the user's own token. Ask for it at runtime (for example, in a password field) and pass it to `from_pretrained` as `token`. Keep it out of `localStorage`, cookies, logs and source code. The library sends it to the Hugging Face Hub only.
7. **Respect the licenses.** Some models and LoRAs are non-commercial (see the table below). Check before building a commercial product.
8. **Keep Diffusers' names.** Options use Python's argument names (`num_inference_steps`, `guidance_scale`, `negative_prompt`, ...) and are passed as one object. Anything that loads or runs returns a promise.

## Models

| Task | Default repository ID | Load with | Returns | Download | Defaults | License |
| --- | --- | --- | --- | ---: | --- | --- |
| Text-to-image | `prism-ml/bonsai-image-ternary-4B-mlx-2bit` | `DiffusionPipeline` | `{ images }` | 3.9 GB | 1024×1024, 4 steps | Apache 2.0 |
| Text-to-image, image editing | `unsloth/Qwen-Image-2.1-Turbo-GGUF` | `DiffusionPipeline` | `{ images }` | 9.3 GB | 1024×1024, 8 steps | Qwen research |
| Text-to-image | `unsloth/flux-3-image-klein-GGUF` | `ModularPipeline` | images array | 13.1 GB | 1024×1024, 16 steps | FLUX Kommunity |
| Text-to-image, image editing | `ideogram-ai/Ideogram-4.6-dev-nf4` | `DiffusionPipeline` | `{ images }` | 9.7 GB | 2048×2048, 12 steps | Non-commercial, gated |
| Text-to-image | `carlofkl/DreamLite-mobile` | `DiffusionPipeline` | `{ images }` | 3.6 GB | 1024×1024, 4 steps | CC BY-NC 4.0 |
| Upscaling (1×, 2×, 4×) | `kandinskylab/Kandinsky-ImageSR-2.0-GGUF` | `ModularPipeline` | images array | 4.4 GB | 4×, one step per tile | MIT |
| Text-to-video | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | `DiffusionPipeline` | `{ frames }` | 6.7 GB | 480×832, 81 frames, 50 steps | Apache 2.0 |
| Text-to-music | `ACE-Music/acestep-v15-xl-turbo-diffusers` | `DiffusionPipeline` | `{ audios }` | 10.8 GB | 60 s, 8 steps | MIT |
| Image-to-3D | `apple/FLiTo` | `DiffusionPipeline` | `{ gaussians }` | 3.4 GB | 1 step | Apple research only |

Choosing one:
- **Images:** Bonsai Image is a good default (Apache 2.0, small download). DreamLite is the smallest and quickest, but non-commercial. Qwen-Image and Ideogram also edit and combine pictures.
- **Variants:** Bonsai Image 1-bit is `prism-ml/bonsai-image-binary-4B-mlx-1bit`. Qwen-Image's base model is `unsloth/Qwen-Image-2.1-GGUF` (40 steps, or 2 with the DMD2 LoRA). For a GGUF repository, `gguf_file` picks a smaller or larger quantization from its list in `SUPPORTED_MODELS`.
- **Few-step LoRAs:** Wan 2.1 takes 4 steps with the CausVid LoRA (`Kijai/WanVideo_comfy`, non-commercial), and Ideogram 4.6 takes 2 with its DMD2 LoRA (non-commercial). At 1024×1024, Ideogram is much faster than at its 2048×2048 default.
- **Loading:** `DiffusionPipeline` and `ModularPipeline` pick the right class for the repository. Importing that class directly (for example `QwenImage21Pipeline`) does the same and lets a bundler drop the others. FLUX.3 Klein and Kandinsky ImageSR use `ModularPipeline`. ACE-Step uses `DiffusionPipeline`. The other families support both. See [Memory and speed](#memory-and-speed) for placement choices.

## A complete page

This page checks the device and loads the model on a click, shows progress and runs one call at a time. It uses a bundler. For plain HTML, use the versioned import from [Setup](#setup).

```html
<button id="run">Generate</button>
<p id="status"></p>
<img id="output" alt="">

<script type="module">
  import { DiffusionPipeline, Generator } from "@huggingface/diffusers";

  const model_id = "prism-ml/bonsai-image-ternary-4B-mlx-2bit";
  const [button, status, output] = ["run", "status", "output"].map((id) => document.getElementById(id));
  let pipe = null;

  button.onclick = async () => {
    button.disabled = true; // one call at a time
    try {
      if (!pipe) {
        const { ok, reason } = await DiffusionPipeline.checkAvailability(model_id);
        if (!ok) throw new Error(reason);
        status.textContent = "Loading model…";
        pipe = await DiffusionPipeline.from_pretrained(model_id, {
          progress_callback: ({ component, loaded, total }) => {
            if (!pipe && loaded !== undefined && total) {
              status.textContent = `Loading ${component}: ${Math.round((100 * loaded) / total)}%`;
            }
          },
        });
      }
      status.textContent = "Generating…";
      const { images } = await pipe({
        prompt: "An icy Bonsai tree, in a rainy forest with snowy mountains in the background, photo realistic",
        height: 1024,
        width: 1024,
        num_inference_steps: 4,
        generator: new Generator().manual_seed(0),
        progress_callback: (stage, step, total) => {
          if (stage === "denoise" && step !== undefined) status.textContent = `Step ${step} of ${total}`;
        },
      });
      const next = URL.createObjectURL(await images[0].toBlob());
      if (output.src) URL.revokeObjectURL(output.src);
      output.src = next;
      status.textContent = "Done";
    } catch (error) {
      status.textContent = error instanceof Error ? error.message : String(error);
    } finally {
      button.disabled = false;
    }
  };
</script>
```

## Recipes

The recipes use a seeded `Generator` for reproducible initial noise. They assume page elements named `img`, `video`, `audio`, `input` and `tokenInput`, and a `picture` read as in the [Qwen-Image recipe](#qwen-image-21).

### Text-to-image (Bonsai Image)

```js
import { DiffusionPipeline, Generator } from "@huggingface/diffusers";

const model_id = "prism-ml/bonsai-image-ternary-4B-mlx-2bit";
const { ok, reason } = await DiffusionPipeline.checkAvailability(model_id);
if (!ok) throw new Error(reason);

const pipe = await DiffusionPipeline.from_pretrained(model_id);
const { images } = await pipe({
  prompt: "An icy Bonsai tree, in a rainy forest with snowy mountains in the background, photo realistic",
  height: 1024,
  width: 1024,
  num_inference_steps: 4,
  generator: new Generator().manual_seed(0),
});
img.src = URL.createObjectURL(await images[0].toBlob()); // or: await images[0].save("icy-bonsai.png")
```

The same pattern works for Qwen-Image, Ideogram and DreamLite. Sizes must suit the model: most round `height` and `width` down to the multiple they need, and Ideogram takes multiples of 16 from 256 to 8192 per side, at most 4096×4096 pixels (see the declarations).

### Qwen-Image 2.1

Generate from a prompt, or edit: pass one or more pictures as `image`, and refer to them as "Picture 1", "Picture 2", ... in the prompt.

```js
import { Generator, QwenImage21Pipeline } from "@huggingface/diffusers";

// Pick a smaller or larger quantization with { gguf_file: "qwen-image-2.1-turbo-Q3_K_M.gguf" }.
const pipe = await QwenImage21Pipeline.from_pretrained("unsloth/Qwen-Image-2.1-Turbo-GGUF");
const { images } = await pipe({
  prompt: "A lighthouse on a cliff at dusk, oil painting",
  height: 1024,
  width: 1024,
  generator: new Generator().manual_seed(0),
});

const { images: edited } = await pipe({
  prompt: "Turn Picture 1 into a watercolor painting",
  image: picture, // or images[0]
  generator: new Generator().manual_seed(0),
});
```

A picture is a `RawImage` a pipeline returned, or any `ImageData`-like object (`{ data, width, height, channels? }`), such as one read from a file input (for a URL, pass the `fetch` response's `blob()` to `createImageBitmap`):

```js
const bitmap = await createImageBitmap(input.files[0]);
const context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext("2d");
if (!context) throw new Error("Could not create a 2D canvas context");
context.drawImage(bitmap, 0, 0);
const picture = context.getImageData(0, 0, bitmap.width, bitmap.height);
```

### Qwen-Image in 2 steps (DMD2 LoRA)

```js
import { FlowMatchEulerDiscreteScheduler, Generator, QwenImage21Pipeline } from "@huggingface/diffusers";

const pipe = await QwenImage21Pipeline.from_pretrained("unsloth/Qwen-Image-2.1-GGUF");
await pipe.load_lora_weights("linoyts/Qwen-Image-2.1-DMD2-2steps", {
  weight_name: "pytorch_lora_weights_v1_5.safetensors",
  adapter_name: "dmd2",
});
pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, {
  use_dynamic_shifting: false,
  shift: 1,
  shift_terminal: null,
});

const { images } = await pipe({
  prompt: "A red kite over a lake",
  num_inference_steps: 2,
  generator: new Generator().manual_seed(0),
});

pipe.set_adapters("dmd2", 0.8); // change its strength
pipe.unload_lora_weights();      // or remove it
```

### Editing LoRAs (Qwen-Image)

These adapt the base model, `unsloth/Qwen-Image-2.1-GGUF`. Guidance (`true_cfg_scale` above 1) needs a `negative_prompt`, which may be empty.

| Repository | Task | `prompt` | Settings |
| --- | --- | --- | --- |
| `ausboss/Qwen-Image-2.1-Consistency-LoRA` | Edits that stay aligned with the original | The edit, as usual | 25 steps |
| `prithivMLmods/Qwen-Image-2.1-Natural-Exposure-LoRA` | Evens out the exposure | `Transform the image with balanced neutral exposure` | Defaults |
| `gribbliest/qwen-image-2.1-qma-camera-angles` | Moves the camera | `<qma> {azimuth} {elevation} {distance}`, such as `<qma> right side view eye-level shot medium shot` | 30 steps, `true_cfg_scale: 3` |
| `PrunaAI/P-Q-Image-2.1-Remove-Object` | Removes an object, best outlined in pure red on the picture | `Remove the red car. The area to edit is outlined in red. Remove the red outline as well.` | 40 steps |
| `PrunaAI/P-Q-Image-2.1-Outpaint` | Extends a picture padded with `#808080` gray | `Outpaint the image: replace the solid gray areas with a seamless continuation of the scene, keeping the existing picture unchanged.` | 40 steps |

```js
await pipe.load_lora_weights("gribbliest/qwen-image-2.1-qma-camera-angles");
const { images } = await pipe({
  prompt: "<qma> back view elevated shot wide shot",
  negative_prompt: "",
  image: picture,
  num_inference_steps: 30,
  true_cfg_scale: 3,
  generator: new Generator().manual_seed(0),
});
```

`PrunaAI/P-Q-Image-2.1` generates and edits in 6 steps instead of 40, with its own sigmas and no guidance. An editing LoRA made for the same number of steps goes on top:

```js
pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, { use_dynamic_shifting: true, shift_terminal: null });
await pipe.load_lora_weights("PrunaAI/P-Q-Image-2.1", { adapter_name: "distill" });
await pipe.load_lora_weights("PrunaAI/P-Q-Image-2.1-Remove-Object", {
  weight_name: "p_q_image_2.1_remove_object_6_steps_v0.1.safetensors",
  adapter_name: "removal",
});
pipe.set_adapters(["distill", "removal"], [1, 0.7]); // "distill" alone for other pictures and edits

const { images } = await pipe({
  prompt: "Remove the red car. The area to edit is outlined in red. Remove the red outline as well.",
  image: outlined,
  num_inference_steps: 6,
  sigmas: [1, 0.925, 0.85, 0.625, 0.375, 0.125],
  generator: new Generator().manual_seed(0),
});
```

To extend a picture in 6 steps, load the outpainting adapter instead of the removal one, at strength 1. Place the picture on a larger canvas with hard edges, and generate at the canvas's own area. Sides that are multiples of 32 keep their exact size:

```js
const canvas = new OffscreenCanvas(1280, 832), context = canvas.getContext("2d");
if (!context) throw new Error("Could not create a 2D canvas context");
context.fillStyle = "#808080";
context.fillRect(0, 0, canvas.width, canvas.height);
context.drawImage(bitmap, 320, 0); // the position is up to you

await pipe.load_lora_weights("PrunaAI/P-Q-Image-2.1-Outpaint", {
  weight_name: "p_q_image_2.1_outpaint_6_steps_v0.2.safetensors",
  adapter_name: "outpaint",
});
pipe.set_adapters(["distill", "outpaint"]);

const { images } = await pipe({
  prompt: "Outpaint the image: replace the solid gray areas with a seamless continuation of the scene, keeping the existing picture unchanged.",
  image: context.getImageData(0, 0, canvas.width, canvas.height),
  output_resolution: Math.round(Math.sqrt(canvas.width * canvas.height)),
  num_inference_steps: 6,
  sigmas: [1, 0.925, 0.85, 0.625, 0.375, 0.125],
  generator: new Generator().manual_seed(0),
});
```

Adding ` Scene: ` and a description of the whole scene to the prompt steers what is filled in. `p_q_image_2.1_outpaint_turbo_v0.2.safetensors` runs on `unsloth/Qwen-Image-2.1-Turbo-GGUF` instead, without the distillation adapter, `sigmas` or a scheduler change: the checkpoint brings its own 8 steps.

### FLUX.3 Klein (modular)

```js
import { Generator, ModularPipeline } from "@huggingface/diffusers";

const pipe = await ModularPipeline.from_pretrained("unsloth/flux-3-image-klein-GGUF");

const [image] = await pipe({
  prompt: "A quiet street in Kyoto in autumn, red maple leaves, wooden houses, soft evening light, film photo",
  generator: new Generator().manual_seed(0),
  output: "images",
});
```

### Ideogram 4.6 (gated)

The user accepts the model's license on the Hub, then enters a token that can read it.

```js
import { Generator, Ideogram46Pipeline } from "@huggingface/diffusers";

const pipe = await Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev-nf4", {
  token: tokenInput.value, // the user's own token, entered at runtime
});
const prompt = "A neon sign that reads 'Open Late' in the window of a rainy diner at night";
const { images } = await pipe({
  prompt,
  height: 1024,
  width: 1024,
  generator: new Generator().manual_seed(0),
});
```

For 2 steps instead of 12, load the DMD2 LoRA and keep the pipeline's own schedule:

```js
await pipe.load_lora_weights("linoyts/Ideogram-4.6-dev-DMD2-2steps");
const { images: fastImages } = await pipe({ prompt, height: 1024, width: 1024, num_inference_steps: 2 });
```

To edit, pass one list of pictures per prompt. The result has the first picture's size, and `snapback` (on by default) restores the pixels the edit did not change:

```js
const { images: edited } = await pipe({
  prompt: "Make it snow",
  reference_images: [[picture]], // [[picture, other]] to draw on a second one
  generator: new Generator().manual_seed(0),
});
```

Ideogram follows hex codes, but name the color too (`Paint the wall red-orange (#E4572E)`): an edit with only the code often changes nothing. It also turns a drawing, or something drawn on a photo, into the real thing: ask for a realistic photograph, or it may stay a drawing.

Three LoRAs help with edits. Set their strength with `set_adapters`:

| Repository | Task | `prompt` | Strength |
| --- | --- | --- | --- |
| `ausboss/Ideogram-4.6-Dev-Outpaint-LoRA` | Extends a picture padded with `#808080` gray | `Outpaint the image: replace the solid gray areas with a seamless continuation of the scene, keeping the existing picture unchanged.` | 0.5 |
| `siraxe/FUSION_ideogram_4.6` | Blends in an object pasted onto the picture | `Blend the object into the image seamlessly` | 0.7 to 1.4 |
| `Mayradai/ID4.6_Upscale_lora` | Sharpens and enlarges a picture | `RSTRX. Restore this image to high quality: make it sharp, remove blur, noise and compression artifacts, and bring back natural fine detail and texture. Keep the content and colors unchanged.` | 0.7 to 1 |

The DMD2 LoRA edits in 2 steps too, alone or under one of these. FUSION blends more cleanly at the default 12 steps.

```js
await pipe.load_lora_weights("linoyts/Ideogram-4.6-dev-DMD2-2steps", { adapter_name: "dmd2" });
await pipe.load_lora_weights("ausboss/Ideogram-4.6-Dev-Outpaint-LoRA", { adapter_name: "outpaint" });
pipe.set_adapters(["dmd2", "outpaint"], [1, 0.5]); // then edit with num_inference_steps: 2
```

### DreamLite

```js
import { DreamLiteMobilePipeline, Generator } from "@huggingface/diffusers";

const pipe = await DreamLiteMobilePipeline.from_pretrained("carlofkl/DreamLite-mobile");
const { images } = await pipe({
  prompt: "A lighthouse on a cliff at dusk, oil painting",
  generator: new Generator().manual_seed(0),
});
```

### Upscaling (Kandinsky ImageSR 2.0)

```js
import { ModularPipeline } from "@huggingface/diffusers";

const pipe = await ModularPipeline.from_pretrained("kandinskylab/Kandinsky-ImageSR-2.0-GGUF", { dtype: "bfloat16" });

const [upscaled] = await pipe({ image: picture, upscale_factor: 4, creativity: 4 });
```

There is no prompt. `upscale_factor` is 1 (clean up at the same size), 2 or 4. `creativity`, from 0 to 8, sets how much new detail it may add: lower levels keep fine text and details.

### Text-to-video (Wan 2.1)

```js
import { Generator, WanPipeline, export_to_video } from "@huggingface/diffusers";

const pipe = await WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers");
await pipe.load_lora_weights("Kijai/WanVideo_comfy"); // CausVid

const { frames } = await pipe({
  prompt:
    "A red fox trots from left to right across fresh snow in a quiet birch forest. " +
    "The camera tracks alongside at the fox’s eye level in a single continuous shot. " +
    "Each paw sinks slightly into the snow and kicks up a small puff. " +
    "Nearby birch trunks slide past faster than the distant trees. " +
    "Soft blue winter shadows, warm late-afternoon rim light on the fox’s fur.",
  height: 480,
  width: 832,
  num_frames: 81, // About 5 seconds at 16 fps. Wan produces 4 * floor(num_frames / 4) + 1 frames.
  num_inference_steps: 4,
  guidance_scale: 1,
  generator: new Generator().manual_seed(0),
});

video.src = URL.createObjectURL(await export_to_video(frames[0], undefined, 16)); // MP4 Blob, via WebCodecs
```

`height: 480, width: 832` is the trained size; swap them for a portrait video. A smaller size (for example 256×416) or fewer frames is several times faster. Without the LoRA, use about 30 steps and `guidance_scale: 5`.

### Text-to-music (ACE-Step 1.5)

```js
import { AceStepPipeline, Generator } from "@huggingface/diffusers";

const pipe = await AceStepPipeline.from_pretrained("ACE-Music/acestep-v15-xl-turbo-diffusers");
const { audios } = await pipe({
  prompt: "Intimate indie folk ballad, fingerpicked acoustic guitar, warm male vocals, gentle waltz feel",
  lyrics: "[Verse]\nThe kettle hums a quiet tune\nYour coat still hangs beside the door\n\n[Chorus]\nSo leave the porch light on for me",
  audio_duration: 60, // seconds
  bpm: 76,
  keyscale: "D major",
  generator: new Generator().manual_seed(0),
});
audio.src = URL.createObjectURL(audios[0].toBlob()); // WAV
```

Section tags such as `[Verse]` and `[Chorus]` structure the lyrics. `vocal_language` sets the language they're sung in, and `timesignature` the meter.

### Image-to-3D (FLiTo)

FLiTo turns one picture of an object into 3D Gaussians. The image needs a transparent background: remove the background first, since the pipeline does not.

```js
import { FLiToPipeline, Generator, RawImage } from "@huggingface/diffusers";

const pipe = await FLiToPipeline.from_pretrained("apple/FLiTo");
const { data, width, height } = context2d.getImageData(0, 0, canvas.width, canvas.height); // RGBA with alpha
const { gaussians } = await pipe({
  image: new RawImage(data, width, height, 4),
  generator: new Generator().manual_seed(0),
});
await gaussians[0].save("object.ply"); // opens in 3D Gaussian Splatting viewers
```

The pipeline crops a square around the opaque part of the object, so the object needs pixels above 80% alpha. An object yields about a million Gaussians and a PLY file of a few hundred megabytes.

The generator is trained for one step, the default. The sides the picture does not show are made up from the noise, so another seed gives other ones. A higher `num_inference_steps`, such as 4, can make them cleaner; each step adds the generator's full time.

The weights are half precision, so the linear layers and the attention of every model compute in float16 where the device has the `shader-f16` feature. Pass `{ dtype: "float32" }` to `from_pretrained` to compute in float32 from the same weights, which is slower and slightly closer to the full-precision model.

## Coming from Python

| Diffusers (Python) | Diffusers.js |
| --- | --- |
| `pipe = WanPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)` | `const pipe = await WanPipeline.from_pretrained(model_id, { dtype: "bfloat16" })` |
| `frames = pipe(prompt=prompt, num_frames=33).frames[0]` | `const { frames } = await pipe({ prompt, num_frames: 33 })` |
| `generator=torch.Generator().manual_seed(0)` | `generator: new Generator().manual_seed(0)` |
| `pipe.load_lora_weights(repo_id, weight_name=name)` | `await pipe.load_lora_weights(repo_id, { weight_name: name })` |
| `pipe.scheduler = Scheduler.from_config(pipe.scheduler.config, shift=1)` | `pipe.scheduler = Scheduler.from_config(pipe.scheduler.config, { shift: 1 })` |
| `pipe.enable_model_cpu_offload()` | `pipe.enable_model_cpu_offload()` |
| `export_to_video(frames, "video.mp4", fps=16)` | `await export_to_video(frames[0], "video.mp4", 16)` |

## Outputs

- **`RawImage`**: `data` (`Uint8ClampedArray`), `width`, `height`, `channels`.
  - `await toBlob()` gives a PNG Blob, and `png()` the PNG bytes.
  - `toCanvas()` draws it on a new canvas.
  - `await save(name)` downloads it.
  - `RawImage.from(imageData)` wraps an `ImageData`-like object.
- **Video:** `frames[0]` is an array of `RawImage`, one per frame. `await export_to_video(frames[0], filename?, fps)` returns an H.264 MP4 Blob, and downloads it when given a file name. Pass `fps` (16 for Wan 2.1): the default is 10, as in Diffusers.
- **`RawAudio`**: `audio` (`Float32Array`, channels interleaved), `sampling_rate`, `channels`.
  - `toBlob()` (synchronous) gives a WAV Blob.
  - `await save(name)` downloads it.
- **`GaussianSplats`**: `count`, and one `Float32Array` per attribute: `positions`, `rotations`, `scales`, `opacity_logits` and `sh` (spherical-harmonic colors).
  - `ply()` gives the bytes of a binary PLY file in the layout 3D Gaussian Splatting viewers read, and `await toBlob()` a Blob of it.
  - `await save(name)` downloads it.

## Progress and cancellation

- **Loading** — `from_pretrained` resolves when all selected weights are ready for the [chosen placement](#memory-and-speed).
  - `progress_callback` reports progress per component. A `phase: "loaded"` event marks completion for that component only. Use `loaded` and `total` for byte progress when available. Bonsai Image also reports tensor counts in `processed`.
  - The browser can reuse cached ranges across visits and resume interrupted downloads. Local reads may report `fromCache: true`. Keep these events separate from generation progress because components can upload from the cache during inference.
- **Generating** — A call's `progress_callback(stage, step, total)` reports each stage as it starts and each denoising step as `("denoise", step, total)`.
  - For Bonsai, display `step` as received on `"denoise"`. It counts completed GPU steps starting at 1. The zero-based `callback_on_step_end` can run as soon as a step is submitted, before the GPU finishes it. Request latents only if you need to inspect or change them.
- **Cancelling**
  - Pass an `AbortSignal` as a call's `signal` to stop it between steps. The call rejects with the signal's reason.
  - A `signal` passed to `from_pretrained` stays active for the pipeline's lifetime and stops its weight streams.

## Memory and speed

**Inference always runs on WebGPU.** Choose when to upload weights with `device_map` at load time. Choose whether to release them between stages with `enable_model_cpu_offload()`. These choices apply to `DiffusionPipeline`, `ModularPipeline` and individual pipeline classes.

| Goal | How to load | What to expect |
| --- | --- | --- |
| Generate repeatedly when the model fits | Omit `device_map` (default `"webgpu"`). | Weights stream to the GPU during loading. Later calls reuse them without another upload. |
| Defer uploads or use only some components | Pass `device_map: "cpu"`. | The loader prepares all selected weights locally without uploading them to the GPU. Each component uploads on first use and stays resident. |
| Reduce peak GPU memory and free space between calls | Pass `device_map: "cpu"`, then call `pipe.enable_model_cpu_offload()` before generation. | Each stage releases its weights after use. Reusing a component requires another local upload, even within the same call. |

**Offloading typically lowers peak GPU memory at the cost of slower repeat calls.** With `"cpu"` placement alone, GPU memory use grows as components load and can reach the same peak as the default once every component has run.

Compare **load time plus the first call** and measure repeat calls separately. With cached weights, `"cpu"` can make `from_pretrained` much faster by moving uploads into the first call. Either placement can still compile kernels on first use. The download size in the [model table](#models) is a poor estimate of peak GPU memory.

### Choosing a placement

For repeated generation, start with the default and reuse the pipeline until you call `await pipe.dispose()`.

```js
const pipe = await DiffusionPipeline.from_pretrained(model_id);
```

To avoid uploading components you might never use, start on `"cpu"`. For example, Qwen can generate from text without uploading the vision tower or VAE encoder. An image edit can upload them later. This saves GPU space while those components are unused. Their weights must still be available locally.

```js
const pipe = await DiffusionPipeline.from_pretrained("unsloth/Qwen-Image-2.1-Turbo-GGUF", {
  device_map: "cpu",
});
```

If the full model might exceed GPU memory, **start on `"cpu"` and enable offload before the first call**. Kandinsky can then release the VAE after encoding, run the transformer and upload the VAE again for decoding.

```js
const pipe = await ModularPipeline.from_pretrained("kandinskylab/Kandinsky-ImageSR-2.0-GGUF", {
  device_map: "cpu",
  dtype: "bfloat16",
});
pipe.enable_model_cpu_offload();
```

For partial offload, set `_exclude_from_cpu_offload` **before** enabling offload. This Bonsai example keeps the transformer on the GPU after its first use. Choose a component that fits alongside every other stage.

```js
const pipe = await DiffusionPipeline.from_pretrained("prism-ml/bonsai-image-ternary-4B-mlx-2bit", {
  device_map: "cpu",
});
pipe._exclude_from_cpu_offload = ["transformer"];
pipe.enable_model_cpu_offload();
```

### Memory and storage limits

- **Initial load.** Enabling offload after a default WebGPU load can release resident weights, but the whole model must fit during loading. Offload stays enabled for the lifetime of the pipeline. Supply replacement components directly to `from_pretrained` to skip their defaults.
- **Local storage.** With `"cpu"`, the browser verifies the selected weights in IndexedDB before returning. It can initialize WebGPU without uploading weights or keeping a full copy in JavaScript memory. The default path streams weights directly to the GPU and can keep some data, such as packed embeddings, on the host.
- **Cache requirements.** CPU placement and offloading need enough IndexedDB space for the selected weights. The default WebGPU placement can stream weights without a complete cache. If the browser evicts weights, dispose of the pipeline and reload it to restore them. Kernels, adapters and replacement components may require separate downloads.
- **During generation.** Leave room for the largest active component, any exclusions, intermediate tensors and outputs. Smaller images, fewer frames, shorter audio or a smaller GGUF quantization can help.

## More features

- **Seeds:** `new Generator().manual_seed(42)` draws the same noise as `torch.Generator().manual_seed(42)`. `new Generator("mps")` matches Apple's MPS backend.
- **LoRA:**
  - `await pipe.load_lora_weights(repo, { weight_name, adapter_name })` loads an adapter, and `pipe.set_adapters(name, scale)` sets its strength.
  - `pipe.unload_lora_weights()` removes it.
  - Supported LoRAs are in `SUPPORTED_MODELS` with `kind: "lora"`.
- **Schedulers:** `pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, { shift: 1 })`, as in Diffusers. The library includes `FlowMatchEulerDiscreteScheduler` and `UniPCMultistepScheduler`.
- **Live previews (Qwen-Image):**
  - Pass `callback_on_step_end` with `callback_on_step_end_tensor_inputs: ["latents"]` to get the latents after each step.
  - `await pipe.decode_latents(latents, { height, width, vae })` turns them into an image.
  - The tiny autoencoder `madebyollin/taeqi2_1` (`AutoencoderTiny.from_pretrained`) makes this cheap.
- **First-block cache (Wan):** `pipe.transformer.enable_cache(new FirstBlockCacheConfig({ threshold: 0.05 }))` skips work in steps that change little.

## Links

- [Introduction to Diffusers.js](https://huggingface.co/blog/diffusersjs)
- [Demo](https://huggingface.co/spaces/webgpu-kernels/diffusers.js)
- [Diffusers.js on GitHub](https://github.com/huggingface/diffusers.js)
