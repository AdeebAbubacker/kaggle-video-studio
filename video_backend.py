import gc
import logging
import os
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from PIL import Image, ImageOps

from presets import DURATIONS, FPS, MODELS, RESOLUTIONS, transformer_tokens

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

BACKEND = os.environ.get("VIDEO_BACKEND", "wan")
if BACKEND not in MODELS:
    raise SystemExit(f"VIDEO_BACKEND must be one of {', '.join(MODELS)}, not {BACKEND!r}.")
MODEL = MODELS[BACKEND]

KAGGLE_WORKING = Path("/kaggle/working")
OUTPUT_DIR = (KAGGLE_WORKING if KAGGLE_WORKING.is_dir() else Path(__file__).parent) / "outputs"

WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN_REVISION = "b8fff7315c768468a5333511427288870b2e9635"
LTX_REPO = "Lightricks/LTX-Video"
LTX_REVISION = "8984fa25007f376c1a299016d0957a37a2f797bb"
LTX_CHECKPOINT = "ltxv-2b-0.9.8-distilled.safetensors"
LTX_BASE_REPO = "Lightricks/LTX-Video-0.9.5"
LTX_BASE_REVISION = "e58e28c39631af4d1468ee57a853764e11c1d37e"
LTX_TIMESTEPS = [1000.0, 993.7, 987.5, 981.2, 975.0, 909.4, 725.0]

MIN_IMAGE_SIDE = 256
MAX_IMAGE_ASPECT = 3

logger = logging.getLogger(__name__)
ready = threading.Event()
load_error = None
pipelines = {}
speed = {
    "seconds_per_token": MODEL["seconds_per_token"],
    "overhead_seconds": MODEL["overhead_seconds"],
    "measured": False,
}


class GenerationError(Exception):
    """A failure whose message is safe and useful to show to the user."""


def load_model():
    global load_error
    started = time.perf_counter()
    try:
        if BACKEND != "mock":
            check_gpu()
            load_wan() if BACKEND == "wan" else load_ltx()
            log_system_memory()
    except Exception as error:
        logger.exception("Model loading failed")
        load_error = str(error)
        return
    ready.set()
    logger.info("%s ready after %.0f s", MODEL["name"], time.perf_counter() - started)


def check_gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU found. Set the Kaggle accelerator to GPU T4 x2 and restart.")
    name = torch.cuda.get_device_name(0)
    if torch.cuda.get_device_capability(0) < (7, 5):
        raise RuntimeError(f"{name} is too old for this PyTorch build. Choose GPU T4 x2.")
    logger.info("Using %s, %.1f GiB", name, torch.cuda.mem_get_info(0)[1] / 2**30)


def load_wan():
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline

    vae = AutoencoderKLWan.from_pretrained(
        WAN_REPO, revision=WAN_REVISION, subfolder="vae", dtype=torch.float32
    )
    vae.enable_tiling()
    vae.enable_slicing()
    text_to_video = WanPipeline.from_pretrained(
        WAN_REPO, revision=WAN_REVISION, vae=vae, dtype=torch.float16
    )
    pipelines["text"] = text_to_video
    # from_pipe() would cast the shared weights to float32 and double their size.
    pipelines["image"] = WanImageToVideoPipeline(**text_to_video.components, expand_timesteps=True)


def load_ltx():
    import torch
    from diffusers import (
        AutoencoderKLLTXVideo,
        LTXConditionPipeline,
        LTXVideoTransformer3DModel,
    )
    from huggingface_hub import hf_hub_download

    checkpoint = hf_hub_download(LTX_REPO, LTX_CHECKPOINT, revision=LTX_REVISION)
    base = {"config": LTX_BASE_REPO, "config_revision": LTX_BASE_REVISION}
    transformer = LTXVideoTransformer3DModel.from_single_file(
        checkpoint, subfolder="transformer", dtype=torch.float16, **base
    )
    vae = AutoencoderKLLTXVideo.from_single_file(
        checkpoint, subfolder="vae", dtype=torch.float32, **base
    )
    vae.enable_tiling()
    vae.enable_slicing()
    pipeline = LTXConditionPipeline.from_pretrained(
        LTX_BASE_REPO,
        revision=LTX_BASE_REVISION,
        transformer=transformer,
        vae=vae,
        dtype=torch.float16,
    )
    pipelines["text"] = pipelines["image"] = pipeline


def log_system_memory():
    import psutil

    memory = psutil.virtual_memory()
    logger.info("System RAM: %.1f of %.1f GiB used", memory.used / 2**30, memory.total / 2**30)


def estimate_seconds(resolution, frames, steps, guidance):
    tokens = transformer_tokens(MODEL, resolution, frames, guidance)
    return speed["overhead_seconds"] + speed["seconds_per_token"] * tokens * steps


def prepare_image(image_path, width, height):
    try:
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise GenerationError(
            "That image can't be read. Upload a JPG, PNG or WebP file."
        ) from error

    short_side, long_side = sorted(image.size)
    if short_side < MIN_IMAGE_SIDE:
        raise GenerationError(
            f"That image is too small ({image.width}x{image.height}). "
            f"Use one that is at least {MIN_IMAGE_SIDE} pixels on each side."
        )
    if long_side / short_side > MAX_IMAGE_ASPECT:
        raise GenerationError(
            "That image is too long and narrow. Crop it closer to the video shape."
        )
    return ImageOps.fit(image, (width, height), Image.Resampling.LANCZOS)


def generate(
    prompt, negative_prompt, image_path, resolution, frames, steps, guidance, seed, on_progress
):
    """Create one video. Returns its path and the measured time and peak GPU memory."""
    if not ready.is_set():
        if load_error:
            raise GenerationError(f"The model failed to load: {load_error}")
        raise GenerationError("The model is still loading. Try again when the status says Ready.")
    if not prompt.strip():
        raise GenerationError("Enter a prompt first.")

    width, height = RESOLUTIONS[resolution]
    image = prepare_image(image_path, width, height) if image_path else None
    if MODEL["fixed_schedule"]:
        steps, guidance = MODEL["steps"], MODEL["guidance"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex}.mp4"
    started = time.perf_counter()

    if BACKEND == "mock":
        write_mock_video(image, width, height, frames, steps, output_path, on_progress)
        return {
            "path": str(output_path),
            "seconds": time.perf_counter() - started,
            "step_seconds": None,
            "peak_gib": None,
        }

    from diffusers.utils import export_to_video

    video, step_seconds, peak_gib = run_pipeline(
        prompt, negative_prompt, image, width, height, frames, steps, guidance, seed, on_progress
    )
    on_progress(1.0, "Saving MP4")
    export_to_video(video, str(output_path), fps=FPS, quality=8)
    seconds = time.perf_counter() - started

    if step_seconds:
        tokens = transformer_tokens(MODEL, resolution, frames, guidance)
        speed["seconds_per_token"] = step_seconds / tokens
        speed["overhead_seconds"] = max(seconds - step_seconds * steps, 0)
        speed["measured"] = True
    logger.info(
        "%s | %d frames | %d steps | %.0f s total | %.2f s per step | peak GPU %.1f GiB",
        resolution,
        frames,
        steps,
        seconds,
        step_seconds or 0,
        peak_gib,
    )
    return {
        "path": str(output_path),
        "seconds": seconds,
        "step_seconds": step_seconds,
        "peak_gib": peak_gib,
    }


def run_pipeline(
    prompt, negative_prompt, image, width, height, frames, steps, guidance, seed, on_progress
):
    import numpy as np
    import torch

    pipe = pipelines["image" if image else "text"]
    step_times = []

    def on_step_end(_pipe, step, _timestep, tensors):
        if not torch.isfinite(tensors["latents"]).all():
            raise GenerationError(
                "The model produced invalid numbers (NaN), so this run was stopped. "
                "Try another seed or a lower guidance scale."
            )
        step_times.append(time.perf_counter())
        last_step = step == steps - 1
        on_progress(
            (step + 1) / steps, "Decoding video" if last_step else f"Step {step + 1}/{steps}"
        )
        if BACKEND == "ltx" and last_step:
            # LTX decodes in the prompt embedding dtype, which has to match the float32 VAE.
            return {"prompt_embeds": tensors["prompt_embeds"].float()}
        return {}

    out_of_memory = False
    try:
        pipe.enable_model_cpu_offload(gpu_id=0)
        torch.cuda.reset_peak_memory_stats(0)
        on_progress(0.0, "Encoding prompt")
        embeds = encode_prompt(pipe, prompt, negative_prompt, guidance)
        # Without this the text encoder stays on the GPU while the VAE encodes the input image.
        pipe.maybe_free_model_hooks()

        arguments = {
            **embeds,
            "width": width,
            "height": height,
            "num_frames": frames,
            "guidance_scale": guidance,
            "generator": torch.Generator("cpu").manual_seed(seed),
            "callback_on_step_end": on_step_end,
            "callback_on_step_end_tensor_inputs": ["latents", "prompt_embeds"],
            "output_type": "np",
        }
        if image:
            arguments["image"] = image
        if BACKEND == "ltx":
            arguments |= {
                "timesteps": LTX_TIMESTEPS,
                "frame_rate": FPS,
                "decode_timestep": 0.05,
                "decode_noise_scale": 0.025,
                "image_cond_noise_scale": 0.025,
            }
        else:
            arguments["num_inference_steps"] = steps

        on_progress(0.0, f"Step 0/{steps}")
        video = pipe(**arguments).frames[0]
        peak_gib = torch.cuda.max_memory_allocated(0) / 2**30
    except torch.OutOfMemoryError:
        out_of_memory = True
    finally:
        gc.collect()
        torch.cuda.empty_cache()

    if out_of_memory:
        pipe.maybe_free_model_hooks()
        gc.collect()
        torch.cuda.empty_cache()
        raise GenerationError(
            "The GPU ran out of memory. Choose a smaller resolution or a shorter duration."
        )
    if not np.isfinite(video).all():
        raise GenerationError("The decoded video contains invalid numbers (NaN). Try another seed.")
    if video.std() < 0.01:
        raise GenerationError("The model returned a blank video. Try another seed or prompt.")

    step_seconds = None
    if len(step_times) > 1:
        step_seconds = (step_times[-1] - step_times[0]) / (len(step_times) - 1)
    return video, step_seconds, peak_gib


def encode_prompt(pipe, prompt, negative_prompt, guidance):
    import torch

    with torch.no_grad():
        encoded = pipe.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=guidance > 1,
            max_sequence_length=256 if BACKEND == "ltx" else 512,
            device=torch.device("cuda:0"),
            dtype=torch.float16,
        )
    if BACKEND == "ltx":
        names = (
            "prompt_embeds",
            "prompt_attention_mask",
            "negative_prompt_embeds",
            "negative_prompt_attention_mask",
        )
    else:
        names = ("prompt_embeds", "negative_prompt_embeds")
    return dict(zip(names, encoded, strict=True))


def write_mock_video(image, width, height, frames, steps, output_path, on_progress):
    for step in range(steps):
        time.sleep(3 / steps)
        on_progress((step + 1) / steps, f"Step {step + 1}/{steps}")

    with tempfile.TemporaryDirectory() as folder:
        if image:
            still = Path(folder) / "input.png"
            image.save(still)
            source = ["-loop", "1", "-framerate", str(FPS), "-i", str(still)]
        else:
            source = ["-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate={FPS}"]
        command = ["ffmpeg", "-v", "error", "-y", *source, "-frames:v", str(frames)]
        command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path)]
        try:
            subprocess.run(command, check=True)
        except FileNotFoundError as error:
            raise GenerationError("The mock backend needs ffmpeg: brew install ffmpeg") from error


def benchmark(steps=4):
    """Measure every landscape preset with a few steps and project the time of a full run."""
    load_model()
    if load_error:
        raise SystemExit(load_error)

    rows = []
    steps = MODEL["steps"] if MODEL["fixed_schedule"] else steps
    for resolution, (width, height) in RESOLUTIONS.items():
        if height > width:
            continue
        for frames in DURATIONS.values():
            label = f"{width}x{height}, {frames} frames"
            try:
                result = generate(
                    prompt="A red fox walking through fresh snow, cinematic lighting",
                    negative_prompt="blurry, low quality",
                    image_path=None,
                    resolution=resolution,
                    frames=frames,
                    steps=steps,
                    guidance=MODEL["guidance"],
                    seed=42,
                    on_progress=lambda fraction, message: None,
                )
            except GenerationError as error:
                rows.append(f"{label:<26}{error}")
                continue
            projected = estimate_seconds(resolution, frames, MODEL["steps"], MODEL["guidance"])
            rows.append(
                f"{label:<26}{result['step_seconds'] or 0:>8.2f} s/step"
                f"{projected / 60:>8.1f} min at {MODEL['steps']} steps"
                f"{result['peak_gib'] or 0:>8.1f} GiB peak"
            )
            print(rows[-1], flush=True)

    print(f"\n{MODEL['name']} benchmark")
    print("\n".join(rows))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    benchmark()
