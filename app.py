import logging
import os
import random
import threading

import gradio as gr
from PIL import UnidentifiedImageError

import video_backend as backend
from presets import DURATIONS, FPS, RESOLUTIONS

MAX_SEED = 2**31 - 1
MODEL = backend.MODEL
DEFAULT_NEGATIVE_PROMPT = (
    "overexposed, static, blurry details, subtitles, watermark, worst quality, low quality, "
    "JPEG artifacts, deformed, extra fingers, poorly drawn hands, poorly drawn face, "
    "fused fingers, still picture, messy background"
)

DISCONNECT_BANNER = """
<script>
(() => {
  const POLL_MS = 15000;
  let failures = 0;

  function banner() {
    let element = document.getElementById("runtime-banner");
    if (!element) {
      element = document.createElement("div");
      element.id = "runtime-banner";
      element.setAttribute("role", "alert");
      element.textContent =
        "The Kaggle runtime is disconnected. Restart the notebook and open the new link it prints.";
      element.style.cssText =
        "display:none;position:fixed;inset:0 0 auto 0;z-index:99999;padding:12px 16px;" +
        "background:#b91c1c;color:#fff;font:600 15px system-ui,sans-serif;text-align:center";
      document.body.appendChild(element);
    }
    return element;
  }

  setInterval(async () => {
    try {
      const response = await fetch(window.location.pathname, {
        method: "HEAD",
        cache: "no-store",
        signal: AbortSignal.timeout(10000),
      });
      failures = response.ok ? 0 : failures + 1;
    } catch {
      failures += 1;
    }
    banner().style.display = failures >= 2 ? "block" : "none";
  }, POLL_MS);
})();
</script>
"""

logger = logging.getLogger(__name__)


def reject_unreadable_uploads(image):
    """Gradio opens uploads before event handlers run, so bad files have to be caught here."""
    open_upload = image.preprocess

    def preprocess(payload):
        try:
            return open_upload(payload)
        except (UnidentifiedImageError, OSError) as error:
            raise gr.Error(
                "That image can't be read. Upload a JPG, PNG or WebP file.", print_exception=False
            ) from error

    image.preprocess = preprocess


def load_credentials():
    """Return (username, password) from Kaggle Secrets, or None if either one is missing."""
    names = ("GRADIO_USERNAME", "GRADIO_PASSWORD")
    try:
        from kaggle_secrets import BackendError, CredentialError, UserSecretsClient
    except ImportError:
        values = [os.environ.get(name) for name in names]
    else:
        values = []
        for name in names:
            try:
                values.append(UserSecretsClient().get_secret(name))
            except (BackendError, CredentialError):
                values.append(None)

    if all(values):
        return tuple(values)
    if any(values):
        logger.warning("Only one of %s and %s is set, so password protection is off.", *names)
    return None


def format_duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes} min {seconds} s" if minutes else f"{seconds} s"


def describe_estimate(resolution, duration, steps, guidance):
    seconds = backend.estimate_seconds(resolution, DURATIONS[duration], steps, guidance)
    basis = (
        "based on this session's last video"
        if backend.speed["measured"]
        else "rough guess until the first video finishes"
    )
    return f"**Estimated time:** about {format_duration(seconds)} ({basis})"


def model_status():
    if backend.load_error:
        return f"**{MODEL['name']}** failed to load: {backend.load_error}", gr.Timer(active=False)
    if backend.ready.is_set():
        return f"**{MODEL['name']}** - Ready", gr.Timer(active=False)
    return f"**{MODEL['name']}** - Loading, this takes several minutes", gr.Timer(active=True)


def create_video(
    image_path,
    prompt,
    negative_prompt,
    resolution,
    duration,
    steps,
    guidance,
    random_seed,
    seed,
    history,
    progress,
):
    seed = random.randint(0, MAX_SEED) if random_seed or seed is None else int(seed)
    frames = DURATIONS[duration]
    try:
        result = backend.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image_path=image_path,
            resolution=resolution,
            frames=frames,
            steps=int(steps),
            guidance=guidance,
            seed=seed,
            on_progress=lambda fraction, message: progress(fraction, desc=message),
        )
    except backend.GenerationError as error:
        raise gr.Error(str(error), print_exception=False) from error
    except Exception as error:
        logger.exception("Generation failed")
        raise gr.Error("Generation failed. The notebook log has the details.") from error

    width, height = RESOLUTIONS[resolution]
    settings = (
        f"{width}x{height}, {frames / FPS:.0f} s, {int(steps)} steps, "
        f"guidance {guidance:g}, seed {seed}"
    )
    details = f"**Seed:** {seed}  \n**Time:** {format_duration(result['seconds'])}"
    if result["peak_gib"]:
        details += f"  \n**Peak GPU memory:** {result['peak_gib']:.1f} GiB"
    history = [(result["path"], f"{prompt.strip()[:120]} | {settings}"), *history]
    return (
        result["path"],
        gr.DownloadButton(value=result["path"], interactive=True),
        details,
        seed,
        describe_estimate(resolution, duration, steps, guidance),
        history,
        history,
    )


def text_to_video(*inputs, progress=gr.Progress()):
    return create_video(None, *inputs, progress)


def image_to_video(image_path, *inputs, progress=gr.Progress()):
    if not image_path:
        raise gr.Error("Upload an image first.", print_exception=False)
    return create_video(image_path, *inputs, progress)


def build_tab(with_image, history, gallery):
    adjustable = not MODEL["fixed_schedule"]
    with gr.Row():
        with gr.Column():
            if with_image:
                image = gr.Image(label="First frame", type="filepath", height=280)
                reject_unreadable_uploads(image)
            prompt = gr.Textbox(
                label="Prompt", lines=3, placeholder="Describe the scene and motion"
            )
            negative_prompt = gr.Textbox(
                label="Negative prompt",
                value=DEFAULT_NEGATIVE_PROMPT,
                lines=2,
                visible=adjustable,
            )
            resolution = gr.Dropdown(
                list(RESOLUTIONS), value=next(iter(RESOLUTIONS)), label="Resolution"
            )
            duration = gr.Dropdown(list(DURATIONS), value=next(iter(DURATIONS)), label="Duration")
            with gr.Row():
                steps = gr.Slider(
                    1 if not adjustable else 10,
                    MODEL["max_steps"],
                    value=MODEL["steps"],
                    step=1,
                    label="Inference steps",
                    interactive=adjustable,
                )
                guidance = gr.Slider(
                    1,
                    10,
                    value=MODEL["guidance"],
                    step=0.5,
                    label="Guidance scale",
                    interactive=adjustable,
                )
            with gr.Row():
                random_seed = gr.Checkbox(label="Random seed", value=True)
                seed = gr.Number(label="Seed", value=0, precision=0, minimum=0, maximum=MAX_SEED)
            estimate = gr.Markdown(
                describe_estimate(
                    next(iter(RESOLUTIONS)),
                    next(iter(DURATIONS)),
                    MODEL["steps"],
                    MODEL["guidance"],
                )
            )
            button = gr.Button("Generate video", variant="primary")
        with gr.Column():
            video = gr.Video(label="Result", interactive=False, height=420)
            download = gr.DownloadButton("Download MP4", interactive=False)
            details = gr.Markdown()

    settings = [resolution, duration, steps, guidance]
    gr.on(
        [setting.change for setting in settings],
        describe_estimate,
        settings,
        estimate,
        show_progress="hidden",
    )
    inputs = [prompt, negative_prompt, *settings, random_seed, seed, history]
    button.click(
        image_to_video if with_image else text_to_video,
        [image, *inputs] if with_image else inputs,
        [video, download, details, seed, estimate, history, gallery],
        concurrency_id="gpu",
        show_progress_on=video,
    )


def build_app():
    with gr.Blocks(title="Kaggle Video Studio") as demo:
        gr.Markdown("# Kaggle Video Studio")
        status = gr.Markdown()
        timer = gr.Timer(5)
        history = gr.State([])
        gallery = gr.Gallery(
            label="Videos from this session",
            columns=3,
            fit_columns=False,
            object_fit="contain",
            height=320,
            interactive=False,
            render=False,
        )
        with gr.Tab("Text → Video"):
            build_tab(False, history, gallery)
        with gr.Tab("Image → Video"):
            build_tab(True, history, gallery)
        gallery.render()

        gr.on(
            [demo.load, timer.tick],
            model_status,
            outputs=[status, timer],
            show_progress="hidden",
            queue=False,
        )
    return demo.queue(default_concurrency_limit=1, max_size=10)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    credentials = load_credentials()
    threading.Thread(target=backend.load_model, daemon=True).start()

    share = backend.BACKEND != "mock"
    demo = build_app()
    _, local_url, share_url = demo.launch(
        share=share,
        auth=credentials,
        head=DISCONNECT_BANNER,
        allowed_paths=[str(backend.OUTPUT_DIR)],
        prevent_thread_lock=True,
        quiet=True,
    )
    line = "=" * 64
    print(f"\n{line}\nOpen the app: {share_url or local_url}", flush=True)
    if share and not share_url:
        print("No public link was created. Check that Kaggle internet is on, then relaunch.")
    print(f"Password protection: {'on' if credentials else 'off'}\n{line}\n", flush=True)
    demo.block_thread()


if __name__ == "__main__":
    main()
