# Kaggle Video Studio

Text-to-video and image-to-video in a Gradio app. You write code on your own computer, and the models run on a free Kaggle GPU behind a temporary public link.

| `VIDEO_BACKEND` | Model | License |
|---|---|---|
| `wan` (default) | [Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) | Apache 2.0 |
| `ltx` | [LTX-Video 2B 0.9.8 distilled](https://huggingface.co/Lightricks/LTX-Video) | [LTXV Open Weights License](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt). Companies with $10M or more in annual revenue need a paid license. |
| `mock` | None. Returns a placeholder MP4. | |

## Run the interface on your computer

This needs Python 3.11 or newer and ffmpeg (`brew install ffmpeg` on a Mac). It downloads no models.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
VIDEO_BACKEND=mock python app.py
```

Open http://127.0.0.1:7860. Before you push, run:

```bash
ruff check .
ruff format --check .
```

## Run on Kaggle

1. Push this folder to a public GitHub repository. If its address is different, change `REPO_URL` in `kaggle_notebook.ipynb`.
2. On Kaggle, create a notebook and use **File > Import Notebook** to upload `kaggle_notebook.ipynb`.
3. In the notebook settings, set **Accelerator** to **GPU T4 x2** and turn **Internet** on. Kaggle requires a phone-verified account for both.
4. Optional: in **Add-ons > Secrets**, add `GRADIO_USERNAME` and `GRADIO_PASSWORD`, and attach both to the notebook. Without both, anyone who has the link can use the app.
5. Run the cells in order. The last one prints a `gradio.live` link.
6. Open the link and wait for the status to say **Ready**. The first start downloads about 34 GB for Wan or 26 GB for LTX.

After you push a code change, stop the launch cell, then run the clone cell and the launch cell again.

Finished videos are saved in `/kaggle/working/outputs`. Download the ones you want to keep before the session ends.

### Switch to LTX

Use LTX if Wan is too slow or runs out of memory. Set `BACKEND = "ltx"` in the first code cell, then run that cell and the launch cell again. LTX is faster, with lower quality. Its steps and guidance are fixed because the model was trained for one schedule.

### Measure the presets

Set `RUN_BENCHMARK = True` in the benchmark cell and run it while the app is stopped. It prints the time and peak GPU memory for each landscape resolution and duration. Portrait presets process the same number of pixels.

## Use VS Code with the Kaggle session (optional)

This lets you run cells on Kaggle from VS Code. Kaggle describes the feature as experimental.

1. Start a session in the Kaggle notebook editor with the settings above.
2. Choose **Run > Kaggle Jupyter Server** and copy the **VS Code Compatible URL**.
3. In VS Code, install the Jupyter extension and open `kaggle_notebook.ipynb`.
4. Choose **Select Kernel > Existing Jupyter Server**, paste the URL and pick the Python kernel.

Cells then run on Kaggle, but files you edit in VS Code stay on your computer. Push them to GitHub and rerun the clone cell to update Kaggle. Treat the URL like a password, because it gives access to your session.

## How it fits on a T4

- Only the first GPU is used. The text encoder, transformer and VAE take turns on it and wait in system RAM.
- The text encoder and transformer use float16. The VAE uses float32, as the Wan model card recommends, and decodes in tiles.
- The prompt is encoded and the text encoder is moved off the GPU before anything else loads.
- Wan was built for 1280x704. Smaller presets are faster but look worse.

## Troubleshooting

| Problem | What to do |
|---|---|
| "The GPU ran out of memory" | Choose a smaller resolution or a shorter duration. |
| The launch cell prints `Killed`, or the session restarts | System RAM ran out. Restart the session and use `BACKEND = "ltx"`. |
| "invalid numbers (NaN)" or "blank video" | Try another seed or a lower guidance scale. |
| No public link | Check that Internet is on, then rerun the launch cell. |
| The red "runtime is disconnected" banner | The session stopped. Rerun the notebook and open the new link. |
| The app stops at launch with a connection error from `kaggle_secrets` | Kaggle Secrets could not be reached. The app stops instead of starting without your password. Rerun the cell. |
