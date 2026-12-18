FPS = 24

DURATIONS = {
    "2 seconds (49 frames)": 49,
    "3 seconds (73 frames)": 73,
    "5 seconds (121 frames) - slow, may run out of memory": 121,
}

RESOLUTIONS = {
    "480p landscape (832x480) - recommended": (832, 480),
    "480p portrait (480x832) - recommended": (480, 832),
    "544p landscape (960x544) - slow": (960, 544),
    "544p portrait (544x960) - slow": (544, 960),
    "720p landscape (1280x704) - very slow, may run out of memory": (1280, 704),
    "720p portrait (704x1280) - very slow, may run out of memory": (704, 1280),
}

WAN = {
    "name": "Wan 2.2 TI2V-5B",
    "steps": 30,
    "max_steps": 50,
    "guidance": 5.0,
    "fixed_schedule": False,
    "temporal_compression": 4,
    "seconds_per_token": 0.0014,
    "overhead_seconds": 90,
}

LTX = {
    "name": "LTX-Video 2B 0.9.8 distilled",
    "steps": 7,
    "max_steps": 7,
    "guidance": 1.0,
    "fixed_schedule": True,
    "temporal_compression": 8,
    "seconds_per_token": 0.0005,
    "overhead_seconds": 60,
}

MODELS = {
    "wan": WAN,
    "ltx": LTX,
    "mock": {**WAN, "name": "Mock backend", "seconds_per_token": 0, "overhead_seconds": 4},
}


def transformer_tokens(model, resolution, frames, guidance):
    """Tokens processed per diffusion step. Guidance above 1 runs the transformer twice."""
    width, height = RESOLUTIONS[resolution]
    latent_frames = (frames - 1) // model["temporal_compression"] + 1
    passes = 2 if guidance > 1 else 1
    return latent_frames * (width // 32) * (height // 32) * passes
