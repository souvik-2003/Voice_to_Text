"""
Utility helper functions for the Voice-to-Text pipeline.
"""

import os
import time
import logging
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ── Logging Setup ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger("VoiceScribe")


def get_env(key: str, default: str = "") -> str:
    """Get an environment variable with a fallback default."""
    return os.getenv(key, default)


def get_whisper_model_size() -> str:
    """Return the configured Whisper model size."""
    return get_env("WHISPER_MODEL_SIZE", "base")


def get_confidence_threshold() -> float:
    """Return the configured confidence threshold."""
    return float(get_env("CONFIDENCE_THRESHOLD", "0.7"))


def get_noise_reduction_intensity() -> float:
    """Return the configured noise reduction intensity."""
    return float(get_env("NOISE_REDUCTION_INTENSITY", "0.7"))


class Timer:
    """Context manager to time processing steps."""

    def __init__(self, step_name: str):
        self.step_name = step_name
        self.start_time = None
        self.elapsed = 0.0

    def __enter__(self):
        self.start_time = time.time()
        logger.info(f"⏱️  Starting: {self.step_name}")
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
        logger.info(f"✅  Finished: {self.step_name} ({self.elapsed:.2f}s)")


def ensure_directory(path: str) -> str:
    """Create directory if it doesn't exist. Returns the path."""
    os.makedirs(path, exist_ok=True)
    return path


def get_temp_dir() -> str:
    """Get or create a temp directory for audio processing."""
    tmp = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tmp_audio")
    return ensure_directory(tmp)


def format_duration(seconds: float) -> str:
    """Format seconds into mm:ss or hh:mm:ss."""
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m:02d}:{s:02d}"
    h, remainder = divmod(int(seconds), 3600)
    m, s = divmod(remainder, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def timestamp_now() -> str:
    """Return current timestamp as ISO string."""
    return datetime.now().isoformat()
