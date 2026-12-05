"""Shared filesystem paths for the vLLM lab."""

import os
import shutil
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
MARKERS_DIR = Path(
    os.environ.get("VLLM_LAB_MARKERS", PROJECT_DIR / ".lab_markers")
)


def load_env_file(path=None):
    """Load simple KEY=VALUE entries without overriding the process environment."""
    env_path = Path(path) if path is not None else PROJECT_DIR / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"").strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file()


def get_vllm_python():
    """Return the Python interpreter from the native vLLM Metal environment."""
    candidates = [
        Path(os.environ["VLLM_PYTHON"]) if os.environ.get("VLLM_PYTHON") else None,
        Path("/opt/homebrew/opt/vllm-metal/libexec/bin/python"),
        Path("/opt/homebrew/opt/vllm-metal/libexec/bin/python3"),
        Path("/opt/homebrew/bin/python3.12"),
    ]
    for candidate in candidates:
        if candidate and candidate.exists():
            return str(candidate)
    return None


def ensure_vllm_runtime(script_path):
    """Re-run a vLLM Python task under the native vLLM Metal interpreter."""
    try:
        __import__("vllm")
        return
    except ImportError:
        pass

    vllm_python = get_vllm_python()
    if vllm_python and sys.platform == "darwin":
        os.execve(
            vllm_python,
            [vllm_python, str(script_path)],
            os.environ.copy(),
        )

    raise RuntimeError(
        "vLLM is not available in this Python environment. "
        "Install vLLM Metal with Homebrew."
    )

