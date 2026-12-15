"""Colab helpers: GPU detection and output persistence."""
import shutil
import subprocess
from pathlib import Path


def in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def get_device():
    """Return 'cuda' if an NVIDIA GPU is visible, else 'cpu'."""
    if shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0:
        return "cuda"
    return "cpu"


def get_output_dir(local="outputs"):
    """Google Drive folder in Colab (survives runtime resets), else a local folder."""
    path = Path(local)
    if in_colab():
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            path = Path("/content/drive/MyDrive/cashflow-liquidity-forecasting")
        except Exception as e:  # user declined or mount failed
            print(f"Drive not mounted ({e}). Outputs stay in the runtime and are lost on reset.")
    path.mkdir(parents=True, exist_ok=True)
    return path
