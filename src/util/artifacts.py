"""Project-local artifact paths and shared output filenames."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def local_path(path):
    path=Path(path).expanduser().resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Write path must stay inside {ROOT}: {path}")
    return path



def versioned_name(name: str, version: str = "") -> str:
    path = Path(name)
    return f"{path.stem}-{version}{path.suffix}" if version else name


def validate_experiment_name(value):
    if (not isinstance(value, str) or not value or value != value.strip()
            or value in {".", ".."} or any(c in value for c in ("/", "\\"))
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ValueError("experiment_name must be a nonempty filename/folder label without slashes")
    return value


TRAINING_NAMES = {
    "best.ckpt": "best.ckpt", "last.ckpt": "last.ckpt",
}
def training_names(version: str = "") -> dict[str, str]:
    return {key: versioned_name(value, version) for key, value in TRAINING_NAMES.items()}
