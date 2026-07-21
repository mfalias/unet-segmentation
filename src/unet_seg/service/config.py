"""Environment-driven settings for the inference service.

Environment variables rather than a config file, because the deployment target
is a container and this is the one configuration mechanism that works
identically in `docker run`, a shell, and a test. Plain dataclass rather than
pydantic-settings: there are six values, and it saves a dependency.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "unet_full.pt"

ENV_PREFIX = "UNET_"


def _env(name: str, default: str) -> str:
    return os.environ.get(f"{ENV_PREFIX}{name}", default)


@dataclass(frozen=True)
class Settings:
    """Service configuration, resolved once at startup.

    `base_width` and `depth` must match the architecture the checkpoint was
    trained with. They are configuration rather than something read from the
    file because `torch.save(model.state_dict())` stores **only tensors** -- no
    architecture, no hyperparameters, no provenance. A mismatch is caught at
    load time by `load_state_dict(strict=True)` rather than silently producing a
    differently-shaped model, but it cannot be inferred, so it has to be stated.
    """

    model_path: Path = DEFAULT_MODEL_PATH
    base_width: int = 32
    depth: int = 4
    device: str = "auto"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_path=Path(_env("MODEL_PATH", str(DEFAULT_MODEL_PATH))),
            base_width=int(_env("BASE_WIDTH", "32")),
            depth=int(_env("DEPTH", "4")),
            device=_env("DEVICE", "auto"),
            log_level=_env("LOG_LEVEL", "INFO").upper(),
        )

    def resolve_device(self) -> torch.device:
        """Mirrors `train.resolve_device`, with one deliberate difference.

        MPS is not auto-selected for serving. It is the fastest option on an
        M-series Mac and correct for training, but a container has no access to
        it and half the point of this service is that the containerised and
        local runs behave identically. `UNET_DEVICE=mps` still forces it.
        """
        if self.device != "auto":
            return torch.device(self.device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
