"""Model loading and the inference path, independent of any web framework.

Nothing here imports FastAPI. The route layer in `app.py` is a thin adapter
over these functions, which keeps the part that has to be *correct* — decoding
and preprocessing an uploaded image exactly as the training loader did —
testable without standing up a server.
"""

from __future__ import annotations

import hashlib
import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from unet_seg.data import preprocess_flair
from unet_seg.model import MASK_THRESHOLD, UNet
from unet_seg.service.config import Settings

# The model was trained exclusively on 256x256 LGG slices. The architecture
# would accept any size divisible by 2**depth, but that is the weaker of the two
# constraints: a 512x512 input would run and return a confident, meaningless
# mask. Resizing to fit would be worse still — it is a preprocessing step
# training never applied, which is the exact skew the shared `preprocess_flair`
# exists to prevent. So the service rejects anything that is not native size and
# says why, rather than silently resampling.
#
# This lives here and not in `preprocess_flair` on purpose: it is deployment
# policy about which distribution this checkpoint may be asked about, not a
# property of the preprocessing itself. A future run at another resolution
# reuses the shared function untouched and changes only this constant.
EXPECTED_HW = (256, 256)

# The formats the service documents. Naming them stops Pillow from trying its
# other decoders on whatever bytes a caller sends.
ACCEPTED_FORMATS = ["PNG", "TIFF"]


def decode_and_preprocess(data: bytes, source: str | None = None) -> torch.Tensor:
    """Uploaded image bytes -> the model's input tensor, ``(1, H, W)`` float32.

    The service's entry point into the shared preprocessing contract. It
    decodes with PIL exactly as the training loader does and then hands the
    array straight to `preprocess_flair`. It deliberately performs **no array
    manipulation of its own** — any step taken here would by definition be one
    the training path never applied.

    Raises:
        ValueError: if the bytes are not a decodable PNG or TIFF, claim more
            pixels than PIL allows, are not the native training resolution, or
            fail the shared input contract.
    """
    try:
        with Image.open(io.BytesIO(data), formats=ACCEPTED_FORMATS) as handle:
            # The size is in the header, so a wrong one is refused before any
            # pixels are decoded. PIL reports (width, height).
            width, height = handle.size
            if (height, width) != EXPECTED_HW:
                raise ValueError(
                    f"expected a {EXPECTED_HW[0]}x{EXPECTED_HW[1]} image, got "
                    f"{height}x{width}; this model was trained only on "
                    f"native-resolution LGG slices and resizing to fit would apply a "
                    f"transform the training data never saw"
                )
            # PIL decodes lazily; force it inside the `try` so a truncated or
            # corrupt file surfaces here as a clean ValueError rather than
            # somewhere further down as an OSError mid-request.
            handle.load()
            image = np.asarray(handle)
    # DecompressionBombError is not an OSError, so it has to be named.
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"could not decode image: {exc}") from exc

    return preprocess_flair(image, source=source)


# --- the loaded model --------------------------------------------------------


@dataclass(frozen=True)
class Prediction:
    """One mask and the numbers worth reporting alongside it."""

    mask: np.ndarray  # (H, W) uint8, 0 or 255 -- directly viewable as a PNG
    foreground_pixels: int
    foreground_fraction: float
    threshold: float
    inference_ms: float


def checkpoint_version(path: Path) -> str:
    """Short content hash of the weights file, used as the model version.

    Intrinsic rather than declared: it needs no discipline to maintain, cannot
    drift from the artefact it names, and changes exactly when the weights
    change. A hand-maintained version string in a config file is one forgotten
    edit away from being a lie.
    """
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"sha256:{digest[:12]}"


class Predictor:
    """Owns the loaded model and serialises access to it.

    Constructed once at application startup and held for the process lifetime.
    Reloading weights per request would dominate latency (~31 MB read plus
    module construction, against ~40 ms of actual inference) and would buy
    nothing, since the weights do not change while the process runs.
    """

    def __init__(
        self, model: UNet, device: torch.device, version: str, base_width: int, depth: int
    ) -> None:
        self.model = model
        self.device = device
        self.version = version
        self.base_width = base_width
        self.depth = depth
        # One inference at a time. FastAPI runs sync handlers in a threadpool,
        # so concurrent requests would otherwise enter the same module -- and
        # the same device context -- simultaneously. Serialising caps throughput
        # at one inference, which is the honest trade for a single-container
        # service that explicitly does not do autoscaling.
        self._lock = threading.Lock()

    @classmethod
    def load(cls, settings: Settings) -> "Predictor":
        """Build the architecture, load the weights into it, and warm it up.

        Raises rather than degrading if anything is wrong: a service that starts
        successfully but serves a randomly-initialised model is worse than one
        that refuses to start, because the first failure mode is silent.
        """
        model_path = Path(settings.model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"no checkpoint at {model_path}; set UNET_MODEL_PATH, or fetch the "
                f"weights (see 'Running the service' in the README)"
            )

        device = settings.resolve_device()
        base_width = settings.base_width
        depth = settings.depth

        # weights_only=True: torch.load unpickles, and unpickling an untrusted
        # file is arbitrary code execution. This checkpoint is our own, but the
        # path is configurable, so the safe loader is the right default.
        state = torch.load(model_path, map_location=device, weights_only=True)

        model = UNet(in_channels=1, out_channels=1, base_width=base_width, depth=depth)
        try:
            model.load_state_dict(state)
        except RuntimeError as exc:
            raise RuntimeError(
                f"checkpoint at {model_path} does not fit UNet(base_width="
                f"{base_width}, depth={depth}). The checkpoint stores no "
                f"architecture, so these must be set to match how it was "
                f"trained -- see UNET_BASE_WIDTH / UNET_DEPTH. Original error: {exc}"
            ) from exc

        model.to(device)
        # Not optional. The net is full of BatchNorm, which in train mode
        # normalises using *batch* statistics -- on a single-image request that
        # is a batch of one, which destroys the prediction without erroring.
        model.eval()

        predictor = cls(model, device, checkpoint_version(model_path), base_width, depth)

        # Warm up on a zeros tensor. Proves the whole path runs before the
        # container reports healthy, and pays the lazy kernel-compilation cost
        # here rather than inside the first real request's latency.
        predictor.predict(torch.zeros(1, *EXPECTED_HW))
        return predictor

    def predict(self, image: torch.Tensor, threshold: float = MASK_THRESHOLD) -> Prediction:
        """Run one image, `(1, H, W)` as produced by `decode_and_preprocess`."""
        batch = image.unsqueeze(0).to(self.device)  # (1, 1, H, W)

        started = time.perf_counter()
        with self._lock, torch.inference_mode():
            logits = self.model(batch)
            # Same rule as SegmentationMetrics.update, from the same constant,
            # so the served mask matches what the reported Dice measured.
            foreground = torch.sigmoid(logits) > threshold
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        mask = foreground.squeeze(0).squeeze(0).cpu().numpy()
        pixels = int(mask.sum())
        return Prediction(
            mask=(mask.astype(np.uint8) * 255),
            foreground_pixels=pixels,
            foreground_fraction=pixels / mask.size,
            threshold=threshold,
            inference_ms=elapsed_ms,
        )
