"""Model loading and the inference path, independent of any web framework.

Nothing here imports FastAPI. The route layer in `app.py` is a thin adapter
over these functions, which keeps the part that has to be *correct* — decoding
and preprocessing an uploaded image exactly as the training loader did —
testable without standing up a server.
"""

from __future__ import annotations

import io

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from unet_seg.data import preprocess_flair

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


def decode_and_preprocess(data: bytes, source: str | None = None) -> torch.Tensor:
    """Uploaded image bytes -> the model's input tensor, ``(1, H, W)`` float32.

    The service's entry point into the shared preprocessing contract. It
    decodes with PIL exactly as the training loader does and then hands the
    array straight to `preprocess_flair`. It deliberately performs **no array
    manipulation of its own** — any step taken here would by definition be one
    the training path never applied.

    Raises:
        ValueError: if the bytes are not a decodable image, are not the native
            training resolution, or fail the shared input contract.
    """
    try:
        with Image.open(io.BytesIO(data)) as handle:
            # PIL decodes lazily; force it inside the `try` so a truncated or
            # corrupt file surfaces here as a clean ValueError rather than
            # somewhere further down as an OSError mid-request.
            handle.load()
            image = np.asarray(handle)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"could not decode image: {exc}") from exc

    if image.ndim >= 2 and tuple(image.shape[:2]) != EXPECTED_HW:
        raise ValueError(
            f"expected a {EXPECTED_HW[0]}x{EXPECTED_HW[1]} image, got "
            f"{image.shape[0]}x{image.shape[1]}; this model was trained only on "
            f"native-resolution LGG slices and resizing to fit would apply a "
            f"transform the training data never saw"
        )

    return preprocess_flair(image, source=source)
