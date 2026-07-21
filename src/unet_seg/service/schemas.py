"""Response bodies for the inference API.

Typed rather than raw dicts so that FastAPI publishes an accurate OpenAPI
schema at /docs -- which is the actual API documentation, and stays correct
because it is generated from the same objects the handlers return.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# pydantic reserves the `model_` prefix for its own attributes and warns on
# fields that use it. `model_version` is the clearer name for callers, so the
# protection is switched off rather than the field renamed.
_ALLOW_MODEL_PREFIX = ConfigDict(protected_namespaces=())


class InputInfo(BaseModel):
    """Shape of what was uploaded. Echoed back so a caller can confirm the
    service saw what they thought they sent -- the cheapest way to catch a
    client-side preprocessing mistake."""

    height: int
    width: int
    channels: int


class MaskPayload(BaseModel):
    """The predicted mask, as a base64 PNG.

    A PNG rather than a raw array: 256x256 as JSON numbers is a ~400 KB body of
    mostly zeros, where the PNG is a couple of KB and can be written straight to
    a file and looked at. 255 is abnormality, 0 is background, so it renders as
    a plain black-and-white image with no further decoding.
    """

    format: Literal["png"] = "png"
    encoding: Literal["base64"] = "base64"
    data: str = Field(description="base64-encoded 8-bit PNG; 255 = abnormality")


class PredictionResponse(BaseModel):
    model_config = _ALLOW_MODEL_PREFIX

    model_version: str = Field(description="short content hash of the weights file")
    threshold: float
    input: InputInfo
    mask: MaskPayload
    foreground_pixels: int
    foreground_fraction: float
    inference_ms: float


class HealthResponse(BaseModel):
    model_config = _ALLOW_MODEL_PREFIX

    status: Literal["ok"]
    model_version: str
    device: str
    base_width: int
    depth: int


class ErrorResponse(BaseModel):
    detail: str
