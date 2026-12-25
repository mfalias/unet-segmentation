"""FastAPI application: a thin adapter over `inference.py`.

Deliberately thin. Everything that has to be correct -- decoding, preprocessing,
loading, the forward pass -- lives in `inference.py` and is tested without a
server. What is left here is HTTP: parse, delegate, serialise, map errors to
status codes.
"""

from __future__ import annotations

import base64
import io
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from unet_seg.model import MASK_THRESHOLD
from unet_seg.service.config import Settings
from unet_seg.service.inference import Predictor, decode_and_preprocess
from unet_seg.service.logging import (
    LOGGER_NAME,
    configure_logging,
    request_logging_middleware,
)
from unet_seg.service.schemas import (
    ErrorResponse,
    HealthResponse,
    InputInfo,
    MaskPayload,
    PredictionResponse,
)

# An uncompressed 256x256 RGB slice is about 0.2 MB, so this leaves plenty of
# room for a valid upload.
MAX_UPLOAD_BYTES = 2 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once, before the first request, and hold it.

    A failure here stops the application from starting, which is the intent: a
    process that is listening but cannot serve is harder to diagnose than one
    that never came up, because it fails per-request instead of once, loudly.
    """
    settings = Settings.from_env()
    logger = configure_logging(settings.log_level)

    predictor = Predictor.load(settings)
    app.state.predictor = predictor
    logger.info(
        "model loaded",
        extra={
            "model_version": predictor.version,
            "device": str(predictor.device),
            "model_path": str(settings.model_path),
            "base_width": predictor.base_width,
            "depth": predictor.depth,
        },
    )
    yield
    app.state.predictor = None


app = FastAPI(
    title="U-Net FLAIR abnormality segmentation",
    description=(
        "Segments FLAIR abnormality in 256x256 LGG brain-MRI slices. "
        "Inputs must be native-resolution 3-channel slices "
        "(pre-contrast, FLAIR, post-contrast); FLAIR is read from channel 1."
    ),
    version="0.1.0",
    lifespan=lifespan,
)
app.middleware("http")(request_logging_middleware)


def _png_bytes(mask) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(mask, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Readiness check",
)
def health(request: Request):
    """Reports ready only when a model is actually loaded and warmed.

    Readiness, not liveness: a 200 here means the next request can be served,
    which is what an orchestrator needs to know before routing traffic.
    """
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        return JSONResponse(status_code=503, content={"detail": "model not loaded"})
    return HealthResponse(
        status="ok",
        model_version=predictor.version,
        device=str(predictor.device),
        base_width=predictor.base_width,
        depth=predictor.depth,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        413: {"model": ErrorResponse, "description": "Upload over 2 MB"},
        422: {"model": ErrorResponse, "description": "Input rejected"},
        503: {"model": ErrorResponse},
    },
    summary="Segment one slice",
)
def predict(
    request: Request,
    file: UploadFile = File(..., description="256x256 3-channel slice, TIFF or PNG"),
    threshold: float = Query(
        MASK_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="probability above which a pixel is called foreground",
    ),
    format: str = Query(
        "json", pattern="^(json|png)$", description="'png' returns the raw mask image"
    ),
):
    """Run one slice through the model and return its mask.

    A sync `def` on purpose: FastAPI runs these in a threadpool, so the blocking
    read and forward pass never touch the event loop, and `Predictor` already
    serialises the inference itself.
    """
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        return JSONResponse(status_code=503, content={"detail": "model not loaded"})

    # One byte past the limit is enough to know the upload is too large. This
    # limits memory in this handler only: Starlette has already received the
    # request by now, and may have written the whole upload to a temp file.
    payload = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(payload) > MAX_UPLOAD_BYTES:
        detail = f"file is larger than the {MAX_UPLOAD_BYTES} byte limit"
        request.state.log_extra.update({"bytes": file.size, "rejected": detail})
        return JSONResponse(status_code=413, content={"detail": detail})
    try:
        # Straight into the shared training preprocessing -- see
        # data.preprocess_flair. Every rejection below is that contract talking.
        image = decode_and_preprocess(payload)
    except ValueError as exc:
        request.state.log_extra.update({"bytes": len(payload), "rejected": str(exc)})
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    prediction = predictor.predict(image, threshold=threshold)
    height, width = int(image.shape[-2]), int(image.shape[-1])

    # Merged into this request's single log line by the middleware. Note the
    # absence of `file.filename` -- see the module docstring in logging.py.
    request.state.log_extra.update(
        {
            "bytes": len(payload),
            "content_type": file.content_type,
            "input": {"h": height, "w": width},
            "model_version": predictor.version,
            "device": str(predictor.device),
            "threshold": threshold,
            "inference_ms": round(prediction.inference_ms, 2),
            "foreground_fraction": round(prediction.foreground_fraction, 6),
        }
    )

    png = _png_bytes(prediction.mask)
    if format == "png":
        return Response(content=png, media_type="image/png")

    return PredictionResponse(
        model_version=predictor.version,
        threshold=prediction.threshold,
        input=InputInfo(height=height, width=width, channels=3),
        mask=MaskPayload(data=base64.b64encode(png).decode("ascii")),
        foreground_pixels=prediction.foreground_pixels,
        foreground_fraction=prediction.foreground_fraction,
        inference_ms=round(prediction.inference_ms, 2),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Log the detail, return a generic body.

    Stack traces and file paths go to the operator's log stream, not to the
    caller's response body.
    """
    logging.getLogger(LOGGER_NAME).exception(
        "unhandled error", extra={"request_id": getattr(request.state, "request_id", None)}
    )
    return JSONResponse(status_code=500, content={"detail": "internal error"})
