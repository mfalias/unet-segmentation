"""Tests for the inference service.

The preprocessing contract itself is tested in `test_preprocess.py`; these do
not re-test it. What is checked here is everything the HTTP layer adds on top:
that the model is loaded once and kept, that it is in eval mode, that bad input
is refused with a useful message rather than served a confident wrong answer,
and that the log line does not carry the uploaded filename.

Most tests run against a deliberately tiny checkpoint rather than the real 31 MB
weights, so the suite stays fast and runs on a machine that has never trained
anything. The one test that does use the real checkpoint is marked, and exists
to catch the specific failure where the shipped weights stop matching the
architecture the service builds.
"""

from __future__ import annotations

import io
import json
import logging
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from unet_seg.model import UNet
from unet_seg.service.app import app
from unet_seg.service.config import DEFAULT_MODEL_PATH
from unet_seg.service.inference import EXPECTED_HW
from unet_seg.service.logging import LOGGER_NAME, JsonLineFormatter

# Narrow enough to build and run in milliseconds. Depth stays at 4 because the
# input size constraint (divisible by 2**depth) is part of what is under test.
TINY_WIDTH = 4

requires_real_checkpoint = pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.is_file(), reason=f"no checkpoint at {DEFAULT_MODEL_PATH}"
)


def _slice_bytes(
    height: int = EXPECTED_HW[0],
    width: int = EXPECTED_HW[1],
    channels: int = 3,
    fmt: str = "TIFF",
) -> bytes:
    """A valid-looking uploaded slice, as TIFF bytes unless told otherwise."""
    rng = np.random.default_rng(0)
    array = rng.integers(0, 256, size=(height, width, channels), dtype=np.uint8)
    if channels == 1:
        array = array[:, :, 0]
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format=fmt)
    return buffer.getvalue()


def _upload(name: str = "slice.tif", data: bytes | None = None) -> dict:
    return {"file": (name, data if data is not None else _slice_bytes(), "image/tiff")}


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.pt"
    torch.save(UNet(in_channels=1, out_channels=1, base_width=TINY_WIDTH).state_dict(), path)
    return path


@pytest.fixture
def client(tiny_checkpoint: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UNET_MODEL_PATH", str(tiny_checkpoint))
    monkeypatch.setenv("UNET_BASE_WIDTH", str(TINY_WIDTH))
    monkeypatch.setenv("UNET_DEVICE", "cpu")
    # The context manager is what runs lifespan -- without it the model is
    # never loaded and every request would 503.
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def log_lines():
    """Capture what the service logger actually emits, as rendered JSON.

    The service logger sets `propagate = False` so it does not double-emit
    through uvicorn, which also puts it out of reach of pytest's `caplog`.
    Rendering through the real formatter means these assertions are about the
    bytes that would reach a log aggregator, not about the record object.
    """
    formatter = JsonLineFormatter()
    rendered: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            rendered.append(formatter.format(record))

    logger = logging.getLogger(LOGGER_NAME)
    handler = Capture()
    logger.addHandler(handler)
    yield rendered
    logger.removeHandler(handler)


# --- health ------------------------------------------------------------------


def test_health_reports_ready_with_model_identity(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "ok"
    assert body["model_version"].startswith("sha256:")
    assert body["device"] == "cpu"
    assert body["base_width"] == TINY_WIDTH


def test_health_is_503_when_no_model_is_loaded():
    """Without the lifespan context there is no model, and readiness must say so."""
    bare = TestClient(app)  # deliberately not used as a context manager
    app.state.predictor = None
    assert bare.get("/health").status_code == 503


# --- the two failures that would be silent -----------------------------------


def test_model_is_in_eval_mode(client: TestClient):
    """BatchNorm in train mode normalises by batch statistics.

    Every request here is a batch of one, so a model left in train mode would
    normalise each image against itself and return a plausible-looking, wrong
    mask. Nothing raises. This is a one-line assertion against a silent,
    total loss of prediction quality.
    """
    assert app.state.predictor.model.training is False


def test_model_is_not_reloaded_per_request(client: TestClient, monkeypatch):
    """The checkpoint is read at startup and never again.

    Asserted by counting `torch.load` calls rather than by comparing object
    identity: identity would still hold if the weights were re-read into the
    same module, which is the expensive mistake this guards against.
    """
    calls = 0
    original = torch.load

    def counting_load(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", counting_load)
    for _ in range(3):
        assert client.post("/predict", files=_upload()).status_code == 200
    assert calls == 0


# --- prediction --------------------------------------------------------------


def test_predict_returns_a_mask_of_the_input_size(client: TestClient):
    response = client.post("/predict", files=_upload())
    assert response.status_code == 200

    body = response.json()
    assert body["input"] == {"height": 256, "width": 256, "channels": 3}
    assert body["threshold"] == 0.5
    assert body["model_version"].startswith("sha256:")
    assert body["inference_ms"] > 0

    import base64

    mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["mask"]["data"]))))
    assert mask.shape == EXPECTED_HW
    assert set(np.unique(mask).tolist()) <= {0, 255}, "mask must be binary"
    assert int((mask > 0).sum()) == body["foreground_pixels"]


def test_predict_png_format_returns_a_raw_image(client: TestClient):
    response = client.post("/predict?format=png", files=_upload())
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert np.asarray(Image.open(io.BytesIO(response.content))).shape == EXPECTED_HW


def test_threshold_is_honoured_and_monotonic(client: TestClient):
    """A higher threshold cannot produce more foreground than a lower one."""
    payload = _slice_bytes()
    low = client.post("/predict?threshold=0.01", files=_upload(data=payload)).json()
    high = client.post("/predict?threshold=0.99", files=_upload(data=payload)).json()
    assert low["threshold"] == 0.01 and high["threshold"] == 0.99
    assert high["foreground_pixels"] <= low["foreground_pixels"]


def test_out_of_range_threshold_is_rejected(client: TestClient):
    assert client.post("/predict?threshold=1.5", files=_upload()).status_code == 422


# --- input the service must refuse rather than guess at ----------------------


@pytest.mark.parametrize(
    "name, data, expected",
    [
        ("grayscale.tif", _slice_bytes(channels=1), "ambiguous"),
        ("small.tif", _slice_bytes(height=128, width=128), "256x256"),
        ("corrupt.tif", b"not an image at all", "could not decode"),
    ],
)
def test_bad_input_is_refused_with_an_explanation(
    client: TestClient, name: str, data: bytes, expected: str
):
    """422 with the reason, not a 500 and not a confident wrong mask."""
    response = client.post("/predict", files=_upload(name=name, data=data))
    assert response.status_code == 422
    assert expected in response.json()["detail"]


# --- upload limits -----------------------------------------------------------

# Written out rather than imported from the app, so a change to the limit has to
# be made in two places on purpose.
TWO_MB = 2 * 1024 * 1024


def _png_claiming(height: int, width: int) -> bytes:
    """A tiny PNG whose header claims a size its pixel data does not have."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        checksum = struct.pack(">I", zlib.crc32(kind + body))
        return struct.pack(">I", len(body)) + kind + body + checksum

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b""))
        + chunk(b"IEND", b"")
    )


def test_oversized_png_is_refused_without_being_decoded(client: TestClient, monkeypatch):
    """The size is in the header, so a wrong one must cost no decoding.

    Height and width differ so that a message with the two swapped fails too:
    PIL reports (width, height), numpy (height, width).
    """
    decoded = []
    original = PngImagePlugin.PngImageFile.load

    def recording_load(self):
        decoded.append(self.size)
        return original(self)

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", recording_load)
    data = _slice_bytes(height=512, width=1024, fmt="PNG")
    assert len(data) < TWO_MB, "must be refused for its shape, not its bytes"

    response = client.post("/predict", files=_upload(name="big.png", data=data))
    assert response.status_code == 422
    assert "expected a 256x256 image, got 512x1024" in response.json()["detail"]
    assert decoded == [], "the image was decoded before its size was checked"


def test_other_image_formats_are_refused(client: TestClient):
    """Native size and readable by PIL, but not a format the service accepts."""
    data = _slice_bytes(fmt="BMP")
    response = client.post("/predict", files=_upload(name="slice.bmp", data=data))
    assert response.status_code == 422
    assert "could not decode" in response.json()["detail"]


def test_image_over_the_pixel_limit_is_refused(client: TestClient):
    """PIL raises DecompressionBombError here, which is not an OSError."""
    side = 20_000
    assert side * side > 2 * Image.MAX_IMAGE_PIXELS, "must be past PIL's hard limit"
    data = _png_claiming(height=side, width=side)
    response = client.post("/predict", files=_upload(name="bomb.png", data=data))
    assert response.status_code == 422


def test_upload_over_two_megabytes_is_refused(client: TestClient):
    """A valid slice padded one byte past the limit, so only its length is wrong."""
    data = _slice_bytes().ljust(TWO_MB + 1, b"\0")
    response = client.post("/predict", files=_upload(data=data))
    assert response.status_code == 413


def test_upload_of_exactly_two_megabytes_is_accepted(client: TestClient):
    data = _slice_bytes().ljust(TWO_MB, b"\0")
    assert client.post("/predict", files=_upload(data=data)).status_code == 200


def test_the_size_limit_is_documented(client: TestClient):
    responses = client.get("/openapi.json").json()["paths"]["/predict"]["post"]["responses"]
    assert "413" in responses


@pytest.mark.parametrize("name, fmt", [("slice.png", "PNG"), ("slice.tif", "TIFF")])
def test_native_size_png_and_tiff_are_accepted(client: TestClient, name: str, fmt: str):
    response = client.post("/predict", files=_upload(name=name, data=_slice_bytes(fmt=fmt)))
    assert response.status_code == 200
    assert response.json()["input"] == {"height": 256, "width": 256, "channels": 3}


# --- logging -----------------------------------------------------------------


def test_request_log_carries_the_operational_fields(client: TestClient, log_lines):
    client.post("/predict", files=_upload())
    entries = [json.loads(line) for line in log_lines]
    request_log = next(e for e in entries if e.get("path") == "/predict")

    for field in (
        "ts",
        "request_id",
        "method",
        "status",
        "latency_ms",
        "inference_ms",
        "model_version",
        "device",
        "bytes",
        "foreground_fraction",
    ):
        assert field in request_log, f"missing {field}"
    assert request_log["input"] == {"h": 256, "w": 256}
    # Decode is timed separately from the model, which is what tells you which
    # half of the request is slow.
    assert request_log["latency_ms"] >= request_log["inference_ms"]


def test_uploaded_filename_is_never_logged(client: TestClient, log_lines):
    """Filenames in medical imaging routinely carry patient identifiers.

    Asserted against the rendered log bytes rather than the record's fields, so
    it fails if a filename reaches the stream by any route at all.
    """
    client.post("/predict", files=_upload(name="NRIC_S1234567A_scan.tif"))
    assert log_lines, "nothing was logged"
    for line in log_lines:
        assert "NRIC_S1234567A" not in line
        assert "scan.tif" not in line


def test_request_id_is_returned_for_correlation(client: TestClient, log_lines):
    """A caller with a bad prediction must be able to find its log line."""
    response = client.post("/predict", files=_upload())
    header_id = response.headers["x-request-id"]
    logged = {json.loads(line).get("request_id") for line in log_lines}
    assert header_id in logged


# --- the real artefact -------------------------------------------------------


@requires_real_checkpoint
def test_shipped_checkpoint_matches_the_default_architecture(monkeypatch):
    """The trained weights must load into the architecture the service builds.

    `base_width` and `depth` are configuration, because a state_dict carries no
    architecture. This is the test that fails if the shipped checkpoint is ever
    replaced by one trained at a different width.
    """
    monkeypatch.setenv("UNET_MODEL_PATH", str(DEFAULT_MODEL_PATH))
    monkeypatch.delenv("UNET_BASE_WIDTH", raising=False)
    monkeypatch.setenv("UNET_DEVICE", "cpu")

    with TestClient(app) as real_client:
        body = real_client.get("/health").json()
        assert body["status"] == "ok"
        assert body["base_width"] == 32 and body["depth"] == 4

        prediction = real_client.post("/predict", files=_upload()).json()
        assert prediction["input"]["height"] == 256
        assert 0.0 <= prediction["foreground_fraction"] <= 1.0
