"""Structured request logging.

One JSON object per request, written to stdout. Stdout rather than a file
because the deployment target is a container, where log files are something to
mount, rotate and forget to clean up, and the runtime already captures the
stream. JSON rather than a formatted line because these get grepped and counted
far more often than they get read.

**What is deliberately not logged: the uploaded filename and the pixel data.**
Filenames in medical imaging routinely carry patient identifiers, and this is a
service that could be pointed at something other than a public de-identified
dataset. Shape, byte count and content type answer every operational question
worth asking -- was it the right size, how big, how slow -- without putting
anything identifying into a log stream that will be shipped somewhere else.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import Request

LOGGER_NAME = "unet_seg.service"


class JsonLineFormatter(logging.Formatter):
    """Renders a record as one JSON object per line.

    Anything the caller attaches via `extra={...}` is merged into the object, so
    handlers can add per-request fields without this formatter knowing about
    them.
    """

    _RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
        "message",
        "asctime",
        "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        payload.update(
            {k: v for k, v in record.__dict__.items() if k not in self._RESERVED}
        )
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Attach a single stdout handler to the service logger.

    Idempotent: uvicorn's reloader imports the app module more than once, and
    duplicate handlers would emit every line twice.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False  # don't also emit through uvicorn's root handler
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLineFormatter())
        logger.addHandler(handler)
    return logger


async def request_logging_middleware(request: Request, call_next):
    """Time every request and emit exactly one log line for it.

    Handlers add their own fields by writing into `request.state.log_extra`,
    which is merged in here. One line per request rather than several keeps a
    request's story in a single greppable object -- correlating three lines by
    request id is work nobody does at 2am.
    """
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    request.state.log_extra = {}

    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logging.getLogger(LOGGER_NAME).exception(
            "request failed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": 500,
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            },
        )
        raise

    latency_ms = (time.perf_counter() - started) * 1000.0
    response.headers["x-request-id"] = request_id

    logging.getLogger(LOGGER_NAME).info(
        "request",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "latency_ms": round(latency_ms, 2),
            **getattr(request.state, "log_extra", {}),
        },
    )
    return response
