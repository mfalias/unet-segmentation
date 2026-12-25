# Inference service image.
#
# The weights are NOT baked in. They are ~31 MB, gitignored, and published as a
# release asset rather than committed, so the image expects them mounted at
# /app/models (see "Running the service" in the README). That keeps the image
# rebuildable without network access to a release, and means a new checkpoint
# does not require a new image -- the service reports the checkpoint's content
# hash as its model version, so which weights are loaded is always visible at
# /health rather than implied by the image tag.

# Pinned by digest, so every build starts from the same base image. Security
# fixes to the base arrive only when this digest is updated. Read 2026-12-25.
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f

# Dependencies first, as their own layer: they change far less often than the
# source, so editing a .py file does not re-download torch.
WORKDIR /app
COPY requirements-service.txt .

# CPU-only torch. The PyPI wheel pulls the full CUDA runtime (~2 GB of nvidia-*
# packages) that can never be used here -- this service resolves to CPU in a
# container and does not auto-select a GPU.
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        -r requirements-service.txt

COPY src/ /app/src/

# Non-root. A segmentation service has no business running as uid 0, and the
# fixed uid keeps file ownership predictable when models/ is bind-mounted.
RUN useradd --create-home --uid 10001 appuser
USER appuser

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    UNET_MODEL_PATH=/app/models/unet_v2.pt \
    UNET_DEVICE=cpu

EXPOSE 8000

# start-period covers weight loading plus the warmup forward pass, which take a
# few seconds -- without it the container would be marked unhealthy while it is
# still legitimately starting. urllib rather than curl: the slim image has no
# curl, and adding one to run a health check is a package to patch forever.
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]

CMD ["uvicorn", "unet_seg.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
