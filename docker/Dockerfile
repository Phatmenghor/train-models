# syntax=docker/dockerfile:1
# Targets: runtime (API), training (worker), test. Models are never baked into the image.
# GPU build: --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

FROM python:3.12-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SHADOW_DATA=/data HF_HOME=/data/cache/huggingface HF_HUB_DISABLE_TELEMETRY=1 \
    MALLOC_TRIM_THRESHOLD_=100000
# APT_MIRROR: optional faster Debian mirror (packages are still signature-checked by apt).
ARG APT_MIRROR=
RUN if [ -n "$APT_MIRROR" ]; then sed -i "s#http://deb.debian.org#$APT_MIRROR#g" /etc/apt/sources.list.d/debian.sources; fi \
    && apt-get update && apt-get install -y --no-install-recommends ffmpeg fonts-khmeros fonts-noto-cjk libfribidi0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY docker/pip-retry /usr/local/bin/pip-retry
RUN sed -i 's/\r$//' /usr/local/bin/pip-retry && chmod 755 /usr/local/bin/pip-retry
# Optional local wheelhouse for builds with limited package index access.
ARG PIP_FIND_LINKS
ARG PIP_NO_INDEX
ARG PIP_TRUSTED_HOST
COPY requirements/api.txt requirements/constraints.tx[t] /app/requirements/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip-retry -r requirements/api.txt $(test -f requirements/constraints.txt && echo "-c requirements/constraints.txt")
RUN useradd --create-home --uid 10001 studio && mkdir -p /data/db && chown -R studio:studio /data

FROM base AS runtime
COPY --chown=studio:studio shadow /app/shadow
COPY --chown=studio:studio config /app/config
USER studio
CMD ["python", "-m", "uvicorn", "shadow.api:app", "--host", "0.0.0.0", "--port", "8600"]

FROM base AS training-deps
ARG TORCH_INDEX
ARG TORCH_WHEEL=torch
COPY requirements/base.txt /app/requirements/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip-retry -r requirements/base.txt $(test -f requirements/constraints.txt && echo "-c requirements/constraints.txt")
RUN --mount=type=cache,target=/root/.cache/pip pip-retry --index-url "${TORCH_INDEX}" "${TORCH_WHEEL}"
# Optional llama.cpp runtime for GGUF translation models.
ARG INSTALL_LLM=1
COPY requirements/llm.txt /app/requirements/
# The generic ARM64 wheel is built without dot-product kernels and translates far slower, so ARM64 builds
# from source for ARMv8.2 (Apple Silicon and other recent cores; not ARMv8.0 boards).
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "$INSTALL_LLM" != "1" ]; then exit 0; fi; \
    if [ "$(uname -m)" = "aarch64" ]; then \
      apt-get update && apt-get install -y --no-install-recommends build-essential cmake \
      && CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16" \
         pip-retry --no-binary llama-cpp-python -r requirements/llm.txt \
      && apt-get purge -y --auto-remove build-essential cmake && apt-get install -y --no-install-recommends libgomp1 \
      && rm -rf /var/lib/apt/lists/*; \
    else pip-retry --prefer-binary \
      --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu -r requirements/llm.txt; fi
COPY requirements/train.txt /app/requirements/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip-retry -r requirements/train.txt $(test -f requirements/constraints.txt && echo "-c requirements/constraints.txt")
# QLoRA needs bitsandbytes, which is only useful in a CUDA build.
COPY requirements/train-gpu.txt /app/requirements/
RUN --mount=type=cache,target=/root/.cache/pip \
    case "$TORCH_INDEX" in *cu1*) pip-retry -r requirements/train-gpu.txt ;; esac
# CTranslate2 loads cuBLAS and cuDNN from the wheels torch installed (absent in CPU images).
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib

FROM training-deps AS training
COPY --chown=studio:studio shadow /app/shadow
COPY --chown=studio:studio config /app/config
USER studio
CMD ["python", "-m", "shadow.jobs"]

FROM training-deps AS test
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgl1 libxkbcommon0 libglib2.0-0 \
    libfontconfig1 libdbus-1-3 fonts-noto-cjk && rm -rf /var/lib/apt/lists/*
COPY requirements/test.txt /app/requirements/
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "$(uname -m)" = "aarch64" ] && [ -f requirements/constraints.txt ]; then \
        grep -viE '^(PySide6|shiboken6)' requirements/constraints.txt > /tmp/test-constraints.txt && \
        pip-retry -r requirements/test.txt -c /tmp/test-constraints.txt && rm -f /tmp/test-constraints.txt; \
    else \
        pip-retry -r requirements/test.txt $(test -f requirements/constraints.txt && echo "-c requirements/constraints.txt"); \
    fi
ENV QT_QPA_PLATFORM=offscreen
COPY --chown=studio:studio . /app
USER studio
CMD ["python", "-m", "pytest", "-q"]
