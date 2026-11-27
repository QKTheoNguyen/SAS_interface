FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ARG APP_UID=1007
ARG APP_GID=1007
# Must match SVA_REVISION in models/streamvoiceanon/adapter.py (root fs is read-only at runtime).
ARG SVA_REVISION=3684dff8e8706b306e6d1f0217a1f79968bbb966

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/usr/local/bin:/opt/uv-python/bin:${PATH}" \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_CACHE_DIR=/tmp/uv-cache \
    UV_LINK_MODE=hardlink \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      cmake \
      curl \
      ffmpeg \
      git \
      libsndfile1 \
            pkg-config \
        && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
        && install -m 0755 /root/.local/bin/uv /usr/local/bin/uv \
        && install -m 0755 /root/.local/bin/uvx /usr/local/bin/uvx

WORKDIR /workspace
COPY . /workspace

RUN uv python install 3.11 \
    && uv sync --project gateway --python 3.11 --no-dev \
    && uv sync --project workers/tvtsyn --python 3.11 --no-dev \
    && uv sync --project workers/vpc --python 3.11 --no-dev \
    && uv sync --project workers/quickconvert --python 3.11 --no-dev \
    && uv sync --project workers/streamvoiceanon --python 3.11 --no-dev \
    && uv sync --project workers/metrics --python 3.11 --no-dev \
    && uv sync --project workers/pii --python 3.11 --no-dev \
    && uv cache clean \
    && rm -rf /tmp/uv-cache \
    && groupadd --gid "${APP_GID}" sas \
    && useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --shell /usr/sbin/nologin sas \
    && ln -sfn "/cache/huggingface/hub/models--Plachta--StreamVoiceAnon/snapshots/${SVA_REVISION}" \
         third_party/StreamVoiceAnon/pretrained_checkpoints \
    && mkdir -p /workspace/logs /cache/huggingface /cache/torch /cache/uv /cache/compile /cache/moonshine_voice \
    && chown -R "${APP_UID}:${APP_GID}" /workspace/logs /cache /home/sas

ENV HOME=/home/sas \
    SAS_REQUIRE_AUTH=1 \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    UV_CACHE_DIR=/cache/uv \
    NUMBA_CACHE_DIR=/cache/numba \
    UV_NO_SYNC=1 \
    TMPDIR=/tmp

USER sas
EXPOSE 8000
CMD ["./run.sh"]