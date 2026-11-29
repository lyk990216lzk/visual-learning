# syntax=docker/dockerfile:1.7

# 目标运行环境：x86_64、NVIDIA Tesla T4、驱动 580+、CUDA 13、Linux 服务器。
# 系统盘剩余空间有限，因此使用构建阶段 + 精简运行镜像，并排除 uv 下载缓存。

# ------------------------------------------------------------------
# 依赖构建阶段
# ------------------------------------------------------------------
FROM python:3.10-slim-bookworm AS dependencies

COPY --from=ghcr.io/astral-sh/uv:0.11.17 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON=3.10 \
    UV_CONCURRENT_DOWNLOADS=8 \
    UV_HTTP_TIMEOUT=300

WORKDIR /app

COPY pyproject.toml uv.lock /app/

# 缓存只存在于 Docker 构建缓存中，不进入最终镜像。
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv sync --frozen --no-dev --no-install-project


# ------------------------------------------------------------------
# 精简运行阶段
# ------------------------------------------------------------------
FROM python:3.10-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/venv/bin:$PATH \
    TZ=Asia/Shanghai \
    DJANGO_SETTINGS_MODULE=config.settings \
    IR_DB_ENGINE=sqlite \
    IR_DATA_DIR=/app/backend/data \
    OMP_NUM_THREADS=8 \
    MKL_NUM_THREADS=8 \
    TORCH_CUDA_ARCH_LIST=7.5 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TORCH_HOME=/app/backend/data/cache/torch \
    YOLO_CONFIG_DIR=/app/backend/data/cache/ultralytics \
    MPLCONFIGDIR=/app/backend/data/cache/matplotlib \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libsm6 \
        libxext6 \
        libxrender1 \
        tzdata \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime \
    && echo $TZ > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 同一 Python 基础版本下复用依赖环境，不复制 uv 缓存和 uv 可执行文件。
COPY --from=dependencies /opt/venv /opt/venv

# 仅复制运行所需代码和已经构建好的前端。
COPY backend/manage.py /app/backend/manage.py
COPY backend/config /app/backend/config
COPY backend/apps /app/backend/apps
COPY backend/ml /app/backend/ml
COPY frontend/dist /app/frontend/dist

RUN mkdir -p \
        /app/backend/data \
        /app/backend/data/cache/torch \
        /app/backend/data/cache/ultralytics \
        /app/backend/data/cache/matplotlib \
        /app/backend/media \
    && ln -s /app/backend/data/db.sqlite3 /app/backend/db.sqlite3

VOLUME ["/app/backend/data", "/app/backend/media"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health/', timeout=3)"]

WORKDIR /app/backend

# 默认 SQLite 可直接单容器运行；Compose 会覆盖成 MySQL。
CMD ["sh", "-c", "python manage.py migrate --noinput && python manage.py create_default_user && exec python manage.py runserver 0.0.0.0:8000 --noreload"]
