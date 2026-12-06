FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BEAT_MANAGER_HOST=0.0.0.0 \
    BEAT_MANAGER_PORT=8000 \
    BEAT_MANAGER_DB_PATH=/data/beat_library.db

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    mkdir -p /data /samples

VOLUME ["/data", "/samples"]

EXPOSE 8000

CMD ["beat-manager", "serve", "--host", "0.0.0.0", "--port", "8000"]
