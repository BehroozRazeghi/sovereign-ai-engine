# SPDX-License-Identifier: Apache-2.0
# The gateway: API keys, limits, metrics, audit log and web UI in front of a model server on your network.
#   docker build -t sovereign-ai-gateway .
#   docker run --rm -p 127.0.0.1:8000:8000 -e SOVAI_UPSTREAM=http://llama:8080/v1 sovereign-ai-gateway
# docker-compose.yml starts it together with llama.cpp (CPU) or vLLM (GPU).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HOME=/tmp \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
RUN mkdir -p /audit && chown 65534:65534 /audit
WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src src
RUN pip install '.[api]'
USER 65534
VOLUME ["/audit"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=4)"
# Cloud Run and similar platforms set PORT; default to 8000 elsewhere.
CMD ["sh", "-c", "exec sovai gateway --host 0.0.0.0 --port ${PORT:-8000}"]
