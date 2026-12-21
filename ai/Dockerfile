# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
ARG INSTALL_OCR=false
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY pyproject.toml ./
COPY ai_service ./ai_service
COPY ai_api ./ai_api
RUN python -m venv /opt/venv && /opt/venv/bin/pip install . \
 && if [ "$INSTALL_OCR" = "true" ]; then /opt/venv/bin/pip install ".[ocr]"; fi

FROM python:3.12-slim
ARG INSTALL_OCR=false
RUN if [ "$INSTALL_OCR" = "true" ]; then apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 poppler-utils && rm -rf /var/lib/apt/lists/*; fi \
 && useradd --system --uid 10001 --create-home app && mkdir -p /data && chown app /data
COPY --from=build /opt/venv /opt/venv
COPY data/protocol_rules /app/protocol_rules
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 ENV=production PORT=8080 DATA_DIR=/data \
    PROTOCOL_RULES_DIR=/app/protocol_rules PADDLE_PDX_CACHE_HOME=/data/paddlex
USER app
WORKDIR /app
VOLUME /data
EXPOSE 8080
HEALTHCHECK --interval=60s --timeout=5s --start-period=60s --start-interval=10s CMD python -c "import os,urllib.request as u;u.urlopen('http://127.0.0.1:%s/health'%os.environ.get('PORT','8080'),timeout=4)"
CMD ["sh", "-c", "exec uvicorn ai_api.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --no-server-header"]
