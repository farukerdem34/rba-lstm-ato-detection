FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY core ./core
COPY cli ./cli
COPY deploy ./deploy

RUN pip install --no-cache-dir ".[elastic,api]" pyyaml \
    && useradd --create-home --shell /bin/bash rba \
    && mkdir -p /var/lib/rba-lstm \
    && chown -R rba:rba /app /var/lib/rba-lstm

USER rba

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health', timeout=3)"

CMD ["rba-lstm", "worker", "--config", "/app/deploy/worker.yaml", "--ensure-template"]
