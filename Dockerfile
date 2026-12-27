FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY core ./core
COPY cli ./cli
COPY deploy ./deploy

RUN uv sync --frozen --no-dev --extra elastic --extra api --no-install-package torch \
    && uv pip install --python /app/.venv/bin/python --no-cache --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0"


FROM python:3.12-slim AS runtime

WORKDIR /app

RUN useradd --create-home --shell /bin/bash rba \
    && mkdir -p /var/lib/rba-lstm \
    && chown -R rba:rba /app /var/lib/rba-lstm

COPY --from=builder --chown=rba:rba /app/.venv /app/.venv
COPY --from=builder --chown=rba:rba /app/core /app/core
COPY --from=builder --chown=rba:rba /app/cli /app/cli
COPY --from=builder --chown=rba:rba /app/deploy /app/deploy

ENV PATH="/app/.venv/bin:$PATH"

USER rba

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health', timeout=3)"

CMD ["rba-lstm", "worker", "--config", "/app/deploy/worker.yaml", "--ensure-template"]
