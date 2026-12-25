# Serving image: only the API and its three dependencies (FastAPI, Uvicorn, Jinja2).
# No Polars/LightGBM: the batch job already did the ML work, so the image stays small.
# The recommendations database and photos are mounted at runtime (see docker-compose.yml),
# never baked in: the H&M data must not be redistributed.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv

WORKDIR /app
# Exact versions (with hashes) from uv.lock, for the "serve" group only.
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --only-group serve --no-emit-project -o requirements.txt \
    && uv pip install --system --no-cache --require-hashes -r requirements.txt

COPY src/ src/
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    FASHION_SERVING_DIR=/data

RUN useradd --uid 10001 --no-create-home app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "fashion_recommender.api:app", "--host", "0.0.0.0", "--port", "8000"]
