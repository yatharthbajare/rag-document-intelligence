FROM node:22-slim AS web
WORKDIR /build
COPY eval/results.json eval/
COPY web/package.json web/package-lock.json web/
RUN cd web && npm ci
COPY web web
RUN cd web && npm run build

FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/models
# The CPU build of torch is a fraction of the size of the default one.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src src
RUN pip install --no-cache-dir ".[openai,anthropic]"
# Bake the models in, so the container starts without network access.
RUN python -c "from sidenote.config import Settings; from huggingface_hub import snapshot_download; \
  s = Settings(); [snapshot_download(m, ignore_patterns=['onnx/*', 'openvino/*', '*.bin']) \
  for m in (s.embedding_model, s.reranker_model)]"
ENV HF_HUB_OFFLINE=1
COPY samples samples
COPY --from=web /build/web/dist web/dist
RUN useradd --create-home sidenote && mkdir data && chown sidenote data
USER sidenote
VOLUME /app/data
EXPOSE 8000
HEALTHCHECK --start-period=60s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/api/health')"]
CMD ["sidenote", "serve", "--host", "0.0.0.0"]
