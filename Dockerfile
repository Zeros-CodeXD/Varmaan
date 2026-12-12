FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VARMAAN_DEFAULT_COUNTRY=IN

WORKDIR /app

COPY pyproject.toml LICENSE README.md MODEL_CARD.md requirements.txt ./
COPY varmaan_agent ./varmaan_agent
COPY dataset ./dataset
COPY training ./training
COPY benchmarks ./benchmarks
COPY scripts ./scripts

RUN pip install --no-cache-dir -e . \
    && useradd --create-home --shell /bin/sh varmaan

USER varmaan
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/status', timeout=3)" || exit 1

CMD ["python", "-B", "-u", "varmaan_agent/studio_server.py", "--host", "0.0.0.0", "--port", "7860", "--public"]
