FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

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

ENTRYPOINT ["varmaan"]
CMD ["--help"]
