FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY dashboard ./dashboard
COPY scripts ./scripts

RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu \
      "numpy>=1.26,<2" \
      "scipy>=1.11" \
      "scikit-learn>=1.4" \
      "torch>=2.2" \
      "onnx>=1.16" \
      "onnxruntime>=1.18" \
      "fastapi>=0.111" \
      "uvicorn[standard]>=0.30" \
      "pydantic>=2.7" \
      "prometheus-client>=0.20" \
      "streamlit>=1.36" \
      "plotly>=5.22" \
      "httpx>=0.27" \
      "matplotlib>=3.8" \
      "pandas>=2.2" && \
    pip install --no-deps --no-build-isolation -e .

RUN mkdir -p /app/data /app/artifacts /app/reports && \
    useradd --create-home --shell /bin/bash surroguard && \
    chown -R surroguard:surroguard /app

USER surroguard

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "surroguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
