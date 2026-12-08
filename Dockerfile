# Reranker server image. Needs an NVIDIA GPU at run time (docker run --gpus all).
# Python 3.14 matches the environment you already tested the server in.
FROM python:3.14-slim

# gcc is required: Triton (used by PyTorch / bitsandbytes) compiles small GPU kernels at first use.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so Docker caches this slow layer when only code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py ./

# Model weights are cached here; mount a volume on /models so they download only once.
ENV HF_HOME=/models \
    RERANKER_PORT=8000 \
    RERANKER_RUNS_DIR=/app/runs \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# "Is the process alive" (the model may still be loading; use /ready for that).
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"

CMD ["python", "app.py"]