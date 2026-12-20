# Reproducible image for the solver (W9: there was no Docker at all).
#
#   docker build -t math-solver .
#   docker run --rm -p 8000:8000 math-solver            # serve the web app
#   docker run --rm math-solver python -m pytest -q     # run the tests
#   docker run --rm -v "$PWD/results:/app/results" math-solver python evaluate.py
#
# The image ships the trained model that is in model/. To retrain inside the
# container, mount a data volume and run train.py -- it needs the MNIST download.
FROM python:3.13-slim-bookworm

# libgl/libglib are needed by OpenCV even in the headless build
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    OMP_NUM_THREADS=2

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY mathsolver ./mathsolver
COPY scripts ./scripts
COPY static ./static
COPY tests ./tests
COPY app.py train.py evaluate.py ./
COPY model ./model

# don't run the server as root
RUN useradd --create-home --uid 10001 solver \
    && mkdir -p data/collected results \
    && chown -R solver:solver /app
USER solver

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["python", "app.py", "--serve", "--host", "0.0.0.0", "--port", "8000"]
