# Image for the Kubeflow pipeline steps (each step = one pod from this image).
# Contains our training libraries + code, but NO data and NO secrets:
#  - data is fetched per run with `dvc get` (for an exact git commit)
#  - credentials come from a Kubernetes Secret as environment variables
FROM python:3.12-slim

# git: `dvc get` clones the GitHub repo to find the data version of a commit
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements.txt "dvc[s3]==3.59.2"

COPY src/ src/
COPY configs/ configs/
COPY pipelines/__init__.py pipelines/__init__.py
COPY pipelines/kubeflow/ pipelines/kubeflow/

ENV PYTHONPATH=/app \
    FEAST_USAGE=False \
    LOKY_MAX_CPU_COUNT=2 \
    MPLCONFIGDIR=/tmp/matplotlib

# Run as a normal user, not root
RUN useradd --create-home mluser
USER mluser
