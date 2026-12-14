# OcuLens AI v3.3.2 — Portable RunPod GPU Pod Dockerfile
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OCULENS_PERSISTENT_ROOT=/workspace/oculens \
    OCULENS_SCRATCH_DIR=/tmp/oculens_scratch

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 ca-certificates git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/oculens-ai
COPY platforms/runpod/requirements-pinned.txt /tmp/requirements-pinned.txt
RUN pip install --no-cache-dir -r /tmp/requirements-pinned.txt

COPY . /opt/oculens-ai

CMD ["bash"]
