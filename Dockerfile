# Production RunPod Serverless image for openbmb/VoxCPM2
# Base: verified official runpod/pytorch CUDA 12.6.3 + PyTorch 2.7.1 + Ubuntu 24.04 (Python 3.12)
# Satisfies voxcpm==2.0.3 (torch>=2.5.0, torchaudio>=2.5.0, torchcodec>=1.0.0) & runpod==2.5.0 (Python>=3.11)
# Eliminates minCudaVersion: 12.8 throttling and runtime pip install hangs.
FROM runpod/pytorch:0.7.0-cu1263-torch271-ubuntu2404

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/runpod-volume/huggingface-cache \
    HF_HUB_CACHE=/runpod-volume/huggingface-cache/hub

WORKDIR /app

# System audio libs required by soundfile, torchaudio, and torchcodec
RUN apt-get update && \
    apt-get install -y --no-install-recommends libsndfile1 ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# Two-step pip install per RunPod gotcha: install voxcpm + soundfile first, then
# scope --ignore-installed strictly to cryptography + runpod (Debian-managed cryptography)
RUN pip install --no-cache-dir --break-system-packages \
      voxcpm==2.0.3 \
      soundfile==0.14.0 && \
    pip install --no-cache-dir --break-system-packages --ignore-installed \
      cryptography \
      runpod==2.5.0

# Bake handler into image (zero runtime pip install, zero secrets)
COPY worker_handler.py /app/worker_handler.py

# Sanity-check imports at build time (no GPU required)
RUN python3 -c "import torch, torchaudio, soundfile, runpod; from voxcpm import VoxCPM; print('Imports OK:', torch.__version__)"

CMD ["python3", "-u", "/app/worker_handler.py"]
