# Production RunPod Serverless image for openbmb/VoxCPM2
# Base: official pytorch/pytorch CUDA 12.6.3 + PyTorch 2.7.1 runtime (~3.1 GB vs 8.4 GB pod image)
# Single clean /opt/conda/bin Python 3.11 environment, zero pod bloat, no CUDA 12.8 throttling.
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/runpod-volume/huggingface-cache \
    HF_HUB_CACHE=/runpod-volume/huggingface-cache/hub

WORKDIR /app

# Verify base CUDA PyTorch environment and lock torch/torchaudio so pip never replaces CUDA wheels
RUN python3 -c "import sys, torch, torchaudio; assert torch.version.cuda, 'No CUDA'; print('Base:', sys.executable, sys.version.split()[0], 'torch:', torch.__version__, 'torchaudio:', torchaudio.__version__, 'CUDA:', torch.version.cuda)" && \
    python3 -c "import torch, torchaudio; print('torch==' + torch.__version__.split('+')[0]); print('torchaudio==' + torchaudio.__version__.split('+')[0])" > /tmp/torch-constraints.txt

# System audio libs required by soundfile, torchaudio, and torchcodec
RUN apt-get update && \
    apt-get install -y --no-install-recommends libsndfile1 ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# Two-step pip install: voxcpm's unused gradio dep pins tomlkit<0.15 while runpod 2.5.0 needs tomlkit>=0.15.2.
# Installing voxcpm+soundfile first, then runpod second resolves cleanly and preserves CUDA torch via constraints.
RUN python3 -m pip install --no-cache-dir -c /tmp/torch-constraints.txt \
      voxcpm==2.0.3 \
      soundfile==0.14.0 && \
    python3 -m pip install --no-cache-dir -c /tmp/torch-constraints.txt \
      runpod==2.5.0 && \
    rm -f /tmp/torch-constraints.txt

# Bake handler into image (zero runtime pip install, zero secrets)
COPY worker_handler.py /app/worker_handler.py

# Sanity-check imports and verify CUDA torch remained intact (no GPU required)
RUN python3 -c "import torch, torchaudio, soundfile, runpod; from voxcpm import VoxCPM; assert torch.version.cuda, 'CPU-only torch!'; print('Imports OK:', torch.__version__, 'CUDA:', torch.version.cuda)"

CMD ["python3", "-u", "/app/worker_handler.py"]
