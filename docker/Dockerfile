FROM nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-dev python3-pip python3.12-venv build-essential git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --break-system-packages \
    torch==2.15.0 torchvision==0.29.2 --extra-index-url https://download.pytorch.org/whl/cu130
WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt
