# Optional container (not built or tested by the authors): an NVIDIA PyTorch base for CUDA, gcc and Python 3.12, with
# the pinned wheels of requirements.txt installed over its own torch.
#   docker build -t init-candidates .
#   docker run --gpus all --ipc=host --shm-size=64g -v $PWD/data:/work/data -v $PWD/runs:/work/runs -v $HOME/.cache/huggingface:/root/.cache/huggingface -it init-candidates
FROM nvcr.io/nvidia/pytorch:25.03-py3
RUN apt-get update && apt-get install -y --no-install-recommends pigz && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY requirements.txt requirements-data.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-data.txt
COPY . .
