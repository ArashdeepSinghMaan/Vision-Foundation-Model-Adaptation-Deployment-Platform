FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY requirements/base.txt requirements/training.txt requirements/
RUN pip install --no-cache-dir -r requirements/training.txt
COPY . .
# Multi-GPU: docker run --gpus all --ipc=host IMAGE torchrun --nproc_per_node=2 -m training.train --config ...
ENTRYPOINT ["python", "-m", "training.train"]
