FROM nvcr.io/nvidia/pytorch:24.08-py3
WORKDIR /workspace
COPY requirements requirements
RUN pip install --no-cache-dir -r requirements/dev.txt
# Includes TensorRT, Nsight Systems CLI and CUDA toolkit from the NGC base image.
