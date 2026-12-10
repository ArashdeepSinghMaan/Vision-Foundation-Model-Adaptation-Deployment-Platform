FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements/serving.txt requirements/serving.txt
RUN pip install --no-cache-dir -r requirements/serving.txt
COPY common common
COPY foundation_models foundation_models
COPY monitoring monitoring
COPY optimization/__init__.py optimization/__init__.py
COPY optimization/onnx optimization/onnx
COPY serving serving
COPY configs configs
ENV VFP_SERVING_CONFIG=configs/deployment/serving.yaml PYTHONUNBUFFERED=1
EXPOSE 8080
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8080/health')"
CMD ["uvicorn", "serving.api.app:app", "--host", "0.0.0.0", "--port", "8080"]
