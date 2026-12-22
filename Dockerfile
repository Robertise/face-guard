# FaceGuard on the CPU: ONNX Runtime, MediaPipe and the Gradio app. No PyTorch, no CUDA.
FROM python:3.12-slim

# MediaPipe loads these at runtime even without a display.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libegl1 libgles2 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[app]"

COPY configs ./configs
COPY models ./models
# Fetches the two MediaPipe files and checks them against pinned hashes.
RUN faceguard setup \
    && useradd --create-home faceguard \
    && mkdir -p data \
    && chown -R faceguard data
USER faceguard

EXPOSE 7860
CMD ["faceguard", "app", "--host", "0.0.0.0", "--port", "7860"]
