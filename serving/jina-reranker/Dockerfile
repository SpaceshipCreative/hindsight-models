FROM vllm/vllm-openai:v0.32.0

WORKDIR /app
COPY server.py /app/server.py

ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV RERANKER_MODEL_PATH=/model
ENV RERANKER_MODEL_NAME=jinaai/jina-reranker-v3.5
ENV CUDA_MEMORY_FRACTION=0.10

EXPOSE 8003
ENTRYPOINT ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8003"]
