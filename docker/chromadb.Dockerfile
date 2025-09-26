FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir chromadb==0.4.15

# Copy knowledge base scripts
COPY scripts/setup_chromadb.py /app/setup_chromadb.py
COPY scripts/validate_embeddings.py /app/validate_embeddings.py

# Default volume for persistence
VOLUME ["/app/chroma_db"]

CMD ["python", "setup_chromadb.py"]
