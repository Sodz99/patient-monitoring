FROM python:3.10-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY services/openai-intelligence /app

ENV AWS_BEDROCK_MODEL_ID=anthropic.claude-3-sonnet-20240229-v1:0

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8003"]
