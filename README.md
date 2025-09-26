# Historical Case-Based ICU Vital Signs Intelligence Platform

AI-enhanced microservices architecture with ChromaDB vector RAG pipeline for clinical decision support.

## Architecture Overview

- **Manual Input**: Clinicians enter vital signs through Streamlit web interface
- **Vector RAG**: ChromaDB similarity search finds historical cases with metadata
- **AI Analysis**: AWS Bedrock (e.g., Claude 3) analyzes patterns and generates clinical recommendations
- **Dashboard**: Clinical decision support with ranked diagnoses and intervention plans

## Services

- `services/data-processing/`: Convert vital signs to vector embeddings
- `services/chromadb-retrieval/`: RAG retrieval with clinical metadata
- `services/openai-intelligence/`: Bedrock-powered clinical analysis
- `frontend/`: Streamlit clinical dashboard interface

## Quick Start

### Docker Compose (Recommended)

```bash
# 1. Setup environment
cp .env.example .env
# Edit .env file and configure AWS credentials (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION) and optional AWS_BEDROCK_MODEL_ID

# 2. Initialize ChromaDB (first time only)
docker-compose --profile setup up chromadb-setup

# 3. Start all services
docker-compose up --build

# 4. Access the application
# Frontend Dashboard: http://localhost:8501
# Data Processing API: http://localhost:8001/docs
# ChromaDB Retrieval API: http://localhost:8002/docs
# Clinical Intelligence API: http://localhost:8003/docs
```

### Manual Development Setup

```bash
# Clone TS2Vec for embeddings
git clone https://github.com/zhihanyue/ts2vec.git scripts/ts2vec

# Install dependencies
pip install -r requirements.txt

# Setup environment
cp .env.example .env
# Edit .env file with your configuration

# Setup ChromaDB knowledge base
python scripts/setup_chromadb.py

# Start services individually
# Terminal 1: Data Processing
cd services/data-processing && python -m uvicorn app.main:app --port 8001

# Terminal 2: ChromaDB Retrieval
cd services/chromadb-retrieval && python -m uvicorn app.main:app --port 8002

# Terminal 3: Clinical Intelligence (Bedrock)
cd services/openai-intelligence && python -m uvicorn app.main:app --port 8003

# Terminal 4: Frontend
cd frontend && streamlit run app.py --server.port 8501
```

### Environment Configuration

Copy `.env.example` to `.env` and configure:

- **AWS credentials**: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_REGION` for Bedrock access
- **AWS_BEDROCK_MODEL_ID**: Optional override for the Claude model deployed in Bedrock
- **Service URLs**: Default localhost URLs for development
- **RAG_OFFLINE_MODE**: Set to `true` for demo mode without AWS Bedrock

## Development Phases

1. **Data Preparation**: MIMIC-IV processing + TS2Vec embeddings
2. **ChromaDB RAG**: Unified vector knowledge base
3. **Microservices**: FastAPI services for processing, retrieval, AI analysis
4. **Frontend**: Clinical dashboard interface
5. **Deployment**: Docker + Kubernetes orchestration

## Clinical Intelligence Features

- Ranked diagnostic possibilities with confidence scores
- Evidence from similar historical cases
- Survival rates and treatment protocols
- Condition-specific intervention recommendations
- Real-time pattern analysis and clinical reasoning
