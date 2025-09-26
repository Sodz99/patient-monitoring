"""
ChromaDB RAG Retrieval Service - FastAPI
Provides similarity search endpoints for demo purposes.
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
import chromadb
import numpy as np
from chromadb.config import Settings
import numpy as np
import logging
from datetime import datetime
from pathlib import Path
import json
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ChromaDB RAG Retrieval Service",
    description="Vector similarity search for clinical cases with metadata enrichment",
    version="0.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

chromadb_client = None
clinical_collection = None


class SimilaritySearchRequest(BaseModel):
    embedding: List[float] = Field(..., description="Query embedding vector")
    n_results: int = Field(5, ge=1, le=20, description="Number of similar cases to return")
    diagnosis_filter: Optional[str] = Field(None, description="Filter by diagnosis type")
    outcome_filter: Optional[str] = Field(None, description="Filter by patient outcome")
    min_similarity: Optional[float] = Field(None, ge=0, le=1, description="Minimum similarity threshold")


class RAGContextRequest(BaseModel):
    embedding: List[float] = Field(..., description="Query embedding vector")
    max_cases: int = Field(10, ge=5, le=50, description="Maximum cases for context")
    include_statistics: bool = Field(True, description="Include aggregated statistics")


class ClinicalCase(BaseModel):
    case_id: str
    distance: float
    similarity_score: float
    diagnosis: str
    outcome: str
    survival_rate: float
    treatment_protocol: str
    time_to_diagnosis: str
    vital_signs_summary: Dict[str, Any]
    clinical_description: str


class SimilaritySearchResponse(BaseModel):
    query_info: Dict[str, Any]
    similar_cases: List[ClinicalCase]
    search_metadata: Dict[str, Any]


class RAGContextResponse(BaseModel):
    context_summary: Dict[str, Any]
    similar_cases: List[ClinicalCase]
    openai_context: str


class HealthStatus(BaseModel):
    status: str
    message: str
    timestamp: str


@app.on_event("startup")
async def startup_event():
    global chromadb_client, clinical_collection
    try:
        logger.info("Initializing ChromaDB connection...")
        # Use environment variable or default path
        persist_directory = Path(os.getenv("CHROMA_DB_PATH", "/app/chroma_db"))

        chromadb_client = chromadb.PersistentClient(
            path=str(persist_directory),
            settings=Settings(anonymized_telemetry=False)
        )

        clinical_collection = chromadb_client.get_collection("clinical_cases_rag")
        logger.info("Connected to ChromaDB collection")
    except Exception as exc:
        logger.error(f"Failed to initialize ChromaDB: {exc}")
        chromadb_client = None
        clinical_collection = None


@app.get("/health", response_model=HealthStatus)
async def health_check():
    status = "healthy" if clinical_collection is not None else "unhealthy"
    message = "Collection ready" if status == "healthy" else "ChromaDB not available"
    return HealthStatus(status=status, message=message, timestamp=datetime.now().isoformat())


@app.post("/search/similar", response_model=SimilaritySearchResponse)
async def search_similar_cases(request: SimilaritySearchRequest):
    if clinical_collection is None:
        raise HTTPException(status_code=503, detail="ChromaDB collection not available")

    where_filter = {}
    if request.diagnosis_filter:
        where_filter["diagnosis"] = request.diagnosis_filter
    if request.outcome_filter:
        where_filter["outcome"] = request.outcome_filter

    results = clinical_collection.query(
        query_embeddings=[request.embedding],
        n_results=request.n_results,
        where=where_filter if where_filter else None,
        include=["metadatas", "documents", "distances"],
    )

    similar_cases: List[ClinicalCase] = []
    for case_id, metadata, document, distance in zip(
        results["ids"][0],
        results["metadatas"][0],
        results["documents"][0],
        results["distances"][0],
    ):
        distance_value = float(distance)
        similarity_score = 1.0 / (1.0 + distance_value)
        if request.min_similarity and similarity_score < request.min_similarity:
            continue

        similar_cases.append(
            ClinicalCase(
                case_id=case_id,
                distance=distance_value,
                similarity_score=float(similarity_score),
                diagnosis=metadata["diagnosis"],
                outcome=metadata["outcome"],
                survival_rate=float(metadata.get("survival_rate", 0.0)),
                treatment_protocol=metadata.get("treatment_protocol", ""),
                time_to_diagnosis=metadata.get("time_to_diagnosis", ""),
                vital_signs_summary={
                    "mean_hr": float(metadata.get("mean_hr", 0.0)),
                    "mean_systolic_bp": float(metadata.get("mean_systolic_bp", 0.0)),
                    "mean_spo2": float(metadata.get("mean_spo2", 0.0)),
                    "hr_trend": metadata.get("hr_trend", "stable"),
                    "bp_trend": metadata.get("bp_trend", "stable"),
                },
                clinical_description=document,
            )
        )

    response = SimilaritySearchResponse(
        query_info={
            "embedding_dimensions": len(request.embedding),
            "filters_applied": where_filter,
        },
        similar_cases=similar_cases,
        search_metadata={
            "total_found": len(similar_cases),
            "generated_at": datetime.now().isoformat(),
        },
    )
    return response


@app.post("/search/rag-context", response_model=RAGContextResponse)
async def get_rag_context(request: RAGContextRequest):
    if clinical_collection is None:
        raise HTTPException(status_code=503, detail="ChromaDB collection not available")

    results = clinical_collection.query(
        query_embeddings=[request.embedding],
        n_results=request.max_cases,
        include=["metadatas", "documents", "distances"],
    )

    similar_cases: List[ClinicalCase] = []
    diagnosis_groups: Dict[str, List[ClinicalCase]] = {}

    for case_id, metadata, document, distance in zip(
        results["ids"][0],
        results["metadatas"][0],
        results["documents"][0],
        results["distances"][0],
    ):
        distance_value = float(distance)
        similarity_score = 1.0 / (1.0 + distance_value)
        clinical_case = ClinicalCase(
            case_id=case_id,
            distance=distance_value,
            similarity_score=float(similarity_score),
            diagnosis=metadata["diagnosis"],
            outcome=metadata["outcome"],
            survival_rate=float(metadata.get("survival_rate", 0.0)),
            treatment_protocol=metadata.get("treatment_protocol", ""),
            time_to_diagnosis=metadata.get("time_to_diagnosis", ""),
            vital_signs_summary={
                "mean_hr": float(metadata.get("mean_hr", 0.0)),
                "mean_systolic_bp": float(metadata.get("mean_systolic_bp", 0.0)),
                "mean_spo2": float(metadata.get("mean_spo2", 0.0)),
                "hr_trend": metadata.get("hr_trend", "stable"),
                "bp_trend": metadata.get("bp_trend", "stable"),
            },
            clinical_description=document,
        )
        similar_cases.append(clinical_case)
        diagnosis_groups.setdefault(metadata["diagnosis"], []).append(clinical_case)

    context_summary = {
        "total_similar_cases": len(similar_cases),
        "generated_at": datetime.now().isoformat(),
        "diagnosis_distribution": {diag: len(cases) for diag, cases in diagnosis_groups.items()},
        "average_similarity": float(np.mean([case.similarity_score for case in similar_cases])) if similar_cases else 0.0,
    }

    summary_lines = ["=== CLINICAL CONTEXT ==="]
    for diagnosis, cases in diagnosis_groups.items():
        summary_lines.append(f"Diagnosis: {diagnosis} ({len(cases)} cases)")
        top_case = max(cases, key=lambda c: c.similarity_score)
        summary_lines.append(
            f"  Top match: {top_case.similarity_score:.0%} similarity – {top_case.treatment_protocol}"
        )
    openai_context = "\n".join(summary_lines)

    return RAGContextResponse(
        context_summary=context_summary,
        similar_cases=similar_cases,
        openai_context=openai_context,
    )


@app.get("/search/cases/{case_id}")
async def get_case_details(case_id: str):
    if clinical_collection is None:
        raise HTTPException(status_code=503, detail="ChromaDB collection not available")

    results = clinical_collection.get(ids=[case_id], include=["metadatas", "documents"])
    if not results["ids"]:
        raise HTTPException(status_code=404, detail="Case not found")

    return {
        "case_id": case_id,
        "metadata": results["metadatas"][0],
        "clinical_description": results["documents"][0],
        "retrieved_at": datetime.now().isoformat(),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8002)
