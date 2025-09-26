"""
Clinical Intelligence Service (AWS Bedrock) - FastAPI
Generates clinical analysis, ranked diagnoses, and intervention plans from RAG context.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

# Load environment variables from .env file
load_dotenv()
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import boto3
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------------------
# FastAPI application setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Clinical Intelligence Service",
    description="Transforms RAG context into clinical insights using AWS Bedrock models",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Pydantic models for request/response payloads
# ---------------------------------------------------------------------------
class PatientState(BaseModel):
    """Patient vital state passed from frontend or RAG orchestrator."""

    vitals: Dict[str, float] = Field(..., description="Latest vital sign readings")
    clinical_flags: List[str] = Field(default_factory=list, description="Detected clinical alerts")
    narrative: Optional[str] = Field(None, description="Free-form clinician notes")


class SimilarCase(BaseModel):
    """Representation of a similar historical case returned from ChromaDB."""

    case_id: str
    diagnosis: str
    outcome: str
    similarity: float = Field(..., ge=0.0, le=1.0)
    survival_rate: Optional[float] = Field(None, ge=0.0, le=1.0)
    treatment_protocol: Optional[str] = None
    evidence_strength: Optional[str] = None


class ClinicalAnalysisRequest(BaseModel):
    """Payload for comprehensive clinical analysis."""

    patient_state: PatientState
    rag_context: str = Field(..., description="Formatted context string from RAG layer")
    similar_cases: List[SimilarCase] = Field(default_factory=list)
    request_id: Optional[str] = None


class DiagnosisHypothesis(BaseModel):
    """Ranked diagnosis entry returned to frontend."""

    name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    similarity: Optional[float] = Field(None, ge=0.0, le=1.0)
    survival_rate: Optional[float] = Field(None, ge=0.0, le=1.0)
    reasoning: str
    supporting_cases: List[str] = Field(default_factory=list)

    @validator("confidence", "similarity", pre=True, always=True)
    def _round_float(cls, value):  # noqa: D401 - concise validator
        """Clamp floats to [0, 1] and round for stable UI output."""
        if value is None:
            return value
        return round(max(0.0, min(1.0, float(value))), 3)


class WorkupRecommendation(BaseModel):
    """Diagnostic workup actions grouped by priority."""

    priority: str = Field(..., description="HIGH/MODERATE/LOW")
    actions: List[str]
    rationale: str


class InterventionPlan(BaseModel):
    """Condition specific intervention plan entries."""

    condition: str
    steps: List[str]
    expected_response_window: str
    contingency_plan: Optional[str] = None


class ClinicalAnalysisResponse(BaseModel):
    """Structured payload consumed by the dashboard."""

    request_id: Optional[str]
    generated_at: str
    ranked_diagnoses: List[DiagnosisHypothesis]
    diagnostic_workup: List[WorkupRecommendation]
    intervention_guidance: List[InterventionPlan]
    narrative_summary: str
    audit_trail: Dict[str, Any]


class DiagnosesOnlyRequest(BaseModel):
    """Simplified payload focused on ranking diagnoses."""

    rag_context: str
    similar_cases: List[SimilarCase] = Field(default_factory=list)


class DiagnosesOnlyResponse(BaseModel):
    """Response for /analyze/diagnoses endpoint."""

    generated_at: str
    ranked_diagnoses: List[DiagnosisHypothesis]
    evidence_summary: str


class InterventionRequest(BaseModel):
    """Payload for intervention planning endpoint."""

    rag_context: str
    target_conditions: List[str] = Field(default_factory=list)
    clinical_constraints: Optional[str] = None


class InterventionResponse(BaseModel):
    """Response with structured intervention guidance."""

    generated_at: str
    intervention_guidance: List[InterventionPlan]
    universal_actions: List[str]


class HealthStatus(BaseModel):
    status: str
    message: str
    model: Optional[str] = None
    telemetry: Dict[str, Any]
    timestamp: str


# ---------------------------------------------------------------------------
# AWS Bedrock client wrapper with retry logic and offline fallbacks
# ---------------------------------------------------------------------------
class BedrockClinicalClient:
    """Encapsulates AWS Bedrock access with graceful fallbacks."""

    def __init__(self) -> None:
        self.model_id = os.getenv(
            "AWS_BEDROCK_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0"
        )
        if not self.model_id:
            self.model_id = "anthropic.claude-3-sonnet-20240229-v1:0"

        region_env = os.getenv("AWS_BEDROCK_REGION") or os.getenv("AWS_REGION")
        self.region = region_env or "us-east-1"

        temperature_env = os.getenv("AWS_BEDROCK_TEMPERATURE", "0.2")
        max_tokens_env = os.getenv("AWS_BEDROCK_MAX_TOKENS", "1024")
        top_p_env = os.getenv("AWS_BEDROCK_TOP_P", "0.9")

        self.temperature = float(temperature_env or 0.2)
        self.max_tokens = int(max_tokens_env or 1024)
        self.top_p = float(top_p_env or 0.9)
        self.enabled = bool(self.model_id)

        self.client = None
        if self.enabled:
            try:
                self.client = boto3.client("bedrock-runtime", region_name=self.region)
                logger.info(
                    "AWS Bedrock client initialized with model %s in region %s",
                    self.model_id,
                    self.region,
                )
            except (BotoCoreError, ClientError) as exc:
                logger.warning(
                    "Failed to initialize Bedrock client (%s); service will use heuristic responses",
                    exc,
                )
                self.enabled = False

    async def create_chat_completion(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Invoke Bedrock model; fall back to heuristics on failure."""
        if not self.enabled or self.client is None:
            return self._mock_completion(messages)

        payload = self._build_request_payload(messages)
        try:
            response = await asyncio.to_thread(
                self.client.invoke_model,
                modelId=self.model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(payload),
            )
        except (BotoCoreError, ClientError) as exc:
            logger.warning("Bedrock invocation failed: %s", exc)
            raise HTTPException(status_code=502, detail=f"Bedrock invocation failed: {exc}") from exc

        body = response.get("body")
        if hasattr(body, "read"):
            raw = body.read()
        else:
            raw = body

        try:
            decoded = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            logger.error("Failed to decode Bedrock response: %s", exc)
            raise HTTPException(status_code=502, detail="Malformed response from Bedrock") from exc

        model_text = self._extract_text(decoded)
        if not model_text:
            logger.warning("Bedrock response did not contain text content; using fallback")
            fallback = self._mock_completion(messages)
            fallback["fallback_reason"] = "Empty response from Bedrock"
            return fallback

        try:
            return json.loads(model_text)
        except json.JSONDecodeError:
            logger.warning("Bedrock response not valid JSON; returning heuristic fallback")
            fallback = self._mock_completion(messages)
            fallback["fallback_reason"] = "Bedrock response not JSON"
            fallback["raw_model_output"] = model_text
            return fallback

    def _build_request_payload(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Convert chat messages to the Bedrock message schema."""
        system_prompt_parts: List[str] = []
        chat_messages: List[Dict[str, Any]] = []

        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            if role == "system":
                system_prompt_parts.append(content)
                continue

            # Bedrock currently recognises 'user' and 'assistant' roles
            mapped_role = role if role in {"user", "assistant"} else "user"
            chat_messages.append(
                {
                    "role": mapped_role,
                    "content": [{"type": "text", "text": content}],
                }
            )

        payload: Dict[str, Any] = {
            "messages": chat_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
        }

        if system_prompt_parts:
            payload["system"] = "\n".join(part.strip() for part in system_prompt_parts if part)

        return payload

    @staticmethod
    def _extract_text(response_payload: Dict[str, Any]) -> str:
        """Pull combined text content from a Bedrock response body."""
        if not isinstance(response_payload, dict):
            return ""

        if "content" in response_payload:
            chunks = []
            for part in response_payload.get("content", []) or []:
                if isinstance(part, dict) and part.get("type") == "text":
                    chunks.append(part.get("text", ""))
            if chunks:
                return "\n".join(chunk for chunk in chunks if chunk)

        if "output" in response_payload and isinstance(response_payload["output"], dict):
            text = response_payload["output"].get("text")
            if text:
                return str(text)

        if "results" in response_payload:
            # Some models return results array with text
            chunks = [
                item.get("outputText", "")
                for item in response_payload["results"]
                if isinstance(item, dict)
            ]
            if chunks:
                return "\n".join(chunk for chunk in chunks if chunk)

        return ""

    def _mock_completion(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Fallback deterministic response when Bedrock is unavailable."""
        logger.debug("Generating mock completion for offline mode")
        user_prompt = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")

        # Basic heuristics based on keywords
        diagnoses = []
        if "sepsis" in user_prompt.lower():
            diagnoses.append({
                "name": "Sepsis",
                "confidence": 0.92,
                "similarity": 0.95,
                "survival_rate": 0.67,
                "reasoning": "Temporal pattern matches sepsis cases with fever and hypotension",
                "supporting_cases": ["case_0001", "case_0003"],
            })
        if "cardiogenic" in user_prompt.lower() or "tachycardia" in user_prompt.lower():
            diagnoses.append({
                "name": "Cardiogenic Shock",
                "confidence": 0.84,
                "similarity": 0.9,
                "survival_rate": 0.5,
                "reasoning": "Hemodynamic deterioration with compensatory tachycardia",
                "supporting_cases": ["case_0002"],
            })
        if not diagnoses:
            diagnoses.append({
                "name": "Further Evaluation Needed",
                "confidence": 0.5,
                "similarity": 0.5,
                "survival_rate": 0.75,
                "reasoning": "Insufficient data; recommend broadened workup",
                "supporting_cases": [],
            })

        return {
            "ranked_diagnoses": diagnoses,
            "diagnostic_workup": [
                {
                    "priority": "HIGH",
                    "actions": ["Blood cultures", "Broad-spectrum antibiotics", "Lactate trending"],
                    "rationale": "Addresses leading infectious etiology",
                }
            ],
            "intervention_guidance": [
                {
                    "condition": diagnoses[0]["name"],
                    "steps": ["Initiate empiric therapy", "Administer fluids", "Escalate monitoring"],
                    "expected_response_window": "1-3 hours",
                    "contingency_plan": "Escalate to ICU if hemodynamics worsen",
                }
            ],
            "narrative_summary": "Mock response generated without Bedrock connectivity.",
            "fallback_used": True,
        }


clinical_client = BedrockClinicalClient()

# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are an ICU clinical decision support assistant. Respond with JSON that "
    "contains ranked diagnoses, diagnostic workup, and targeted interventions. "
    "Use evidence from historical cases and clearly articulate reasoning."
)


def build_clinical_prompt(request: ClinicalAnalysisRequest) -> List[Dict[str, str]]:
    """Construct chat messages for comprehensive analysis."""
    patient_snapshot = {
        "vitals": request.patient_state.vitals,
        "flags": request.patient_state.clinical_flags,
        "narrative": request.patient_state.narrative,
    }

    similar_case_digest = [
        {
            "case_id": case.case_id,
            "diagnosis": case.diagnosis,
            "outcome": case.outcome,
            "similarity": case.similarity,
            "survival_rate": case.survival_rate,
            "treatment_protocol": case.treatment_protocol,
            "evidence_strength": case.evidence_strength,
        }
        for case in request.similar_cases[:10]
    ]

    user_payload = {
        "patient_state": patient_snapshot,
        "rag_context": request.rag_context,
        "historical_cases": similar_case_digest,
        "expected_output_schema": {
            "ranked_diagnoses": ["DiagnosisHypothesis"],
            "diagnostic_workup": ["WorkupRecommendation"],
            "intervention_guidance": ["InterventionPlan"],
            "narrative_summary": "string",
        },
    }

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Summarise and analyse the following ICU case. Return JSON with keys "
                "ranked_diagnoses, diagnostic_workup, intervention_guidance, narrative_summary.\n\n"
                f"Patient snapshot: {json.dumps(patient_snapshot)}\n\n"
                f"RAG context: {request.rag_context}\n\n"
                f"Similar cases: {json.dumps(similar_case_digest)}"
            ),
        },
    ]


def build_diagnosis_prompt(request: DiagnosesOnlyRequest) -> List[Dict[str, str]]:
    """Prompt focused on ranking diagnoses only."""
    similar_case_digest = [
        {
            "diagnosis": case.diagnosis,
            "similarity": case.similarity,
            "survival_rate": case.survival_rate,
            "evidence_strength": case.evidence_strength,
        }
        for case in request.similar_cases[:10]
    ]

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Rank the most likely diagnoses based on the RAG context. Return JSON with "
                "ranked_diagnoses and evidence_summary.\n\n"
                f"RAG context: {request.rag_context}\n\n"
                f"Similar cases: {json.dumps(similar_case_digest)}"
            ),
        },
    ]


def build_intervention_prompt(request: InterventionRequest) -> List[Dict[str, str]]:
    """Prompt dedicated to intervention planning and universal actions."""
    payload = {
        "target_conditions": request.target_conditions,
        "constraints": request.clinical_constraints,
        "rag_context": request.rag_context,
    }

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Propose condition-specific intervention plans and universal safety actions. "
                "Return JSON with keys intervention_guidance and universal_actions.\n\n"
                f"Context payload: {json.dumps(payload)}"
            ),
        },
    ]


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------
@app.get("/analyze/health", response_model=HealthStatus)
async def health_check() -> HealthStatus:
    """Simple health probe used by orchestrator and k8s."""
    status = "healthy" if clinical_client.enabled else "degraded"
    message = (
        "AWS Bedrock client ready"
        if clinical_client.enabled
        else "AWS Bedrock credentials/model not configured"
    )

    telemetry = {
        "model": clinical_client.model_id,
        "temperature": clinical_client.temperature,
        "max_tokens": clinical_client.max_tokens,
        "region": clinical_client.region,
    }

    return HealthStatus(
        status=status,
        message=message,
        model=clinical_client.model_id,
        telemetry=telemetry,
        timestamp=datetime.utcnow().isoformat(),
    )


def _build_clinical_response(
    request: ClinicalAnalysisRequest, completion: Dict[str, Any]
) -> ClinicalAnalysisResponse:
    """Create structured clinical analysis response from model output."""

    ranked_diagnoses = [DiagnosisHypothesis(**entry) for entry in completion.get("ranked_diagnoses", [])]
    diagnostic_workup = [WorkupRecommendation(**entry) for entry in completion.get("diagnostic_workup", [])]
    intervention_guidance = [InterventionPlan(**entry) for entry in completion.get("intervention_guidance", [])]
    narrative_summary = completion.get("narrative_summary", "No summary generated")
    fallback_used = bool(completion.get("fallback_used", False))

    audit_trail = {
        "model": clinical_client.model_id,
        "temperature": clinical_client.temperature,
        "similar_cases_used": len(request.similar_cases),
        "model_fallback": fallback_used,
    }
    if completion.get("fallback_reason"):
        audit_trail["fallback_reason"] = completion["fallback_reason"]

    return ClinicalAnalysisResponse(
        request_id=request.request_id,
        generated_at=datetime.utcnow().isoformat(),
        ranked_diagnoses=ranked_diagnoses,
        diagnostic_workup=diagnostic_workup,
        intervention_guidance=intervention_guidance,
        narrative_summary=narrative_summary,
        audit_trail=audit_trail,
    )


@app.post("/analyze/clinical", response_model=ClinicalAnalysisResponse)
async def analyze_clinical(request: ClinicalAnalysisRequest) -> ClinicalAnalysisResponse:
    """Run comprehensive clinical reasoning workflow."""
    messages = build_clinical_prompt(request)

    try:
        completion = await clinical_client.create_chat_completion(messages)
    except HTTPException as exc:
        if exc.status_code and exc.status_code >= 500:
            logger.warning(
                "Bedrock call failed with %s – returning heuristic clinical fallback",
                exc.status_code,
            )
            completion = clinical_client._mock_completion(messages)
            completion["fallback_used"] = True
            completion["fallback_reason"] = exc.detail
        else:
            raise

    return _build_clinical_response(request, completion)


@app.post("/analyze/diagnoses", response_model=DiagnosesOnlyResponse)
async def analyze_diagnoses(request: DiagnosesOnlyRequest) -> DiagnosesOnlyResponse:
    """Return ranked differential without intervention planning."""
    messages = build_diagnosis_prompt(request)
    completion = await clinical_client.create_chat_completion(messages)

    ranked_diagnoses = [DiagnosisHypothesis(**entry) for entry in completion.get("ranked_diagnoses", [])]
    evidence_summary = completion.get("evidence_summary", "No evidence summary generated")

    return DiagnosesOnlyResponse(
        generated_at=datetime.utcnow().isoformat(),
        ranked_diagnoses=ranked_diagnoses,
        evidence_summary=evidence_summary,
    )


@app.post("/analyze/interventions", response_model=InterventionResponse)
async def analyze_interventions(request: InterventionRequest) -> InterventionResponse:
    """Generate condition-specific interventions and universal safeguards."""
    messages = build_intervention_prompt(request)
    completion = await clinical_client.create_chat_completion(messages)

    intervention_guidance = [InterventionPlan(**entry) for entry in completion.get("intervention_guidance", [])]
    universal_actions = completion.get("universal_actions", ["Escalate clinician review", "Ensure sepsis bundle compliance"])

    return InterventionResponse(
        generated_at=datetime.utcnow().isoformat(),
        intervention_guidance=intervention_guidance,
        universal_actions=universal_actions,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8003)
