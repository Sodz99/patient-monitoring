"""Minimal RAG workflow client used by the Streamlit dashboard."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx


@dataclass
class WorkflowResult:
    """Structured result returned to the dashboard for rendering."""

    diagnostic_possibilities: List[Dict[str, Any]]
    workup_recommendations: List[Dict[str, Any]]
    intervention_plans: List[Dict[str, Any]]
    similar_cases: List[Dict[str, Any]]
    rag_context: str
    clinical_summary: str
    statuses: Dict[str, Dict[str, str]]
    patient_flags: Dict[str, str]
    universal_actions: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "diagnostic_possibilities": self.diagnostic_possibilities,
            "workup_recommendations": self.workup_recommendations,
            "intervention_plans": self.intervention_plans,
            "similar_cases": self.similar_cases,
            "rag_context": self.rag_context,
            "clinical_summary": self.clinical_summary,
            "statuses": self.statuses,
            "patient_flags": self.patient_flags,
            "universal_actions": self.universal_actions,
        }


class RAGWorkflowOrchestrator:
    """Very small client that coordinates the three backend services."""

    def __init__(
        self,
        data_service_url: Optional[str] = None,
        retrieval_service_url: Optional[str] = None,
        analysis_service_url: Optional[str] = None,
        offline_mode: Optional[bool] = None,
        timeout: float = 30.0,
    ) -> None:
        self.data_service_url = data_service_url or os.getenv("DATA_SERVICE_URL", "http://localhost:8001")
        self.retrieval_service_url = retrieval_service_url or os.getenv("RETRIEVAL_SERVICE_URL", "http://localhost:8002")
        self.analysis_service_url = analysis_service_url or os.getenv("ANALYSIS_SERVICE_URL", "http://localhost:8003")
        if offline_mode is None:
            offline_env = os.getenv("RAG_OFFLINE_MODE", "false").lower() in {"1", "true", "yes"}
            self.offline_mode = offline_env
        else:
            self.offline_mode = offline_mode
        timeout_env = os.getenv("RAG_CLIENT_TIMEOUT")
        self.timeout = float(timeout_env) if timeout_env else timeout

    def run_workflow(self, vitals_payload: Dict[str, Any]) -> WorkflowResult:
        """Execute the embedding → retrieval → analysis pipeline or fall back to canned data."""
        if self.offline_mode:
            return self._fallback_result("offline-mode", vitals_payload)

        statuses: Dict[str, Dict[str, str]] = {}
        try:
            embedding, flags = self._call_data_processing(vitals_payload)
            statuses["embedding"] = {"status": "online", "detail": "Data processing service"}
        except Exception as exc:  # noqa: BLE001 - we want to capture the reason for fallback
            return self._fallback_result(f"embedding-error: {exc}", vitals_payload)

        try:
            retrieval = self._call_retrieval_service(embedding)
            statuses["retrieval"] = {"status": "online", "detail": "ChromaDB retrieval"}
        except Exception as exc:  # noqa: BLE001
            return self._fallback_result(f"retrieval-error: {exc}", vitals_payload, flags=flags)

        try:
            analysis = self._call_analysis_service(vitals_payload, flags, retrieval)
            audit = analysis.get("audit_trail", {})
            if audit.get("model_fallback"):
                statuses["analysis"] = {
                    "status": "degraded",
                    "detail": "Clinical analysis service (mock fallback)",
                }
            else:
                statuses["analysis"] = {
                    "status": "online",
                    "detail": "Clinical analysis service",
                }
        except Exception as exc:  # noqa: BLE001
            return self._fallback_result(f"analysis-error: {exc}", vitals_payload, flags=flags, retrieval=retrieval)

        result = WorkflowResult(
            diagnostic_possibilities=analysis["ranked_diagnoses"],
            workup_recommendations=analysis["diagnostic_workup"],
            intervention_plans=analysis["intervention_guidance"],
            similar_cases=retrieval["similar_cases"],
            rag_context=retrieval["rag_context"],
            clinical_summary=analysis["narrative_summary"],
            statuses=statuses,
            patient_flags=flags,
            universal_actions=analysis.get("universal_actions", []),
        )
        return result

    # ---------------------------------------------------------------------
    # Service helpers
    # ---------------------------------------------------------------------
    def _call_data_processing(self, vitals_payload: Dict[str, Any]) -> tuple[List[float], Dict[str, str]]:
        endpoint = f"{self.data_service_url.rstrip('/')}/process/vitals"
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(endpoint, json=vitals_payload)
            response.raise_for_status()
            data = response.json()
        embedding = data["embedding"]
        flags = data.get("processing_info", {}).get("clinical_validation", {})
        return embedding, flags

    def _call_retrieval_service(self, embedding: List[float]) -> Dict[str, Any]:
        endpoint = f"{self.retrieval_service_url.rstrip('/')}/search/rag-context"
        payload = {
            "embedding": embedding,
            "max_cases": 10,
            "include_statistics": True,
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(endpoint, json=payload)
            response.raise_for_status()
            data = response.json()
        similar_cases = [
            {
                "case_id": case["case_id"],
                "diagnosis": case["diagnosis"],
                "outcome": case["outcome"],
                "similarity": case.get("similarity_score", 0.0),
                "treatment": case.get("treatment_protocol"),
                "survival_rate": case.get("survival_rate"),
                "description": case.get("clinical_description"),
            }
            for case in data.get("similar_cases", [])
        ]
        return {
            "similar_cases": similar_cases,
            "rag_context": data.get("openai_context", ""),
        }

    def _call_analysis_service(
        self,
        vitals_payload: Dict[str, Any],
        flags: Dict[str, str],
        retrieval: Dict[str, Any],
    ) -> Dict[str, Any]:
        endpoint = f"{self.analysis_service_url.rstrip('/')}/analyze/clinical"
        formatted_cases = [
            {
                "case_id": case.get("case_id", "unknown"),
                "diagnosis": case.get("diagnosis", "unknown"),
                "outcome": case.get("outcome", "unknown"),
                "similarity": self._clamp_ratio(case.get("similarity")),
                "survival_rate": self._clamp_ratio(case.get("survival_rate")),
                "treatment_protocol": case.get("treatment"),
                "evidence_strength": "moderate",
            }
            for case in retrieval.get("similar_cases", [])[:5]
        ]
        payload = {
            "patient_state": {
                "vitals": vitals_payload,
                "clinical_flags": [f"{k}:{v}" for k, v in flags.items()],
            },
            "rag_context": retrieval.get("rag_context", ""),
            "similar_cases": formatted_cases,
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(endpoint, json=payload)
            response.raise_for_status()
            return response.json()

    @staticmethod
    def _clamp_ratio(value: Optional[Any]) -> float:
        """Force ratios such as similarity or survival into [0, 1] for downstream validators."""
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, numeric))

    # ---------------------------------------------------------------------
    # Fallback helpers
    # ---------------------------------------------------------------------
    def _fallback_result(
        self,
        reason: str,
        vitals_payload: Dict[str, Any],
        *,
        flags: Optional[Dict[str, str]] = None,
        retrieval: Optional[Dict[str, Any]] = None,
    ) -> WorkflowResult:
        flags = flags or self._generate_flag_estimates(vitals_payload)
        fallback_similar = retrieval.get("similar_cases") if retrieval else self._sample_cases()
        fallback_context = (
            retrieval.get("rag_context")
            if retrieval
            else "=== CLINICAL CONTEXT (fallback) ===\nSample cases suggest sepsis pattern with tachycardia, hypotension, and fever."
        )
        statuses = {
            "embedding": {"status": "fallback", "detail": reason},
            "retrieval": {"status": "fallback", "detail": reason},
            "analysis": {"status": "fallback", "detail": reason},
        }
        diagnostics = [
            {
                "name": "Sepsis / Septic Shock",
                "confidence": 0.96,
                "similarity": 0.94,
                "survival_rate": 0.67,
                "reasoning": "Fever trend with rising heart rate and falling blood pressure",
                "evidence_count": 3,
                "typical_pattern": "HR ↑, BP ↓, Temp ↑",
                "treatment_protocol": "Antibiotics + fluids",
                "time_to_diagnosis": "2-4 hours",
            },
            {
                "name": "Cardiogenic Shock",
                "confidence": 0.89,
                "similarity": 0.9,
                "survival_rate": 0.5,
                "reasoning": "Compensatory tachycardia with systolic hypotension",
                "evidence_count": 2,
                "typical_pattern": "HR ↑, BP ↓, Signs of pump failure",
                "treatment_protocol": "Vasopressors + inotropes",
                "time_to_diagnosis": "1-2 hours",
            },
            {
                "name": "Hemorrhagic Shock",
                "confidence": 0.85,
                "similarity": 0.88,
                "survival_rate": 0.5,
                "reasoning": "Possible occult blood loss history matches case patterns",
                "evidence_count": 2,
                "typical_pattern": "HR ↑, BP ↓, possible low hemoglobin",
                "treatment_protocol": "Blood products + surgical control",
                "time_to_diagnosis": "<1 hour",
            },
        ]
        workup = [
            {
                "priority": "HIGH",
                "actions": ["Blood cultures", "Broad-spectrum antibiotics", "Serum lactate"],
                "rationale": "Early sepsis bundle improves outcomes",
                "evidence_strength": "strong",
            },
            {
                "priority": "MODERATE",
                "actions": ["Repeat ECG", "Troponin trending", "Point-of-care ultrasound"],
                "rationale": "Rule out cardiogenic contributions",
                "evidence_strength": "moderate",
            },
        ]
        interventions = [
            {
                "condition": "Sepsis",
                "steps": ["Administer IV broad-spectrum antibiotics", "30 mL/kg crystalloid bolus", "Begin vasopressor if MAP <65"],
                "expected_response_window": "1-3 hours",
                "contingency_plan": "Escalate to ICU and consult infectious disease",
            },
            {
                "condition": "Cardiogenic shock risk",
                "steps": ["Start inotrope if signs of pump failure", "Monitor urine output", "Consider bedside echocardiography"],
                "expected_response_window": "Immediate to 1 hour",
            },
        ]
        clinical_summary = (
            "Temporal pattern shows rising heart rate with falling pressure and persistent fever. "
            "Historical cases with similar trajectories responded best to early sepsis bundle "
            "and hemodynamic support."
        )
        return WorkflowResult(
            diagnostic_possibilities=diagnostics,
            workup_recommendations=workup,
            intervention_plans=interventions,
            similar_cases=fallback_similar,
            rag_context=fallback_context,
            clinical_summary=clinical_summary,
            statuses=statuses,
            patient_flags=flags,
            universal_actions=[
                "Escalate clinician review and ensure ICU readiness",
                "Maintain sepsis bundle checklist compliance",
                "Reassess vitals every 30 minutes",
            ],
        )

    @staticmethod
    def _generate_flag_estimates(vitals_payload: Dict[str, Any]) -> Dict[str, str]:
        ranges = {
            "heart_rate": (60, 100),
            "systolic_bp": (90, 140),
            "temperature": (36, 37.5),
            "spo2": (95, 100),
            "respiratory_rate": (12, 20),
        }
        flags: Dict[str, str] = {}
        for vital, (low, high) in ranges.items():
            value = float(vitals_payload.get(vital, (low + high) / 2))
            if value < low:
                flags[vital] = "below_normal"
            elif value > high:
                flags[vital] = "above_normal"
            else:
                flags[vital] = "normal"
        if vitals_payload.get("temperature", 36) > 38.0 and vitals_payload.get("heart_rate", 0) > 100:
            flags["sepsis_pattern"] = "suspected"
        return flags

    @staticmethod
    def _sample_cases() -> List[Dict[str, Any]]:
        return [
            {
                "case_id": "case_0001",
                "diagnosis": "sepsis",
                "outcome": "survived",
                "similarity": 0.95,
                "treatment": "Antibiotics + aggressive fluids",
                "survival_rate": 0.67,
                "description": "Hour-by-hour trend matched tachycardia + hypotension + fever",
            },
            {
                "case_id": "case_0002",
                "diagnosis": "cardiogenic_shock",
                "outcome": "deceased",
                "similarity": 0.9,
                "treatment": "Vasopressors + inotropes",
                "survival_rate": 0.5,
                "description": "Pump failure signs with compensatory tachycardia",
            },
        ]
