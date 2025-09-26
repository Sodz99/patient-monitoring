"""Streamlit dashboard for the Patient Monitoring MVP."""
from __future__ import annotations

from typing import Dict

import pandas as pd
import streamlit as st

from orchestrator import RAGWorkflowOrchestrator

st.set_page_config(
    page_title="ICU Vital Signs Intelligence",
    layout="wide",
    page_icon="🩺",
)


def _default_vitals() -> Dict[str, float]:
    return {
        "heart_rate": 110.0,
        "systolic_bp": 92.0,
        "diastolic_bp": 60.0,
        "temperature": 38.4,
        "spo2": 93.0,
        "respiratory_rate": 24.0,
    }


def render_sidebar() -> Dict[str, float]:
    with st.sidebar:
        st.header("Manual Vital Signs Input")
        st.caption("Enter the latest six-hour window snapshot for the patient.")
        with st.form("vitals_form"):
            defaults = _default_vitals()
            heart_rate = st.number_input("Heart Rate (bpm)", 30.0, 200.0, defaults["heart_rate"])
            systolic_bp = st.number_input("Systolic BP (mmHg)", 60.0, 250.0, defaults["systolic_bp"])
            diastolic_bp = st.number_input("Diastolic BP (mmHg)", 30.0, 150.0, defaults["diastolic_bp"])
            temperature = st.number_input("Temperature (°C)", 32.0, 42.0, defaults["temperature"], step=0.1)
            spo2 = st.number_input("SpO₂ (%)", 60.0, 100.0, defaults["spo2"], step=0.5)
            respiratory_rate = st.number_input("Respiratory Rate (breaths/min)", 8.0, 40.0, defaults["respiratory_rate"])
            st.divider()
            submitted = st.form_submit_button("Run RAG Analysis", width='stretch')
        if not submitted:
            st.info("Adjust vitals and click *Run RAG Analysis* to update the dashboard.")
    return {
        "heart_rate": float(heart_rate),
        "systolic_bp": float(systolic_bp),
        "diastolic_bp": float(diastolic_bp),
        "temperature": float(temperature),
        "spo2": float(spo2),
        "respiratory_rate": float(respiratory_rate),
    }, submitted


def display_statuses(statuses: Dict[str, Dict[str, str]]) -> None:
    st.subheader("RAG Workflow Status")
    cols = st.columns(len(statuses)) if statuses else st.columns(1)
    for idx, (stage, info) in enumerate(statuses.items()):
        status_label = info.get("status", "unknown")
        detail = info.get("detail", "")
        if status_label == "online":
            cols[idx].success(f"{stage.title()}\n{detail}")
        elif status_label == "fallback":
            cols[idx].warning(f"{stage.title()}\nFallback – {detail}")
        else:
            cols[idx].info(f"{stage.title()}\n{detail}")


def display_diagnostics(result_dict: Dict) -> None:
    st.subheader("Diagnostic Possibilities")
    diag_cols = st.columns(3)
    for idx, diagnosis in enumerate(result_dict["diagnostic_possibilities"]):
        col = diag_cols[idx % 3]
        confidence = diagnosis.get("confidence", 0) * 100
        col.metric(
            label=diagnosis["name"],
            value=f"{confidence:.0f}%",
            delta=f"Similarity {diagnosis.get('similarity', 0) * 100:.0f}%",
        )
        col.caption(diagnosis.get("reasoning", ""))
        col.write(f"Evidence: {diagnosis.get('evidence_count', 'N/A')} cases")
        col.write(f"Pattern: {diagnosis.get('typical_pattern', 'N/A')}")
        col.write(
            f"Treatment: {diagnosis.get('treatment_protocol', 'N/A')} · Survival {diagnosis.get('survival_rate', 0) * 100:.0f}%"
        )
        col.write(f"Time to diagnosis: {diagnosis.get('time_to_diagnosis', 'N/A')}")

    st.markdown("---")
    st.subheader("Diagnostic Workup Recommendations")
    for item in result_dict["workup_recommendations"]:
        with st.expander(f"{item['priority']} priority workup", expanded=item["priority"] == "HIGH"):
            checkbox_label = f"Mark {item['priority']} priority workup as completed"
            st.checkbox(checkbox_label, value=item["priority"] == "HIGH", disabled=True)
            st.write("**Actions:**")
            for action in item.get("actions", []):
                st.write(f"- {action}")
            st.write(f"**Rationale:** {item.get('rationale', '')}")
            if item.get("evidence_strength"):
                st.write(f"**Evidence:** {item['evidence_strength'].title()}")

    st.markdown("---")
    st.subheader("Condition-Specific Intervention Plans")
    for plan in result_dict["intervention_plans"]:
        with st.expander(plan["condition"], expanded=False):
            st.write("**Intervention steps**")
            for step in plan.get("steps", []):
                st.write(f"- {step}")
            st.write(f"**Expected response window:** {plan.get('expected_response_window', 'N/A')}" )
            if plan.get("contingency_plan"):
                st.write(f"**Contingency:** {plan['contingency_plan']}")


def display_similar_cases(result_dict: Dict) -> None:
    st.subheader("Historical Case Matches")
    if result_dict["similar_cases"]:
        cases_df = pd.DataFrame(result_dict["similar_cases"])
        st.dataframe(cases_df, width='stretch')
    else:
        st.info("No similar cases retrieved.")

    with st.expander("RAG Context", expanded=False):
        st.text(result_dict["rag_context"])

    st.subheader("Clinical Narrative Summary")
    st.write(result_dict["clinical_summary"])

    st.caption("Patient validation flags:")
    flags = ", ".join(f"{k}: {v}" for k, v in result_dict["patient_flags"].items())
    st.code(flags or "No flags raised.")

    st.subheader("Universal Actions Checklist")
    for idx, action in enumerate(result_dict.get("universal_actions", [])):
        st.checkbox(action, value=False, key=f"ua_{idx}")


def main() -> None:
    st.title("Historical Case-Based ICU Vital Signs Intelligence Platform")
    st.caption("Manual input → Vector embeddings → Similar case retrieval → AI clinical insights")

    vitals, submitted = render_sidebar()

    if submitted:
        progress = st.progress(0, text="Generating embeddings...")
        orchestrator = RAGWorkflowOrchestrator()
        result = orchestrator.run_workflow(vitals)
        result_dict = result.as_dict()
        progress.progress(33, text="Retrieving similar clinical cases...")
        progress.progress(66, text="Generating clinical analysis...")
        progress.progress(100, text="Workflow complete")
    else:
        result = RAGWorkflowOrchestrator(offline_mode=True).run_workflow(vitals)
        result_dict = result.as_dict()

    display_statuses(result_dict["statuses"])
    display_diagnostics(result_dict)
    display_similar_cases(result_dict)


if __name__ == "__main__":
    main()
