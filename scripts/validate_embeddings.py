"""
Embedding validation script
Validates TS2Vec embeddings and metadata quality for downstream RAG usage.
"""

import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np


def load_embeddings(file_path: str) -> Dict:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Embeddings file not found: {file_path}")

    with open(file_path, "r") as handle:
        return json.load(handle)


def validate_dimensions(cases: List[Dict], expected_dims: int) -> float:
    valid = 0
    for case in cases:
        dims = len(case.get("embedding", []))
        if dims == expected_dims:
            valid += 1
    return valid / max(len(cases), 1)


def validate_metadata_completeness(cases: List[Dict]) -> float:
    required_fields = {
        "diagnosis",
        "outcome",
        "survival_rate",
        "treatment_protocol",
        "time_to_diagnosis",
        "intervention_success",
    }

    complete = 0
    for case in cases:
        metadata = case.get("metadata", {})
        if required_fields.issubset(metadata.keys()):
            complete += 1
    return complete / max(len(cases), 1)


def validate_similarity_distribution(cases: List[Dict]) -> Dict[str, float]:
    diagnoses = {}
    for case in cases:
        diagnosis = case.get("metadata", {}).get("diagnosis", "unknown")
        vector = np.array(case.get("embedding", []))
        mean_val = float(np.mean(vector)) if vector.size else 0.0
        diagnoses.setdefault(diagnosis, []).append(mean_val)

    return {diag: float(np.mean(values)) for diag, values in diagnoses.items()}


def generate_report(dataset: Dict) -> Dict:
    info = dataset.get("embedding_info", {})
    cases = dataset.get("cases", [])

    return {
        "total_cases": len(cases),
        "embedding_dimensions": info.get("dimensions"),
        "dimension_consistency": validate_dimensions(cases, info.get("dimensions", 0)),
        "metadata_completeness": validate_metadata_completeness(cases),
        "diagnosis_embedding_means": validate_similarity_distribution(cases),
    }


def main() -> None:
    default_path = Path("datasets/embedded_mimic_cases.json")
    dataset = load_embeddings(default_path.as_posix())
    report = generate_report(dataset)

    print("\n=== Embedding Validation Report ===")
    for key, value in report.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for sub_key, sub_val in value.items():
                print(f"  {sub_key}: {sub_val:.4f}")
        else:
            if isinstance(value, float):
                print(f"{key}: {value:.2%}")
            else:
                print(f"{key}: {value}")


if __name__ == "__main__":
    main()
