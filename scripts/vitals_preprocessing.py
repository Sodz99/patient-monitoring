"""Utility helpers for minimal vital sign preprocessing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

NORMALIZATION_RANGES: Dict[str, tuple[float, float]] = {
    "heart_rate": (60.0, 100.0),
    "systolic_bp": (90.0, 140.0),
    "temperature": (36.0, 37.5),
    "spo2": (95.0, 100.0),
    "respiratory_rate": (12.0, 20.0),
}


@dataclass
class SlidingWindow:
    start: pd.Timestamp
    end: pd.Timestamp
    frame: pd.DataFrame


def normalize_vital_signs(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply simple min-max scaling using NORMALIZATION_RANGES."""
    normalized = frame.copy()
    for column, (low, high) in NORMALIZATION_RANGES.items():
        if column not in normalized:
            continue
        normalized[column] = (normalized[column] - low) / (high - low)
        normalized[column] = normalized[column].clip(lower=0.0, upper=1.0)
    return normalized


def fill_missing_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Forward fill then interpolate missing values."""
    filled = frame.copy().sort_index()
    filled = filled.ffill().bfill()
    return filled.interpolate(limit_direction="both")


def create_sliding_windows(frame: pd.DataFrame, window_hours: int = 6) -> List[SlidingWindow]:
    """Generate simple sliding windows spaced 1 hour apart."""
    if frame.empty:
        return []

    frame = frame.sort_index()
    start_time = frame.index.min()
    end_time = frame.index.max()
    delta = pd.Timedelta(hours=window_hours)

    windows: List[SlidingWindow] = []
    current = start_time
    while current + delta <= end_time:
        window_frame = frame.loc[current : current + delta]
        if len(window_frame) >= 2:
            windows.append(SlidingWindow(start=current, end=current + delta, frame=window_frame))
        current += pd.Timedelta(hours=1)
    return windows


def to_numpy_sequence(window: SlidingWindow, columns: List[str]) -> np.ndarray:
    """Convert windowed dataframe to numpy array ordered by columns."""
    available = window.frame[columns].copy()
    available = fill_missing_values(available)
    normalized = normalize_vital_signs(available)
    return normalized.to_numpy(dtype=float)


__all__ = [
    "SlidingWindow",
    "create_sliding_windows",
    "fill_missing_values",
    "normalize_vital_signs",
    "to_numpy_sequence",
]
