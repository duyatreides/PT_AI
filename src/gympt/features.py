"""Vector đặc trưng của một rep cho mô hình học máy (hỗ trợ đa bài tập)."""
from __future__ import annotations

import numpy as np

# Giữ nguyên thứ tự cột của push_press để tương thích ngược với mô hình đã lưu
FEATURE_NAMES = [
    "abs_torso_dip", "dip_knee", "elbow_lockout", "knee_lockout", "abs_arm_top", "abs_bar_foot",
    "lean_top", "abs_forearm_rack", "lumbar", "lowering", "peak_speed", "avg_speed",
    "speed_ratio", "rep_no",
]


def _f(r: dict, k: str, fn=lambda x: x) -> float:
    v = r.get(k)
    return float("nan") if v is None else float(fn(v))


def vectorize(r: dict, feature_names: list[str] | None = None) -> list[float]:
    names = feature_names or FEATURE_NAMES
    out: list[float] = []
    for name in names:
        if name.startswith("abs_"):
            raw = name[4:]
            out.append(_f(r, raw, abs))
        else:
            out.append(_f(r, name))
    return out


def matrix(reps: list[dict], feature_names: list[str] | None = None) -> np.ndarray:
    names = feature_names or FEATURE_NAMES
    return np.array([vectorize(r, names) for r in reps], dtype=float)
