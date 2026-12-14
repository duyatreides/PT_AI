"""Bộ luật chấm điểm kỹ thuật: ủy quyền về ExerciseSpec trong gympt.exercises (giữ tương thích API cũ)."""
from __future__ import annotations

from typing import Any

from .exercises import ExerciseSpec, get_exercise
from .exercises.base import PENALTY, tri_high, tri_low
from .exercises.builtins import BUILTIN_EXERCISES

_PP = BUILTIN_EXERCISES["push_press"]

# Giữ nguyên cấu trúc dict cho code/report cũ cần truy cập CHECKS/CHECK_BY_KEY/FLAG_KEYS của push_press
CHECKS = [
    {
        "key": c.key,
        "label": c.label,
        "fmt": (lambda c_=c: lambda v: c_.format_value(v))(),
        "rule": None if c.direction == "none" else (lambda c_=c: lambda v: c_.evaluate(v))(),
        "msg": c.msg,
        "fix": c.fix,
    }
    for c in _PP.checks
]
CHECK_BY_KEY = {c["key"]: c for c in CHECKS}
FLAG_KEYS = _PP.flag_keys()


def evaluate(
    reps: list[dict],
    exercise: str | ExerciseSpec = "push_press",
    settings: Any = None,
    repo: Any = None,
) -> None:
    """Gắn r['status'] và r['rule_score'] (0-100) cho từng rep theo bài tập."""
    spec = exercise if isinstance(exercise, ExerciseSpec) else get_exercise(exercise, settings, repo)
    spec.evaluate_reps(reps)
