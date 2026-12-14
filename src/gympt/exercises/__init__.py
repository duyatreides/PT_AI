"""Registry động cho bài tập: nạp bài built-in, file JSON/YAML và định nghĩa lưu trong CSDL."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .base import CheckSpec, ExerciseSpec, MetricSpec, SegmentationSpec
from .builtins import BUILTIN_EXERCISES
from .presets import ADMIN_EXERCISE_PRESETS

log = logging.getLogger(__name__)


def _load_file(path: Path) -> ExerciseSpec | None:
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml  # type: ignore
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        if isinstance(data, dict) and "code" in data and "name" in data:
            return ExerciseSpec.from_dict(data, is_builtin=False)
    except Exception as e:  # noqa: BLE001
        log.warning("Không đọc được file bài tập %s: %s", path, e)
    return None


def load_all_exercises(settings: Any = None, repo: Any = None) -> dict[str, ExerciseSpec]:
    reg: dict[str, ExerciseSpec] = dict(BUILTIN_EXERCISES)

    dirs: list[Path] = []
    if settings is not None and getattr(settings, "exercises_dir", None):
        dirs.append(Path(settings.exercises_dir))
    local_dir = Path("exercises")
    if local_dir.is_dir():
        dirs.append(local_dir)

    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in (".json", ".yaml", ".yml"):
                spec = _load_file(p)
                if spec is not None:
                    reg[spec.code] = spec

    if repo is not None and hasattr(repo, "list_custom_exercises"):
        try:
            for row in repo.list_custom_exercises():
                spec = ExerciseSpec.from_dict(row, is_builtin=False)
                reg[spec.code] = spec
        except Exception as e:  # noqa: BLE001
            log.debug("Bỏ qua nạp bài tập từ CSDL: %s", e)

    return reg


def get_exercise(code: str, settings: Any = None, repo: Any = None) -> ExerciseSpec:
    reg = load_all_exercises(settings, repo)
    key = (code or "push_press").strip().lower()
    if key not in reg:
        raise KeyError(f"Không tìm thấy bài tập '{code}'. Các bài hiện có: {', '.join(sorted(reg))}")
    return reg[key]


def save_custom_exercise(data: dict[str, Any] | ExerciseSpec, settings: Any = None, repo: Any = None) -> ExerciseSpec:
    spec = data if isinstance(data, ExerciseSpec) else ExerciseSpec.from_dict(data, is_builtin=False)
    if spec.code in BUILTIN_EXERCISES:
        raise ValueError(f"Không thể ghi đè bài tập mặc định '{spec.code}'. Hãy dùng mã khác.")
    if repo is not None and hasattr(repo, "upsert_custom_exercise"):
        repo.upsert_custom_exercise(spec.code, spec.name, spec.to_dict())
    if settings is not None and getattr(settings, "exercises_dir", None):
        d = Path(settings.exercises_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{spec.code}.json").write_text(
            json.dumps(spec.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return spec


def delete_custom_exercise(code: str, settings: Any = None, repo: Any = None) -> bool:
    key = code.strip().lower()
    if key in BUILTIN_EXERCISES:
        raise ValueError(f"Không thể xóa bài tập mặc định '{key}'.")
    deleted = False
    if repo is not None and hasattr(repo, "delete_custom_exercise"):
        deleted = repo.delete_custom_exercise(key) or deleted
    if settings is not None and getattr(settings, "exercises_dir", None):
        for ext in (".json", ".yaml", ".yml"):
            p = Path(settings.exercises_dir) / f"{key}{ext}"
            if p.exists():
                p.unlink()
                deleted = True
    return deleted


__all__ = [
    "ADMIN_EXERCISE_PRESETS",
    "BUILTIN_EXERCISES",
    "CheckSpec",
    "ExerciseSpec",
    "MetricSpec",
    "SegmentationSpec",
    "delete_custom_exercise",
    "get_exercise",
    "load_all_exercises",
    "save_custom_exercise",
]
