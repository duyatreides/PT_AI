"""Điều phối: phân tích (hoặc phân tích lại từ BLOB) -> chấm điểm -> lưu CSDL -> tự động train ngầm."""
from __future__ import annotations

import datetime as dt
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np

from . import ANALYZER_VERSION, rules
from .config import Settings
from .db import Repository, open_repository
from .exercises import get_exercise
from .kinematics import AnalysisError, analyze
from .ml import TrainingError, label_priority, load_active, train
from .pose import PoseSequence

log = logging.getLogger(__name__)

_TRAIN_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gympt-autotrain")
_TRAIN_LOCK = threading.Lock()
_PENDING: dict[str, Future] = {}
_AUTO_TRAIN_STATUS: dict[str, Any] = {"status": "idle", "by_exercise": {}}


def get_auto_train_status() -> dict[str, Any]:
    with _TRAIN_LOCK:
        return {
            "status": _AUTO_TRAIN_STATUS.get("status", "idle"),
            "last": _AUTO_TRAIN_STATUS.get("last"),
            "by_exercise": dict(_AUTO_TRAIN_STATUS.get("by_exercise", {})),
        }


def _execute_auto_train(settings: Settings, exercise_code: str, include_demo: bool = False) -> dict[str, Any]:
    now = dt.datetime.now().replace(microsecond=0).isoformat(sep=" ")
    repo = open_repository(settings)
    try:
        m = train(repo, settings, exercise_code=exercise_code, include_demo=include_demo)
        info = {
            "status": "trained",
            "exercise_code": exercise_code,
            "model_id": m["model_id"],
            "promoted": m["promoted"],
            "alpha": m["alpha"],
            "n_reps": m["n_reps"],
            "n_coach_reps": m["n_coach_reps"],
            "best_regressor": m.get("best_regressor"),
            "updated_at": now,
            "message": (
                f"Đã huấn luyện ngầm model #{m['model_id']} ({exercise_code}, "
                f"alpha={m['alpha']:.2f}, {'KÍCH HOẠT' if m['promoted'] else 'chưa kích hoạt'})."
            ),
        }
        log.info(info["message"])
    except TrainingError as e:
        info = {
            "status": "skipped",
            "exercise_code": exercise_code,
            "updated_at": now,
            "message": str(e),
        }
        log.debug("Auto-train bỏ qua [%s]: %s", exercise_code, e)
    except Exception as e:  # noqa: BLE001
        info = {
            "status": "error",
            "exercise_code": exercise_code,
            "updated_at": now,
            "message": str(e),
        }
        log.warning("Auto-train lỗi [%s]: %s", exercise_code, e)
    finally:
        repo.close()

    with _TRAIN_LOCK:
        _AUTO_TRAIN_STATUS["status"] = info["status"]
        _AUTO_TRAIN_STATUS["last"] = info
        _AUTO_TRAIN_STATUS.setdefault("by_exercise", {})[exercise_code] = info
        _PENDING.pop(exercise_code, None)
    return info


def schedule_auto_train(settings: Settings, exercise_code: str, include_demo: bool = False) -> bool:
    """Đẩy việc huấn luyện ngầm vào worker nền (không làm chậm thao tác quay/chấm điểm)."""
    if not settings.auto_train:
        return False
    with _TRAIN_LOCK:
        existing = _PENDING.get(exercise_code)
        if existing is not None and not existing.done():
            return False
        _AUTO_TRAIN_STATUS["status"] = "running"
        fut = _TRAIN_POOL.submit(_execute_auto_train, settings, exercise_code, include_demo)
        _PENDING[exercise_code] = fut
    return True


def wait_auto_train(timeout: float = 15.0) -> None:
    """Chờ mọi tác vụ huấn luyện ngầm hiện tại hoàn tất (dùng cho CLI hoặc kiểm thử)."""
    with _TRAIN_LOCK:
        futs = list(_PENDING.values())
    for f in futs:
        f.result(timeout=timeout)


def _score_and_finalize(
    repo: Repository,
    settings: Settings,
    seq: PoseSequence,
    exercise_code: str,
    height_cm: float,
    use_3d: bool | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    spec = get_exercise(exercise_code, settings, repo)
    u3d = settings.use_3d if use_3d is None else use_3d
    res = analyze(seq, float(height_cm), exercise=spec, use_3d=u3d, settings=settings, repo=repo)
    reps, meta, telemetry = res["reps"], res["meta"], res.get("telemetry", {})
    rules.evaluate(reps, exercise=spec, settings=settings, repo=repo)

    bundle, model_id = load_active(repo, spec.code)
    alpha = bundle.alpha if bundle else 0.0
    preds = bundle.predict(reps) if bundle else [{} for _ in reps]
    for r, p in zip(reps, preds):
        r["ml_score"] = p.get("ml_score")
        r["ml_flags"] = p.get("ml_flags", {})
        r["final_score"] = (
            float(round(alpha * r["ml_score"] + (1.0 - alpha) * r["rule_score"]))
            if bundle and alpha > 0 else r["rule_score"]
        )
        r["label_priority"] = label_priority(r)

    meta.update(
        exercise_code=spec.code,
        analyzer_version=ANALYZER_VERSION,
        model_id=model_id,
        avg_score=float(np.mean([r["final_score"] for r in reps])),
        rule_avg_score=float(np.mean([r["rule_score"] for r in reps])),
    )
    return meta, reps, telemetry


def process_session(
    repo: Repository,
    settings: Settings,
    seq: PoseSequence,
    athlete_username: str,
    athlete_name: str | None = None,
    height_cm: float | None = None,
    source_type: str = "video",
    source_ref: str = "",
    notes: str | None = None,
    exercise: str = "push_press",
    is_demo: bool = False,
    store_pose: bool = True,
    save: bool = True,
    recorded_at: dt.datetime | None = None,
    use_3d: bool | None = None,
    auto_train: bool = False,
    workout_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    athlete = repo.upsert_athlete(athlete_username, athlete_name, height_cm, is_demo)
    height = float(height_cm or athlete.get("height_cm") or 170.0)
    wc = dict(workout_context or {})
    if wc.get("body_weight_kg") is not None and not is_demo:
        try:
            athlete = repo.upsert_athlete_profile(athlete_username, {"weight_kg": float(wc["body_weight_kg"])})
        except Exception:  # noqa: BLE001
            pass
    meta, reps, telemetry = _score_and_finalize(repo, settings, seq, exercise, height, use_3d=use_3d)
    eff_notes = wc.get("notes") if wc.get("notes") is not None else notes
    meta.update(
        source_type=source_type,
        source_ref=source_ref,
        notes=eff_notes,
        load_kg=wc.get("load_kg"),
        rpe=wc.get("rpe"),
        rest_sec=wc.get("rest_sec"),
        session_goal=wc.get("session_goal"),
        sleep_hours=wc.get("sleep_hours"),
        energy_level=wc.get("energy_level"),
        pain_area=wc.get("pain_area"),
        body_weight_kg=wc.get("body_weight_kg"),
        workout_context=wc,
        recorded_at=recorded_at or dt.datetime.now().replace(microsecond=0),
    )
    if not save:
        return {
            "session": {**meta, "username": athlete["username"], "full_name": athlete.get("full_name"), "session_id": None},
            "reps": reps,
            "previous": None,
            "telemetry": telemetry,
        }
    sid = repo.save_session(athlete["athlete_id"], meta, reps, seq.to_bytes() if store_pose else None)
    log.info("Đã lưu buổi tập #%s [%s] (%d rep) vào CSDL (%s)", sid, meta["exercise_code"], len(reps), repo.dialect)
    if auto_train and settings.auto_train and not is_demo:
        schedule_auto_train(settings, meta["exercise_code"])
    view = repo.load_session(sid)
    assert view is not None
    view["telemetry"] = telemetry
    return view


def reanalyze_session(
    repo: Repository,
    settings: Settings,
    session_id: int,
    exercise: str | None = None,
    height_cm: float | None = None,
    use_3d: bool | None = None,
) -> dict[str, Any]:
    """Phân tích lại một buổi tập từ dữ liệu khớp thô SESSION_POSE BLOB đã lưu trong CSDL."""
    cur = repo.load_session(session_id)
    if not cur:
        raise ValueError(f"Không tìm thấy buổi tập #{session_id}")
    blob = repo.get_pose(session_id)
    if not blob:
        raise AnalysisError(f"Buổi tập #{session_id} không có SESSION_POSE BLOB để phân tích lại.")

    seq = PoseSequence.from_bytes(blob)
    s = cur["session"]
    ex_code = exercise or s["exercise_code"]
    height = float(height_cm or s.get("height_cm") or 170.0)
    meta, reps, telemetry = _score_and_finalize(repo, settings, seq, ex_code, height, use_3d=use_3d)
    repo.update_reanalyzed_session(session_id, meta, reps)
    log.info("Đã phân tích lại buổi #%s [%s] -> %d rep (điểm TB %.1f)", session_id, ex_code, len(reps), meta["avg_score"])
    view = repo.load_session(session_id)
    assert view is not None
    view["telemetry"] = telemetry
    return view


def reanalyze_all(
    repo: Repository,
    settings: Settings,
    exercise_code: str | None = None,
    use_3d: bool | None = None,
) -> dict[str, Any]:
    """Phân tích lại hàng loạt mọi buổi tập có SESSION_POSE BLOB."""
    sids = repo.list_session_ids_with_pose(exercise_code)
    ok_ids, failed = [], []
    for sid in sids:
        try:
            reanalyze_session(repo, settings, sid, use_3d=use_3d)
            ok_ids.append(sid)
        except Exception as e:  # noqa: BLE001
            failed.append({"session_id": sid, "error": str(e)})
    return {"total": len(sids), "updated": ok_ids, "failed": failed}


def session_telemetry(repo: Repository, settings: Settings, session_id: int) -> dict[str, Any] | None:
    """Tính lại chuỗi thời gian (Bar Path, góc khớp) từ SESSION_POSE BLOB để vẽ biểu đồ."""
    cur = repo.load_session(session_id)
    if not cur:
        return None
    blob = repo.get_pose(session_id)
    if not blob:
        return None
    seq = PoseSequence.from_bytes(blob)
    s = cur["session"]
    spec = get_exercise(s["exercise_code"], settings, repo)
    res = analyze(seq, float(s.get("height_cm") or 170.0), exercise=spec, use_3d=settings.use_3d, settings=settings, repo=repo)
    return res.get("telemetry")
