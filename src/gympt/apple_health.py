"""Đọc và hợp nhất dữ liệu Apple Health (iPhone + Apple Watch) chống đếm trùng."""
from __future__ import annotations

import datetime as dt
import io
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from typing import Any

_WORKOUT_MAP: dict[str, str] = {
    "HKWorkoutActivityTypeRunning": "jog",
    "HKWorkoutActivityTypeWalking": "brisk_walk",
    "HKWorkoutActivityTypeHiking": "brisk_walk",
    "HKWorkoutActivityTypeCycling": "cycling",
    "HKWorkoutActivityTypeHighIntensityIntervalTraining": "hiit",
    "HKWorkoutActivityTypeJumpRope": "jump_rope",
    "HKWorkoutActivityTypeSwimming": "swim",
    "HKWorkoutActivityTypeElliptical": "cycling",
    "HKWorkoutActivityTypeRowing": "hiit",
}


def _parse_apple_ts(s: str | None) -> tuple[str, float] | None:
    """Chuyển '2026-12-14 08:30:00 +0700' -> ('2026-12-14', epoch_sec)."""
    if not s or len(s) < 19:
        return None
    date_part = s[:10]
    try:
        d = dt.datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
        return date_part, d.timestamp()
    except ValueError:
        return None


def _overlaps(s: float, e: float, intervals: list[tuple[float, float]]) -> bool:
    dur = max(1.0, e - s)
    for ws, we in intervals:
        ov = min(e, we) - max(s, ws)
        if ov > 0.5 * dur:
            return True
    return False


def _dedup_sum(records: list[tuple[float, float, float, bool]]) -> float:
    """Cộng giá trị chống đếm trùng giữa Apple Watch (ưu tiên) và iPhone."""
    watch_recs = [(s, e, val) for s, e, val, is_w in records if is_w]
    phone_recs = [(s, e, val) for s, e, val, is_w in records if not is_w]
    watch_intervals = [(s, e) for s, e, _ in watch_recs]
    total = sum(val for _, _, val in watch_recs)
    for s, e, val in phone_recs:
        if not _overlaps(s, e, watch_intervals):
            total += val
    return total


def _open_xml_stream(raw_bytes: bytes) -> io.IOBase:
    if raw_bytes[:2] == b"PK":
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
        candidates = [n for n in zf.namelist() if n.lower().endswith("export.xml")]
        if not candidates:
            candidates = [n for n in zf.namelist() if n.lower().endswith(".xml") and "cda" not in n.lower()]
        if not candidates:
            raise ValueError("File ZIP không chứa export.xml của Apple Health.")
        return zf.open(candidates[0])
    return io.BytesIO(raw_bytes)


def parse_apple_health_export(
    raw_bytes: bytes,
    days: int = 30,
    today: dt.date | None = None,
) -> dict[str, dict[str, Any]]:
    """Streaming-parse Apple Health export.xml / export.zip -> dict theo ngày {'YYYY-MM-DD': {...}}."""
    ref_day = today or dt.date.today()
    cutoff = (ref_day - dt.timedelta(days=max(1, days) - 1)).isoformat()

    steps_raw: dict[str, list[tuple[float, float, float, bool]]] = defaultdict(list)
    kcal_raw: dict[str, list[tuple[float, float, float, bool]]] = defaultdict(list)
    hr_vals: dict[str, list[float]] = defaultdict(list)
    weights: dict[str, tuple[float, float]] = {}
    workouts: dict[str, list[tuple[str, float]]] = defaultdict(list)

    stream = _open_xml_stream(raw_bytes)
    try:
        for _, elem in ET.iterparse(stream, events=("end",)):
            tag = elem.tag
            if tag == "Record":
                rtype = elem.attrib.get("type", "")
                st = _parse_apple_ts(elem.attrib.get("startDate"))
                en = _parse_apple_ts(elem.attrib.get("endDate"))
                if st and st[0] >= cutoff:
                    day, s_ts = st
                    e_ts = en[1] if en else s_ts + 60.0
                    src = (elem.attrib.get("sourceName") or "").lower()
                    is_watch = "watch" in src
                    try:
                        val = float(elem.attrib.get("value", ""))
                    except ValueError:
                        val = None
                    if val is not None:
                        if rtype == "HKQuantityTypeIdentifierStepCount":
                            steps_raw[day].append((s_ts, e_ts, val, is_watch))
                        elif rtype == "HKQuantityTypeIdentifierActiveEnergyBurned":
                            unit = (elem.attrib.get("unit") or "kcal").lower()
                            kcal_val = val / 4.184 if "kj" in unit else val
                            kcal_raw[day].append((s_ts, e_ts, kcal_val, is_watch))
                        elif rtype == "HKQuantityTypeIdentifierHeartRate":
                            hr_vals[day].append(val)
                        elif rtype == "HKQuantityTypeIdentifierBodyMass":
                            unit = (elem.attrib.get("unit") or "kg").lower()
                            kg = val * 0.45359237 if "lb" in unit else val
                            if day not in weights or s_ts >= weights[day][0]:
                                weights[day] = (s_ts, kg)
                elem.clear()
            elif tag == "Workout":
                wtype = elem.attrib.get("workoutActivityType", "")
                st = _parse_apple_ts(elem.attrib.get("startDate"))
                if st and st[0] >= cutoff and wtype in _WORKOUT_MAP:
                    try:
                        dur = float(elem.attrib.get("duration") or 0.0)
                        unit = (elem.attrib.get("durationUnit") or "min").lower()
                        mins = dur / 60.0 if unit.startswith("s") else dur
                        if mins > 0:
                            workouts[st[0]].append((_WORKOUT_MAP[wtype], mins))
                    except ValueError:
                        pass
                elem.clear()
    finally:
        stream.close()

    all_days = sorted(set(steps_raw) | set(kcal_raw) | set(hr_vals) | set(weights) | set(workouts))
    out: dict[str, dict[str, Any]] = {}
    for day in all_days:
        w_list = workouts.get(day, [])
        total_cardio = sum(m for _, m in w_list)
        main_cardio = max(w_list, key=lambda x: x[1])[0] if w_list else "brisk_walk"
        hr_list = hr_vals.get(day, [])
        out[day] = {
            "log_date": day,
            "steps": int(round(_dedup_sum(steps_raw[day]))) if day in steps_raw else 0,
            "watch_active_kcal": round(_dedup_sum(kcal_raw[day]), 1) if day in kcal_raw else None,
            "avg_hr": round(sum(hr_list) / len(hr_list), 1) if hr_list else None,
            "weight_kg": round(weights[day][1], 1) if day in weights else None,
            "cardio_minutes": round(total_cardio, 1),
            "cardio_type": main_cardio,
            "notes": "Imported from Apple Health (iPhone + Watch)",
        }
    return out
