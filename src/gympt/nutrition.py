"""Thuật toán tính BMR (Mifflin-St Jeor & Katch-McArdle), NEAT, Cardio, Calo tập tạ, Watch & Adaptive TDEE."""
from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np

CARDIO_METS: dict[str, tuple[str, float]] = {
    "walk": ("Đi bộ chậm", 3.3),
    "brisk_walk": ("Đi bộ nhanh / dốc", 4.5),
    "jog": ("Chạy bộ nhẹ", 7.0),
    "run": ("Chạy bộ cường độ cao", 9.8),
    "cycling": ("Đạp xe", 6.8),
    "hiit": ("HIIT / Conditioning", 8.5),
    "jump_rope": ("Nhảy dây", 10.0),
    "swim": ("Bơi lội", 7.5),
}

STRENGTH_METS: dict[str, float] = {
    "deadlift": 6.0,
    "squat": 6.0,
    "push_press": 5.5,
    "bench_press": 4.8,
}


def calculate_bmr(
    weight_kg: float,
    height_cm: float,
    age: int,
    sex: str = "M",
    body_fat_pct: float | None = None,
) -> tuple[float, str]:
    """Dùng Katch-McArdle nếu biết % mỡ cơ thể (chính xác hơn cho người tập gym), ngược lại dùng Mifflin-St Jeor."""
    if body_fat_pct is not None and 3.0 <= float(body_fat_pct) <= 60.0:
        lbm = weight_kg * (1.0 - float(body_fat_pct) / 100.0)
        return 370.0 + 21.6 * lbm, "Katch-McArdle (theo LBM)"
    base = 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age
    return base + (5.0 if str(sex).upper().startswith("M") else -161.0), "Mifflin-St Jeor"


def estimate_strength_kcal(sessions: list[dict[str, Any]], weight_kg: float) -> tuple[float, float]:
    """Ước lượng phút tập & kcal tiêu hao từ các buổi tập tạ trong ngày (ACSM MET)."""
    total_min = 0.0
    total_kcal = 0.0
    for s in sessions:
        ex = (s.get("exercise_code") or "push_press").lower()
        met = STRENGTH_METS.get(ex, 5.0)
        fps = float(s.get("fps") or 30.0)
        frames = float(s.get("frames") or 0.0)
        n_reps = int(s.get("n_reps") or 0)
        active_min = (frames / fps / 60.0) if (fps > 0 and frames > 0) else (n_reps * 0.12)
        est_min = max(3.5, active_min + 3.0)
        kcal = est_min * met * 3.5 * weight_kg / 200.0
        total_min += est_min
        total_kcal += kcal
    return round(total_min, 1), round(total_kcal, 1)


def compute_adaptive_tdee(
    profile: dict[str, Any],
    logs: list[dict[str, Any]],
    est_tdee: float,
) -> dict[str, Any] | None:
    """Hiệu chuẩn TDEE thực tế từ xu hướng cân nặng + calo nạp ≥ 5 ngày (giảm sai số xuống thấp nhất)."""
    pts: list[tuple[float, float, float]] = []
    for row in logs:
        if row.get("weight_kg") is None or row.get("calories_in") is None:
            continue
        try:
            d = dt.date.fromisoformat(str(row["log_date"])[:10]).toordinal()
            pts.append((float(d), float(row["weight_kg"]), float(row["calories_in"])))
        except ValueError:
            continue
    if len(pts) < 5:
        return None
    pts.sort(key=lambda x: x[0])
    xs = np.array([p[0] - pts[0][0] for p in pts], dtype=float)
    ws = np.array([p[1] for p in pts], dtype=float)
    cals = np.array([p[2] for p in pts], dtype=float)
    if np.ptp(xs) < 3.0:
        return None
    slope_per_day = float(np.polyfit(xs, ws, 1)[0])
    raw_tdee = float(np.mean(cals) - slope_per_day * 7700.0)
    clamped_tdee = float(np.clip(raw_tdee, 0.72 * est_tdee, 1.32 * est_tdee))
    factor = float(np.clip(clamped_tdee / max(1.0, est_tdee), 0.75, 1.30))
    return {
        "calibrated_days": len(pts),
        "weight_trend_kg_week": round(slope_per_day * 7.0, 2),
        "avg_calories_in": round(float(np.mean(cals))),
        "adaptive_tdee_kcal": round(clamped_tdee),
        "metabolism_factor": round(factor, 3),
    }


def calculate_daily_energy(
    profile: dict[str, Any],
    log_row: dict[str, Any] | None,
    sessions_on_date: list[dict[str, Any]] | None = None,
    recent_logs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Tính toán BMR, bước chân, cardio, tập tạ, Apple Watch, Adaptive TDEE & khuyến nghị PT."""
    weight_kg = float((log_row or {}).get("weight_kg") or profile.get("weight_kg") or 70.0)
    height_cm = float(profile.get("height_cm") or 170.0)
    age = int(profile.get("age") or 26)
    sex = str(profile.get("sex") or "M").upper()
    body_fat = profile.get("body_fat_pct")
    goal = str(profile.get("goal") or "cut").lower()
    target_deficit = float(profile.get("target_deficit_kcal") or 400.0)

    steps = int((log_row or {}).get("steps") or 0)
    cardio_min = float((log_row or {}).get("cardio_minutes") or 0.0)
    cardio_type = str((log_row or {}).get("cardio_type") or "brisk_walk").lower()
    calories_in_raw = (log_row or {}).get("calories_in")
    calories_in = float(calories_in_raw) if calories_in_raw is not None else None
    watch_kcal_raw = (log_row or {}).get("watch_active_kcal")
    watch_kcal = float(watch_kcal_raw) if watch_kcal_raw is not None else None
    avg_hr_raw = (log_row or {}).get("avg_hr")
    avg_hr = float(avg_hr_raw) if avg_hr_raw is not None else None

    bmr, bmr_formula = calculate_bmr(weight_kg, height_cm, age, sex, body_fat_pct=body_fat)
    base_neat = bmr * 0.20
    steps_kcal = steps * 0.04 * (weight_kg / 70.0)
    _, cardio_met = CARDIO_METS.get(cardio_type, ("Cardio", 5.5))
    cardio_kcal = cardio_min * cardio_met * 3.5 * weight_kg / 200.0
    strength_min, strength_kcal = estimate_strength_kcal(sessions_on_date or [], weight_kg)

    est_active = steps_kcal + cardio_kcal + strength_kcal
    if watch_kcal is not None and watch_kcal > 0:
        # Khi đeo Apple Watch: dùng Active Energy của Watch (hòa quyện nhẹ 75% Watch + 25% công thức để giảm nhiễu cổ tay)
        active_burn = 0.75 * watch_kcal + 0.25 * est_active
        active_source = "Apple Watch + Công thức"
    else:
        active_burn = est_active
        active_source = "Bước chân + Cardio + Tập tạ"

    formula_tdee = bmr + base_neat + active_burn
    adaptive = compute_adaptive_tdee(profile, recent_logs or [], formula_tdee)
    total_tdee = adaptive["adaptive_tdee_kcal"] if adaptive else formula_tdee

    if goal == "cut":
        target_kcal = max(bmr * 0.95, total_tdee - target_deficit)
    elif goal == "bulk":
        target_kcal = total_tdee + 300.0
    else:
        target_kcal = total_tdee

    balance = (calories_in - total_tdee) if calories_in is not None else None
    weekly_delta_kg = round(balance * 7.0 / 7700.0, 2) if balance is not None else None

    protein_g = round(weight_kg * (2.1 if goal == "cut" else 1.8))
    fat_g = round(weight_kg * 0.8)
    carbs_g = max(50, round((target_kcal - protein_g * 4.0 - fat_g * 9.0) / 4.0))

    tips: list[str] = []
    if adaptive:
        tips.append(
            f"Đã hiệu chuẩn TDEE theo cân nặng thực tế ({adaptive['calibrated_days']} ngày, "
            f"hệ số chuyển hóa {adaptive['metabolism_factor']}x)."
        )
    if steps < 6000:
        tips.append(f"Số bước hôm nay còn thấp ({steps:,} bước). Cố gắng đạt 8.000-10.000 bước để tăng NEAT bền vững.")
    if balance is not None:
        if goal == "cut":
            if balance <= -target_deficit + 50:
                tips.append(f"Đang thâm hụt tốt ({abs(balance):.0f} kcal), đúng tiến độ giảm ~{abs(weekly_delta_kg):.2f} kg/tuần.")
            elif balance < 0:
                short = abs(target_deficit + balance)
                extra_walk_min = round(short / (4.5 * 3.5 * weight_kg / 200.0))
                extra_steps = round(short / (0.04 * (weight_kg / 70.0)))
                tips.append(
                    f"Đang thâm hụt {abs(balance):.0f} kcal (còn thiếu ~{short:.0f} kcal so với mục tiêu -{target_deficit:.0f}). "
                    f"Có thể đi bộ nhanh thêm ~{extra_walk_min} phút hoặc thêm ~{extra_steps:,} bước."
                )
            else:
                tips.append(f"Đang thặng dư +{balance:.0f} kcal so với TDEE. Cần cắt nhẹ khẩu phần hoặc tăng cardio.")
        elif goal == "bulk":
            if 150 <= balance <= 450:
                tips.append(f"Đang thặng dư lý tưởng (+{balance:.0f} kcal) để tăng cơ sạch.")
            elif balance < 150:
                tips.append(f"Mới chênh {balance:+.0f} kcal, cần nạp thêm khoảng {250 - balance:.0f} kcal giàu carb/protein.")
            else:
                tips.append(f"Thặng dư hơi cao (+{balance:.0f} kcal), dễ tích mỡ thừa.")

    return {
        "weight_kg": round(weight_kg, 1),
        "height_cm": round(height_cm, 1),
        "body_fat_pct": float(body_fat) if body_fat is not None else None,
        "age": age,
        "sex": sex,
        "goal": goal,
        "target_deficit_kcal": round(target_deficit),
        "steps": steps,
        "cardio_minutes": round(cardio_min, 1),
        "cardio_type": cardio_type,
        "watch_active_kcal": round(watch_kcal) if watch_kcal is not None else None,
        "avg_hr": round(avg_hr) if avg_hr is not None else None,
        "strength_sessions": len(sessions_on_date or []),
        "strength_minutes": strength_min,
        "bmr_kcal": round(bmr),
        "bmr_formula": bmr_formula,
        "base_neat_kcal": round(base_neat),
        "steps_kcal": round(steps_kcal),
        "cardio_kcal": round(cardio_kcal),
        "strength_kcal": round(strength_kcal),
        "active_burn_kcal": round(active_burn),
        "active_source": active_source,
        "formula_tdee_kcal": round(formula_tdee),
        "adaptive": adaptive,
        "total_tdee_kcal": round(total_tdee),
        "calories_in": round(calories_in) if calories_in is not None else None,
        "calorie_balance_kcal": round(balance) if balance is not None else None,
        "expected_weekly_delta_kg": weekly_delta_kg,
        "recommended_calories": round(target_kcal),
        "macros_g": {"protein": protein_g, "carbs": carbs_g, "fat": fat_g},
        "tips": tips,
    }
