"""AI PT Chat Coach tích hợp Google Gemini API + ngữ cảnh thật từ CSDL tập luyện & dinh dưỡng."""
from __future__ import annotations

import datetime as dt
import json
import logging
from typing import Any

from .config import Settings
from .db import Repository
from .nutrition import calculate_daily_energy

log = logging.getLogger(__name__)


def build_athlete_context(repo: Repository, username: str, today: str | None = None) -> dict[str, Any]:
    date_str = today or dt.date.today().isoformat()
    profile = repo.get_athlete_profile(username) or {"username": username}
    logs = repo.list_daily_logs(username, limit=7)
    today_log = next((l for l in logs if l["log_date"] == date_str), None)
    today_sessions = repo.sessions_on_date(username, date_str)
    energy = calculate_daily_energy(profile, today_log, today_sessions, recent_logs=logs)
    recent_sessions = repo.list_sessions(username=username, limit=5)

    latest_detail = None
    if recent_sessions:
        view = repo.load_session(recent_sessions[0]["session_id"])
        if view:
            bad_items: dict[str, int] = {}
            for r in view["reps"]:
                for k, st in (r.get("status") or {}).items():
                    if st != "ok":
                        bad_items[k] = bad_items.get(k, 0) + 1
            latest_detail = {
                "session_id": view["session"]["session_id"],
                "exercise_code": view["session"]["exercise_code"],
                "avg_score": view["session"].get("avg_score"),
                "variant": view["session"].get("variant"),
                "speed_drop_pct": view["session"].get("speed_drop_pct"),
                "load_kg": view["session"].get("load_kg"),
                "rpe": view["session"].get("rpe"),
                "rest_sec": view["session"].get("rest_sec"),
                "session_goal": view["session"].get("session_goal"),
                "sleep_hours": view["session"].get("sleep_hours"),
                "energy_level": view["session"].get("energy_level"),
                "pain_area": view["session"].get("pain_area"),
                "notes": view["session"].get("notes"),
                "n_reps": len(view["reps"]),
                "flagged_checks": bad_items,
            }

    return {
        "date": date_str,
        "profile": {k: profile.get(k) for k in ("username", "full_name", "height_cm", "weight_kg", "age", "sex", "goal", "target_deficit_kcal")},
        "energy_today": energy,
        "recent_logs": logs[:5],
        "recent_sessions": recent_sessions,
        "latest_session_summary": latest_detail,
    }


def _fallback_pt_reply(ctx: dict[str, Any], message: str, reason: str | None = None) -> str:
    e = ctx["energy_today"]
    ls = ctx.get("latest_session_summary")
    lines = []
    if reason:
        lines.append(f"[Chế độ PT tính toán nội bộ — {reason}]")
    lines.append(
        f"**Tóm tắt năng lượng hôm nay ({ctx['date']}):** "
        f"BMR {e['bmr_kcal']} kcal · Bước chân ({e['steps']:,}) +{e['steps_kcal']} kcal · "
        f"Cardio ({e['cardio_minutes']}p) +{e['cardio_kcal']} kcal · Tập tạ ({e['strength_sessions']} buổi) +{e['strength_kcal']} kcal "
        f"→ **Tổng TDEE ≈ {e['total_tdee_kcal']} kcal**."
    )
    if e["calories_in"] is not None:
        bal = e["calorie_balance_kcal"]
        lines.append(
            f"Bạn đã nạp **{e['calories_in']} kcal** (chênh lệch **{bal:+d} kcal**, "
            f"dự kiến ~{e['expected_weekly_delta_kg']:+.2f} kg/tuần). "
            f"Mục tiêu gợi ý: **{e['recommended_calories']} kcal** "
            f"(P {e['macros_g']['protein']}g / C {e['macros_g']['carbs']}g / F {e['macros_g']['fat']}g)."
        )
    else:
        lines.append(
            f"Bạn chưa nhập lượng calo ăn vào hôm nay. Theo mục tiêu `{e['goal']}`, "
            f"mức nạp khuyến nghị là **{e['recommended_calories']} kcal/ngày** "
            f"(Protein {e['macros_g']['protein']}g, Carb {e['macros_g']['carbs']}g, Fat {e['macros_g']['fat']}g)."
        )
    if e["tips"]:
        lines.append("Gợi ý: " + " ".join(e["tips"]))
    if ls:
        errs = ", ".join(f"{k} ({v} rep)" for k, v in ls["flagged_checks"].items()) or "không có lỗi nổi bật"
        ctx_bits = []
        if ls.get("load_kg") is not None:
            ctx_bits.append(f"tạ {ls['load_kg']:g} kg")
        if ls.get("rpe") is not None:
            ctx_bits.append(f"RPE {ls['rpe']:g}/10")
        if ls.get("sleep_hours") is not None:
            ctx_bits.append(f"ngủ {ls['sleep_hours']:g}h")
        if ls.get("pain_area"):
            ctx_bits.append(f"đau/mỏi: {ls['pain_area']}")
        ctx_str = f" ({', '.join(ctx_bits)})" if ctx_bits else ""
        lines.append(
            f"**Buổi tập gần nhất (#{ls['session_id']} · {ls['exercise_code']}):** "
            f"điểm TB {round(ls['avg_score'] or 0)}/100{ctx_str}, biến thể `{ls['variant']}`, lỗi cần chú ý: {errs}."
        )
    return "\n\n".join(lines)


def chat_with_pt(
    repo: Repository,
    settings: Settings,
    username: str,
    message: str,
    history: list[dict[str, str]] | None = None,
    api_key: str | None = None,
    today: str | None = None,
) -> dict[str, Any]:
    ctx = build_athlete_context(repo, username, today=today)
    key = (api_key or settings.gemini_api_key or "").strip()
    if not key:
        return {
            "provider": "local_fallback",
            "reply": _fallback_pt_reply(
                ctx, message,
                reason="Chưa cấu hình GEMINI_API_KEY (thêm vào .env hoặc nhập trên ô API Key ở giao diện để dùng Gemini AI)"
            ),
            "context": ctx,
        }

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        system_prompt = (
            "Bạn là Huấn luyện viên Cá nhân (PT) & Chuyên gia Dinh dưỡng Thể hình nói tiếng Việt, "
            "chuyên nghiệp, súc tích và dựa trên số liệu thực tế của người tập dưới đây.\n"
            "Không bịa số liệu không có trong JSON. Khi phân tích tập luyện & calo, hãy trích số liệu cụ thể từ ngữ cảnh, "
            "đưa lời khuyên an toàn và hành động rõ ràng.\n\n"
            f"DỮ LIỆU NGƯỜI TẬP:\n{json.dumps(ctx, ensure_ascii=False, default=str)}"
        )
        conv_lines = []
        for turn in (history or [])[-8:]:
            role = "Người tập" if turn.get("role") == "user" else "PT AI"
            conv_lines.append(f"{role}: {turn.get('text', '')}")
        conv_lines.append(f"Người tập: {message}")
        prompt = "\n".join(conv_lines)

        resp = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.4,
            ),
        )
        text = (getattr(resp, "text", None) or "").strip()
        if not text:
            raise RuntimeError("Gemini trả về phản hồi rỗng.")
        return {"provider": f"gemini:{settings.gemini_model}", "reply": text, "context": ctx}
    except Exception as e:  # noqa: BLE001
        log.warning("Lỗi gọi Gemini API (%s), chuyển sang PT nội bộ.", e)
        return {
            "provider": "local_fallback",
            "reply": _fallback_pt_reply(ctx, message, reason=f"Gemini API lỗi: {e}"),
            "context": ctx,
        }
