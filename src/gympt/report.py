"""Báo cáo tiếng Việt (terminal + HTML) đa bài tập từ bản xem buổi tập do repo.load_session() trả về."""
from __future__ import annotations

import html
from typing import Any

import numpy as np

from .exercises import get_exercise
from .exercises.builtins import BUILTIN_EXERCISES

ML_FLAG_THRESHOLD = 0.6


def worst(statuses):
    for s in ("error", "borderline"):
        if s in statuses:
            return s
    return "ok"


_GOAL_LABELS = {
    "strength": "Sức mạnh (Strength)",
    "hypertrophy": "Tăng cơ (Hypertrophy)",
    "technique": "Chỉnh form (Technique)",
    "power": "Bùng nổ tốc độ (Power)",
    "endurance": "Sức bền (Endurance)",
}


def _build_workout_coaching(
    S: dict[str, Any],
    n_reps: int,
    avg_score: int,
    drop_pct: float,
    avg_speed: float,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Tạo tóm tắt ngữ cảnh buổi tập và lời khuyên PT bám sát từng thông tin người dùng đã nhập."""
    ctx = S.get("workout_context") or {}
    load_kg = S.get("load_kg") if S.get("load_kg") is not None else ctx.get("load_kg")
    rpe = S.get("rpe") if S.get("rpe") is not None else ctx.get("rpe")
    rest_sec = S.get("rest_sec") if S.get("rest_sec") is not None else ctx.get("rest_sec")
    goal = S.get("session_goal") or ctx.get("session_goal")
    sleep_h = S.get("sleep_hours") if S.get("sleep_hours") is not None else ctx.get("sleep_hours")
    energy = S.get("energy_level") if S.get("energy_level") is not None else ctx.get("energy_level")
    pain = (S.get("pain_area") or ctx.get("pain_area") or "").strip()
    bw = S.get("body_weight_kg") if S.get("body_weight_kg") is not None else ctx.get("body_weight_kg")
    notes = (S.get("notes") or ctx.get("notes") or "").strip()

    volume_kg = round(float(load_kg) * n_reps, 1) if load_kg is not None and n_reps > 0 else None
    summary = {
        "load_kg": float(load_kg) if load_kg is not None else None,
        "volume_kg": volume_kg,
        "rpe": float(rpe) if rpe is not None else None,
        "rest_sec": int(rest_sec) if rest_sec is not None else None,
        "session_goal": goal,
        "session_goal_label": _GOAL_LABELS.get(goal, goal) if goal else None,
        "sleep_hours": float(sleep_h) if sleep_h is not None else None,
        "energy_level": int(energy) if energy is not None else None,
        "pain_area": pain if pain and pain.lower() not in ("none", "không", "không đau") else None,
        "body_weight_kg": float(bw) if bw is not None else None,
        "notes": notes or None,
    }

    advice: list[dict[str, str]] = []

    # 1. Theo sát đau mỏi khớp/cơ
    if summary["pain_area"]:
        pa = summary["pain_area"]
        extra = ""
        if any(k in pa.lower() for k in ("lưng", "lumbar", "eo")):
            extra = " Ưu tiên kiểm tra chỉ số độ đổ thân & gồng core (brace), có thể tạm hạ 10–15% tạ."
        elif any(k in pa.lower() for k in ("vai", "shoulder")):
            extra = " Kiểm tra góc vai/khóa khuỷu, khởi động kỹ xoay ngoài (external rotation) trước khi đẩy nặng."
        elif any(k in pa.lower() for k in ("gối", "knee")):
            extra = " Quan sát đường đi đầu gối và tránh bật đáy quá nhanh khi xuống sâu."
        advice.append({
            "level": "warn",
            "title": f"Cảnh báo vùng đau/mỏi: {pa}",
            "text": f"Bạn báo căng/đau ở '{pa}'. Không cố ép qua ngưỡng đau nhói; nếu điểm form < 80 hãy giảm biên độ hoặc tải ngay.{extra}",
        })

    # 2. Theo sát mức tạ & RPE & độ tụt tốc độ
    if load_kg is not None and rpe is not None:
        lk, rp = float(load_kg), float(rpe)
        rel = f" ({lk / float(bw):.2f}× BW)" if bw and float(bw) > 0 else ""
        if rp >= 9.0 or (rp >= 8.5 and drop_pct >= 20):
            advice.append({
                "level": "warn",
                "title": f"Cường độ rất cao (Tạ {lk:g} kg{rel} · RPE {rp:g}/10)",
                "text": (
                    f"Tốc độ đỉnh giảm {drop_pct:.0f}% ở cuối set cho thấy bạn gần chạm ngưỡng thất bại (RIR ~0-1). "
                    + ("Điểm form vẫn ổn nhưng không nên tăng tạ vội ở set kế tiếp." if avg_score >= 80
                       else f"Form bị ảnh hưởng ({avg_score}/100) — nên giảm 5–10% xuống ~{max(2.5, round(lk * 0.9 / 2.5) * 2.5):g} kg để giữ kỹ thuật.")
                ),
            })
        elif rp <= 6.5 and avg_score >= 84 and not summary["pain_area"]:
            next_lk = round((lk + (2.5 if lk < 80 else 5.0)) * 2) / 2
            advice.append({
                "level": "good",
                "title": f"Dư lực tốt (Tạ {lk:g} kg{rel} · RPE {rp:g}/10)",
                "text": f"Kỹ thuật đạt {avg_score}/100 và cảm nhận nhẹ (còn 3–4 rep dự trữ). Có thể tăng tiến dần lên ~{next_lk:g} kg ở buổi/set tới.",
            })
        else:
            advice.append({
                "level": "tip",
                "title": f"Tải làm việc hợp lý ({lk:g} kg · Volume {volume_kg:g} kg · RPE {rp:g}/10)",
                "text": f"Đang nằm trong vùng tập luyện tối ưu (RIR ~{max(0, round(10 - rp))} rep). Giữ mức tạ này đến khi đạt ổn định ≥ 88/100.",
            })
    elif load_kg is not None:
        advice.append({
            "level": "tip",
            "title": f"Khối lượng đã ghi nhận: {float(load_kg):g} kg × {n_reps} rep = {volume_kg:g} kg",
            "text": "Hãy nhập thêm chỉ số RPE (1–10) ở buổi sau để AI tính chính xác mức tăng tạ/giảm tải tự động.",
        })
    elif rpe is not None:
        advice.append({
            "level": "tip",
            "title": f"Cảm nhận độ nặng RPE {float(rpe):g}/10 (tốc độ TB {avg_speed:.2f} m/s)",
            "text": "Hãy điền thêm mức tạ (kg) để hệ thống theo dõi Volume tích lũy và đề xuất tăng tạ theo từng buổi.",
        })

    # 3. Theo sát giấc ngủ & năng lượng trước buổi
    if sleep_h is not None or energy is not None:
        low_sleep = sleep_h is not None and float(sleep_h) < 6.5
        low_energy = energy is not None and int(energy) <= 2
        if low_sleep or low_energy:
            parts_rec = []
            if sleep_h is not None:
                parts_rec.append(f"ngủ {float(sleep_h):g}h")
            if energy is not None:
                parts_rec.append(f"năng lượng {int(energy)}/5")
            advice.append({
                "level": "warn",
                "title": f"Phục hồi chưa tối ưu ({', '.join(parts_rec)})",
                "text": "Thiếu ngủ/năng lượng thấp làm phản xạ khóa khớp & ổn định core giảm. Hãy giảm 10–15% tổng số set hôm nay, ưu tiên kỹ thuật và ngủ bù 7.5–8.5h tối nay.",
            })
        elif sleep_h is not None and float(sleep_h) >= 7.5 and energy is not None and int(energy) >= 4:
            advice.append({
                "level": "good",
                "title": f"Trạng thái sẵn sàng tốt (Ngủ {float(sleep_h):g}h · Năng lượng {int(energy)}/5)",
                "text": "Nền tảng phục hồi tốt giúp kiểm soát pha hạ (eccentric) và phát lực ổn định.",
            })

    # 4. Theo sát thời gian nghỉ & mục tiêu buổi
    if goal or rest_sec is not None:
        rec_rest = {"strength": (150, 240), "power": (120, 180), "hypertrophy": (60, 120), "technique": (90, 150), "endurance": (30, 60)}.get(goal or "", (90, 150))
        if rest_sec is not None and int(rest_sec) < rec_rest[0]:
            advice.append({
                "level": "tip",
                "title": f"Thời gian nghỉ ngắn ({int(rest_sec)}s cho mục tiêu {summary['session_goal_label'] or 'tập luyện'})",
                "text": f"Với mục tiêu này nên nghỉ khoảng {rec_rest[0]}–{rec_rest[1]} giây giữa các set để ATP-PC hồi phục, tránh sụt tốc độ & méo form.",
            })
        elif goal:
            advice.append({
                "level": "tip",
                "title": f"Mục tiêu buổi tập: {summary['session_goal_label']}",
                "text": f"Khung nghỉ chuẩn khuyến nghị: {rec_rest[0]}–{rec_rest[1]} giây/set.",
            })

    # 5. Ghi chú người dùng
    if notes:
        advice.append({
            "level": "tip",
            "title": "Ghi chú cá nhân trong buổi",
            "text": f"\"{notes}\" — Đã lưu vào hồ sơ buổi tập để theo dõi diễn biến ở các buổi tiếp theo.",
        })

    return summary, advice


def build_report(view: dict[str, Any], settings: Any = None, repo: Any = None) -> dict[str, Any]:
    S, reps = view["session"], view["reps"]
    ex_code = S.get("exercise_code") or "push_press"
    try:
        spec = get_exercise(ex_code, settings, repo)
    except KeyError:
        spec = BUILTIN_EXERCISES["push_press"]

    n = len(reps)
    scores = [int(round(r["final_score"])) for r in reps]
    avg_score = int(round(np.mean(scores))) if scores else 0
    n_err = n_bor = 0
    rows, flagged = [], []

    for c in spec.checks:
        k = c.key
        vals = [r.get(k) for r in reps]
        if any(v is None for v in vals):
            continue
        cells = [c.format_value(float(v)) for v in vals]
        if c.direction == "none":
            if k in ("dip_knee", "bottom_knee"):
                st = "variant"
                concl = f"biến thể nhận diện: {S.get('variant', '-')}"
            elif k == "peak_speed":
                d = S.get("speed_drop_pct") or 0.0
                st = "note"
                concl = (
                    f"ghi chú: tốc độ đỉnh giảm {d:.0f}% đến rep {n}" + (", mệt mỏi sớm" if d >= 15 else "")
                    if n > 1 else "ghi chú"
                )
            else:
                st, concl = "note", "chỉ số tham khảo"
        else:
            sts = [r["status"].get(k, "ok") for r in reps]
            st = worst(sts)
            concl = c.msg.get(st, st)
            bad = [str(i + 1) for i, s in enumerate(sts) if s != "ok"]
            if bad and len(bad) < n:
                concl += f" (rep {', '.join(bad)})"
            n_err += st == "error"
            n_bor += st == "borderline"
            if st != "ok":
                flagged.append((st, c, vals))
        rows.append((c.label, cells, st, concl))

    flagged.sort(key=lambda x: 0 if x[0] == "error" else 1)
    todo = []
    for _, c, vals in flagged[:3]:
        if not c.fix:
            continue
        v = float(np.mean(vals))
        todo.append(c.fix.format(v=c.format_value(v)) if "{v}" in c.fix else c.fix)

    # Tổng hợp feedback cụ thể theo pha/khớp từ so khớp mẫu chuẩn DTW (Hướng 1)
    ref_counts: dict[str, int] = {}
    for r in reps:
        if r.get("status", {}).get("dtw_form_error", "ok") == "ok" and not flagged:
            continue
        for note in (r.get("reference_feedback") or []):
            ref_counts[note] = ref_counts.get(note, 0) + 1
    top_ref_notes = [k for k, _ in sorted(ref_counts.items(), key=lambda x: -x[1])[:3]]
    for note in top_ref_notes:
        if note not in todo:
            todo.append(note)

    head = (
        "kỹ thuật tốt và lặp lại ổn định." if avg_score >= 85 else
        "kỹ thuật khá, còn một vài điểm cần chỉnh." if avg_score >= 70 else
        "kỹ thuật cần cải thiện đáng kể, nên giảm tạ và tập lại form."
    )
    parts = [head]
    if any(r.get("lumbar") is not None for r in reps):
        lst = [r["status"].get("lumbar", "ok") for r in reps]
        parts.append(
            "Kiểm tra lưng dưới: "
            + ("lưng dưới ổn định." if worst(lst) == "ok" else "lưng dưới CÓ biến thiên lớn, cần chú ý siết core.")
        )
    errs = [c.label.lower() for st, c, _ in flagged if st == "error"]
    bors = [c.label.lower() for st, c, _ in flagged if st == "borderline"]
    if errs:
        parts.append("Lỗi chính: " + "; ".join(errs) + ".")
    if bors:
        parts.append("Ranh giới: " + "; ".join(bors) + ".")
    if top_ref_notes:
        parts.append("Chi tiết pha/khớp (DTW): " + "; ".join(top_ref_notes) + ".")

    ml_extra = []
    check_map = spec.check_by_key()
    for k in spec.flag_keys():
        hits = [
            i + 1 for i, r in enumerate(reps)
            if r.get("ml_flags", {}).get(k, 0) >= ML_FLAG_THRESHOLD and r.get("status", {}).get(k, "ok") == "ok"
        ]
        if hits and k in check_map:
            ml_extra.append(f"{check_map[k].label.lower()} (rep {', '.join(map(str, hits))})")

    speeds = [r["avg_speed"] for r in reps if r.get("avg_speed") is not None]
    avg_speed = float(np.mean(speeds)) if speeds else 0.0
    drop_pct = float(S.get("speed_drop_pct") or 0.0)
    session_summary, personalized_advice = _build_workout_coaching(S, n, avg_score, drop_pct, avg_speed)
    for adv in personalized_advice:
        if adv["level"] == "warn":
            line = f"{adv['title']}: {adv['text']}"
            if line not in todo:
                todo.insert(0, line)
    compare = None
    if view.get("previous") and view["previous"].get("avg_score") is not None:
        diff = avg_score - view["previous"]["avg_score"]
        compare = f"So với buổi trước (#{view['previous']['session_id']}): điểm trung bình {diff:+.0f}."

    qc = S.get("quality") or {}
    calib = S.get("calibration") or {}
    bar_desc = {
        "plate_tracker": "theo dõi đĩa tạ thực tế + Kalman",
        "kalman_hand": "theo dõi bàn tay qua Kalman",
        "wrist_approx": "xấp xỉ qua cổ tay",
    }.get(calib.get("bar_source", "wrist_approx"), "xấp xỉ qua cổ tay")
    mode_3d = "3D world landmarks" if qc.get("has_3d") else "2D pixel"
    yaw_txt = f", góc lệch ~{qc['camera_yaw_deg']:.0f}°" if qc.get("camera_yaw_deg") is not None else ""
    method = (
        f"MediaPipe nhìn thấy cơ thể ở {(S.get('detection_rate') or 0) * 100:.0f}% trong "
        f"{S.get('frames') or 0} khung hình (bên {S.get('side', '-')}, ~{(S.get('fps') or 0):.0f} fps{yaw_txt}). "
        f"Đo góc bằng {mode_3d}; vị trí tạ: {bar_desc}; hiệu chuẩn: {calib.get('method', 'height')}."
    )
    model_line = (
        "Điểm tính bằng bộ luật." if not S.get("model_id")
        else f"Điểm có tham chiếu mô hình học máy #{S['model_id']} (xem bảng MODEL_VERSION)."
    )

    return dict(
        exercise=dict(code=spec.code, name=spec.name),
        stats=dict(
            n=n, avg=avg_score, scores=scores, n_err=int(n_err), n_bor=int(n_bor),
            variant=str(S.get("variant") or "-"),
            speed=float(np.mean(speeds)) if speeds else 0.0,
            drop=S.get("speed_drop_pct") or 0.0,
            qc_score=qc.get("qc_score"),
        ),
        header=dict(
            session_id=S.get("session_id"), username=S.get("username"),
            full_name=S.get("full_name"), when=str(S.get("recorded_at")),
        ),
        quality=qc,
        verdict=" ".join(parts),
        rows=rows,
        todo=todo,
        session_summary=session_summary,
        personalized_advice=personalized_advice,
        method=method,
        ml_extra=ml_extra,
        compare=compare,
        model_line=model_line,
        n=n,
    )


def print_report(rep: dict[str, Any]) -> None:
    s, h, ex = rep["stats"], rep["header"], rep["exercise"]
    line = "=" * 96
    print("\n" + line)
    print(f" PHÂN TÍCH KỸ THUẬT: {ex['name'].upper()}")
    print(line)
    who = h["full_name"] or h["username"]
    print(f" Người tập: {who}   |   Buổi tập: #{h['session_id'] or '(chưa lưu)'}   |   Thời gian: {h['when']}")
    print(f" Số rep phân tích : {s['n']}")
    print(f" Điểm trung bình  : {s['avg']}/100  ({', '.join(map(str, s['scores']))})")
    print(f" Biến thể nhận diện: {s['variant']}")
    print(f" Cần sửa          : {s['n_err']} lỗi + {s['n_bor']} ranh giới")
    if s.get("qc_score") is not None:
        print(f" Chất lượng đo QC : {s['qc_score']:.0f}/100")
    print(
        f" Tốc độ đẩy TB    : {s['speed']:.2f} m/s"
        + (f"  (tốc độ đỉnh giảm {s['drop']:.0f}% đến rep {s['n']})" if s["n"] > 1 else "")
    )
    if rep["compare"]:
        print(f" {rep['compare']}")
    if rep["quality"].get("warnings"):
        print(" Cảnh báo đo lường: " + " | ".join(rep["quality"]["warnings"]))
    print("-" * 96)
    print(f" Nhận xét: {rep['verdict']}")
    ssum = rep.get("session_summary") or {}
    if any(v is not None for v in ssum.values()):
        meta_bits = []
        if ssum.get("load_kg") is not None:
            meta_bits.append(f"Tạ {ssum['load_kg']:g}kg (Vol {ssum['volume_kg']:g}kg)")
        if ssum.get("rpe") is not None:
            meta_bits.append(f"RPE {ssum['rpe']:g}/10")
        if ssum.get("sleep_hours") is not None:
            meta_bits.append(f"Ngủ {ssum['sleep_hours']:g}h")
        if ssum.get("energy_level") is not None:
            meta_bits.append(f"NL {ssum['energy_level']}/5")
        if ssum.get("pain_area"):
            meta_bits.append(f"Đau/mỏi: {ssum['pain_area']}")
        if meta_bits:
            print(" Thông tin buổi : " + " | ".join(meta_bits))
    for adv in rep.get("personalized_advice") or []:
        print(f"  [{adv['level'].upper()}] {adv['title']}: {adv['text']}")
    if rep["ml_extra"]:
        print(" Mô hình (học từ huấn luyện viên) cảnh báo thêm: " + "; ".join(rep["ml_extra"]) + ".")
    print("-" * 96)
    print(" CHI TIẾT TỪNG REP")
    print(f" {'Hạng mục':<48}" + "".join(f"{'Rep ' + str(i + 1):<11}" for i in range(rep["n"])) + "Kết luận")
    for label, cells, st, concl in rep["rows"]:
        print(f" {label:<48}" + "".join(f"{c:<11}" for c in cells) + f"[{st}] {concl}")
    print("-" * 96)
    print(f" BUỔI TẬP SAU: {len(rep['todo'])} điều cần làm")
    for i, t in enumerate(rep["todo"], 1):
        print(f"  {i}. {t}")
    print("-" * 96)
    print(f" Cách đo: {rep['method']}")
    print(f" {rep['model_line']}")
    print(line + "\n")


def render_html(rep: dict[str, Any]) -> str:
    color = dict(ok="#0f9d8a", borderline="#e0a000", error="#e0245e", variant="#6c4fd6", note="#888")
    s, esc = rep["stats"], html.escape
    rows = "".join(
        f"<tr><td>{esc(l)}</td>" + "".join(f"<td>{esc(c)}</td>" for c in cells)
        + f"<td><span style='color:{color.get(st, '#888')}'>●</span> {esc(cn)}</td></tr>"
        for l, cells, st, cn in rep["rows"]
    )
    heads = "".join(f"<th>Rep {i + 1}</th>" for i in range(rep["n"]))
    circles = "".join(f"<div class='c'><b>{sc}</b><small>rep {i + 1}</small></div>" for i, sc in enumerate(s["scores"]))
    todo = "".join(f"<li>{esc(x)}</li>" for x in rep["todo"])
    extra = f"<p><b>Mô hình cảnh báo thêm:</b> {esc('; '.join(rep['ml_extra']))}.</p>" if rep["ml_extra"] else ""
    cmp_ = f"<p>{esc(rep['compare'])}</p>" if rep["compare"] else ""
    qc_warn = ""
    if rep["quality"].get("warnings"):
        qc_warn = "<p><small><b>QC đo lường:</b> " + esc(" · ".join(rep["quality"]["warnings"])) + "</small></p>"
    ssum = rep.get("session_summary") or {}
    ctx_bits = []
    if ssum.get("load_kg") is not None:
        ctx_bits.append(f"Tạ: <b>{ssum['load_kg']:g} kg</b> (Volume <b>{ssum['volume_kg']:g} kg</b>)")
    if ssum.get("rpe") is not None:
        ctx_bits.append(f"RPE: <b>{ssum['rpe']:g}/10</b>")
    if ssum.get("session_goal_label"):
        ctx_bits.append(f"Mục tiêu: <b>{esc(ssum['session_goal_label'])}</b>")
    if ssum.get("rest_sec") is not None:
        ctx_bits.append(f"Nghỉ: <b>{ssum['rest_sec']}s</b>")
    if ssum.get("sleep_hours") is not None:
        ctx_bits.append(f"Ngủ: <b>{ssum['sleep_hours']:g}h</b>")
    if ssum.get("energy_level") is not None:
        ctx_bits.append(f"Năng lượng: <b>{ssum['energy_level']}/5</b>")
    if ssum.get("pain_area"):
        ctx_bits.append(f"Đau/mỏi: <b style='color:#e0245e'>{esc(ssum['pain_area'])}</b>")
    if ssum.get("notes"):
        ctx_bits.append(f"Ghi chú: <i>{esc(ssum['notes'])}</i>")
    ctx_html = f"<p style='background:#f4f7fb;padding:10px 12px;border-radius:8px;font-size:13px'>{' · '.join(ctx_bits)}</p>" if ctx_bits else ""
    adv_items = "".join(
        f"<li style='margin-bottom:4px'><b>{esc(a['title'])}:</b> {esc(a['text'])}</li>"
        for a in (rep.get("personalized_advice") or [])
    )
    adv_html = f"<h2>Lời khuyên PT theo thông tin buổi tập</h2><ul>{adv_items}</ul>" if adv_items else ""
    return f"""<!doctype html><html lang="vi"><meta charset="utf-8"><title>Báo cáo Gym PT AI</title>
<style>body{{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#1b1f2a}}
.top{{display:flex;gap:16px;align-items:center;flex-wrap:wrap}}.c{{width:88px;height:88px;border-radius:50%;border:4px solid #1b1f2a;
display:flex;flex-direction:column;align-items:center;justify-content:center}}.c b{{font-size:28px}}
.stats{{display:flex;gap:28px;flex-wrap:wrap;margin:20px 0}}.stats div b{{font-size:26px;display:block}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:8px;text-align:left;font-size:14px}}
th{{border-bottom:2px solid #1b1f2a}}small{{color:#666}}</style>
<h1>Phân tích kỹ thuật: {esc(rep['exercise']['name'])}</h1>
<p><small>{esc(str(rep['header']['full_name'] or rep['header']['username']))} · buổi #{rep['header']['session_id']} · {esc(rep['header']['when'])}</small></p>
<div class="top">{circles}</div>
<div class="stats"><div><b>{s['n']}</b>rep phân tích</div><div><b>{s['avg']}</b>điểm TB /100</div>
<div><b>{esc(s['variant'])}</b>biến thể</div><div><b>{s['n_err']} + {s['n_bor']}</b>lỗi + ranh giới</div>
<div><b>{s['speed']:.2f} m/s</b>tốc độ TB; đỉnh giảm {s['drop']:.0f}%</div></div>
{ctx_html}{cmp_}{qc_warn}<p><b>Nhận xét:</b> {esc(rep['verdict'])}</p>{extra}{adv_html}
<h2>Chi tiết từng rep</h2><table><tr><th>Hạng mục</th>{heads}<th>Kết luận</th></tr>{rows}</table>
<h2>Buổi tập sau: {len(rep['todo'])} điều</h2><ol>{todo}</ol>
<h3>Cách đo</h3><p><small>{esc(rep['method'])} {esc(rep['model_line'])}</small></p></html>"""


def write_html(rep: dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_html(rep))
