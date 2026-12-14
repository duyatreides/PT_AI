"""Hướng 1: Tự động học bài tập mới từ Video Mẫu Chuẩn (Golden Reference) & so khớp pha bằng DTW."""
from __future__ import annotations

from typing import Any

import numpy as np

from .exercises.base import CheckSpec, ExerciseSpec, MetricSpec, SegmentationSpec

PHASE_POINTS = 40
REF_SIGNAL_KEYS = ("knee_angle", "hip_angle", "elbow_angle", "shoulder_angle", "torso_lean")
SIGNAL_LABELS: dict[str, str] = {
    "knee_angle": "Góc gối",
    "hip_angle": "Góc hông",
    "elbow_angle": "Góc khuỷu",
    "shoulder_angle": "Góc vai",
    "torso_lean": "Độ nghiêng thân",
    "bar_y": "Độ cao tạ",
    "hip_y": "Độ cao hông",
}


def _find_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    segs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            segs.append((start, i - 1))
            start = None
    if start is not None:
        segs.append((start, len(mask) - 1))
    return segs


def _segment_with_spec(t: np.ndarray, sig: np.ndarray, cfg: SegmentationSpec) -> list[tuple[int, int]]:
    lo, hi = float(np.percentile(sig, 5)), float(np.percentile(sig, 95))
    rng = hi - lo
    if rng < cfg.min_range:
        return []
    if cfg.mode == "down_up":
        enter_th = lo + cfg.enter_frac * rng
        peak_th = lo + cfg.peak_frac * rng
        raw = _find_segments(sig < enter_th)
        return [(s, e) for s, e in raw if sig[s:e + 1].min() < peak_th and (t[e] - t[s]) >= cfg.min_duration_s]
    enter_th = lo + cfg.enter_frac * rng
    peak_th = lo + cfg.peak_frac * rng
    raw = _find_segments(sig > enter_th)
    return [(s, e) for s, e in raw if sig[s:e + 1].max() > peak_th and (t[e] - t[s]) >= cfg.min_duration_s]


def discover_segmentation(
    ctx: dict[str, Any],
    signal_override: str | None = None,
    mode_override: str | None = None,
) -> tuple[SegmentationSpec, list[tuple[int, int]]]:
    """Tự động tìm tín hiệu & chiều chuyển động tách rep rõ ràng nhất từ video mẫu."""
    t = ctx["t"]
    sigs = ctx["signals"]

    if signal_override and signal_override in sigs:
        sig = sigs[signal_override]
        lo, hi = float(np.percentile(sig, 5)), float(np.percentile(sig, 95))
        rng = hi - lo
        min_rng = max(8.0, 0.35 * rng)
        modes = [mode_override] if mode_override in ("down_up", "up_down") else ["down_up", "up_down"]
        best_cfg, best_segs, best_sc = None, [], -1.0
        for m in modes:
            cfg = SegmentationSpec(
                signal=signal_override, mode=m, min_range=round(min_rng, 1), min_duration_s=0.45,
                enter_frac=0.78 if m == "down_up" else 0.22,
                peak_frac=0.35 if m == "down_up" else 0.68,
            )
            segs = _segment_with_spec(t, sig, cfg)
            if segs and len(segs) > best_sc:
                best_sc, best_cfg, best_segs = len(segs), cfg, segs
        if best_cfg is not None and best_segs:
            return best_cfg, best_segs

    candidates = [
        ("elbow_angle", 18.0),
        ("knee_angle", 18.0),
        ("hip_angle", 18.0),
        ("shoulder_angle", 16.0),
        ("bar_y", 14.0),
        ("hip_y", 14.0),
    ]
    best_score, best_cfg, best_segs = -1e9, None, []
    for sig_name, floor_rng in candidates:
        sig = sigs.get(sig_name)
        if sig is None or np.all(np.isnan(sig)):
            continue
        lo, hi = float(np.percentile(sig, 5)), float(np.percentile(sig, 95))
        rng = hi - lo
        if rng < floor_rng:
            continue
        noise = float(np.median(np.abs(np.diff(sig)))) + 1e-4
        snr = min(30.0, rng / noise)
        # Kiểm tra giá trị ở phần đầu (rest) để đoán chiều chuyển động hợp lý
        rest_val = float(np.median(sig[:max(5, len(sig) // 12)]))
        rest_pos = (rest_val - lo) / (rng + 1e-6)  # gần 1 => bắt đầu ở đỉnh (down_up), gần 0 => đáy (up_down)
        for m in (("down_up", "up_down") if not mode_override else (mode_override,)):
            cfg = SegmentationSpec(
                signal=sig_name, mode=m, min_range=round(max(floor_rng, 0.35 * rng), 1),
                min_duration_s=0.45,
                enter_frac=0.78 if m == "down_up" else 0.22,
                peak_frac=0.35 if m == "down_up" else 0.68,
            )
            segs = _segment_with_spec(t, sig, cfg)
            if not segs:
                continue
            durs = [t[e] - t[s] for s, e in segs]
            cv_dur = float(np.std(durs) / (np.mean(durs) + 1e-6)) if len(durs) > 1 else 0.0
            dir_bonus = (rest_pos if m == "down_up" else (1.0 - rest_pos)) * 12.0
            rep_bonus = min(6, len(segs)) * 4.0
            score = snr + rep_bonus + dir_bonus - 8.0 * cv_dur
            if score > best_score:
                best_score, best_cfg, best_segs = score, cfg, segs

    if best_cfg is None or not best_segs:
        raise ValueError("Không phát hiện được chuyển động lặp lại rõ ràng trong video mẫu để tự động học bài tập.")
    return best_cfg, best_segs


def _resample_1d(arr: np.ndarray, m: int = PHASE_POINTS) -> np.ndarray:
    if len(arr) < 2:
        return np.full(m, float(arr[0]) if len(arr) else 0.0)
    x_old = np.linspace(0.0, 1.0, len(arr))
    x_new = np.linspace(0.0, 1.0, m)
    return np.interp(x_new, x_old, arr)


def dtw_align(seq_a: np.ndarray, seq_b: np.ndarray, window: int = 10) -> tuple[float, list[tuple[int, int]]]:
    """DTW đa chiều (M, D) với dải Sakoe-Chiba giữ thứ tự pha hợp lý."""
    M, N = len(seq_a), len(seq_b)
    w = max(window, abs(M - N) + 2)
    cost = np.full((M + 1, N + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, M + 1):
        j0, j1 = max(1, i - w), min(N, i + w)
        for j in range(j0, j1 + 1):
            d = float(np.sqrt(np.mean((seq_a[i - 1] - seq_b[j - 1]) ** 2)))
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    path: list[tuple[int, int]] = []
    i, j = M, N
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        prev = ((cost[i - 1, j - 1], i - 1, j - 1), (cost[i - 1, j], i - 1, j), (cost[i, j - 1], i, j - 1))
        _, i, j = min(prev, key=lambda x: x[0])
    path.reverse()
    mean_dist = float(cost[M, N] / max(1, len(path)))
    return mean_dist, path


def build_reference_spec(
    ctxs: list[dict[str, Any]],
    code: str,
    name: str,
    description: str = "",
    signal_override: str | None = None,
    mode_override: str | None = None,
    existing_spec: ExerciseSpec | None = None,
) -> tuple[ExerciseSpec, dict[str, Any]]:
    """Tạo (hoặc cập nhật) ExerciseSpec kèm đường cong mẫu chuẩn từ 1 hoặc nhiều video mẫu."""
    if not ctxs:
        raise ValueError("Cần ít nhất 1 video mẫu để học bài tập.")

    if existing_spec is not None and existing_spec.segmentation:
        seg_cfg = existing_spec.segmentation
    else:
        seg_cfg, _ = discover_segmentation(ctxs[0], signal_override=signal_override, mode_override=mode_override)

    curves_by_sig: dict[str, list[np.ndarray]] = {k: [] for k in REF_SIGNAL_KEYS}
    total_reps = 0
    for ctx in ctxs:
        sig = ctx["signals"].get(seg_cfg.signal)
        if sig is None:
            continue
        segs = _segment_with_spec(ctx["t"], sig, seg_cfg)
        for s, e in segs:
            total_reps += 1
            for k in REF_SIGNAL_KEYS:
                arr = ctx["signals"].get(k)
                if arr is not None and not np.all(np.isnan(arr[s:e + 1])):
                    curves_by_sig[k].append(_resample_1d(arr[s:e + 1], PHASE_POINTS))

    if total_reps == 0:
        raise ValueError(f"Không tách được rep nào theo tín hiệu '{seg_cfg.signal}' ({seg_cfg.mode}).")

    # Hợp nhất nếu đã có reference_template trước đó (khi Admin nạp thêm video mẫu thứ 2, 3)
    prev_ref = existing_spec.reference_template if existing_spec else None
    prev_n = int(prev_ref.get("n_reps", 0)) if prev_ref else 0
    mean_curves: dict[str, list[float]] = {}
    std_curves: dict[str, list[float]] = {}
    rom_by_sig: dict[str, float] = {}

    for k in REF_SIGNAL_KEYS:
        mats = curves_by_sig[k]
        if not mats:
            continue
        arr = np.stack(mats, axis=0)
        cur_mean = np.mean(arr, axis=0)
        cur_std = np.std(arr, axis=0)
        if prev_ref and k in prev_ref.get("mean", {}) and prev_n > 0:
            pm = np.array(prev_ref["mean"][k], dtype=float)
            ps = np.array(prev_ref["std"][k], dtype=float)
            n_tot = prev_n + len(mats)
            comb_mean = (pm * prev_n + cur_mean * len(mats)) / n_tot
            comb_var = ((prev_n * (ps ** 2 + (pm - comb_mean) ** 2)) + (len(mats) * (cur_std ** 2 + (cur_mean - comb_mean) ** 2))) / n_tot
            cur_mean = comb_mean
            cur_std = np.sqrt(np.maximum(0.0, comb_var))
        cur_std = np.maximum(cur_std, 7.0)  # sàn dung sai tự nhiên 7 độ
        mean_curves[k] = [round(float(v), 2) for v in cur_mean]
        std_curves[k] = [round(float(v), 2) for v in cur_std]
        rom_by_sig[k] = float(np.ptp(cur_mean))

    active_sigs = [k for k, rom in sorted(rom_by_sig.items(), key=lambda x: -x[1]) if rom >= 12.0]
    if not active_sigs:
        active_sigs = sorted(rom_by_sig, key=lambda k: -rom_by_sig[k])[:2]
    if "torso_lean" in mean_curves and "torso_lean" not in active_sigs:
        active_sigs.append("torso_lean")

    ref_template = {
        "phase_points": PHASE_POINTS,
        "n_reps": prev_n + total_reps,
        "active_signals": active_sigs,
        "mean": mean_curves,
        "std": std_curves,
        "rom": {k: round(v, 1) for k, v in rom_by_sig.items()},
    }

    # Tự sinh metrics & checks từ đường cong chuẩn
    metrics: list[MetricSpec] = []
    checks: list[CheckSpec] = [
        CheckSpec(
            key="dtw_form_error",
            label="Độ lệch quỹ đạo DTW so với video mẫu",
            fmt_pattern="{v:.1f}°",
            direction="low_good",
            ok=11.0,
            border=19.0,
            msg=dict(
                ok="đạt, chuyển động khớp sát với mẫu chuẩn",
                borderline="ranh giới, biên độ/nhịp pha hơi lệch mẫu chuẩn",
                error="lỗi, chuyển động lệch đáng kể so với video mẫu chuẩn",
            ),
            fix="Quan sát kỹ phần mô tả pha/khớp lệch ở mục nhận xét và kiểm soát tốc độ đồng đều hơn.",
        )
    ]

    for k in active_sigs[:3]:
        curve = np.array(mean_curves[k], dtype=float)
        stds = np.array(std_curves[k], dtype=float)
        lbl = SIGNAL_LABELS.get(k, k)
        if k == "torso_lean":
            peak_lean = float(np.max(curve))
            tol = float(max(7.0, 1.5 * np.mean(stds)))
            m_key = "max_torso_lean"
            metrics.append(MetricSpec(m_key, k, "max"))
            checks.append(CheckSpec(
                key=m_key, label=f"{lbl} tối đa (theo mẫu)", fmt_pattern="{v:.0f}°",
                direction="low_good", ok=round(peak_lean + tol, 1), border=round(peak_lean + tol * 1.8, 1),
                msg=dict(ok="đạt, thân ổn định như mẫu", borderline="ranh giới, thân hơi đổ hơn mẫu", error="lỗi, đổ thân quá mức so với mẫu"),
                fix=f"Giữ thân ổn định quanh ngưỡng mẫu (~{peak_lean:.0f}°).",
            ))
        else:
            # Kiểm tra điểm cực trị chính (min nếu đi xuống, max nếu mở rộng)
            is_valley = seg_cfg.mode == "down_up" or np.argmin(curve) in range(8, 32)
            target_val = float(np.min(curve)) if is_valley else float(np.max(curve))
            tol = float(max(9.0, 1.4 * np.mean(stds)))
            m_key = f"{k}_ext"
            metrics.append(MetricSpec(m_key, k, "min" if is_valley else "max"))
            direction = "low_good" if is_valley else "high_good"
            ok_thr = round(target_val + tol, 1) if is_valley else round(target_val - tol, 1)
            bd_thr = round(target_val + tol * 1.9, 1) if is_valley else round(target_val - tol * 1.9, 1)
            checks.append(CheckSpec(
                key=m_key,
                label=f"{lbl} {'sâu nhất' if is_valley else 'mở rộng nhất'} (mẫu ~{target_val:.0f}°)",
                fmt_pattern="{v:.0f}°",
                direction=direction, ok=ok_thr, border=bd_thr,
                msg=dict(
                    ok=f"đạt biên độ {lbl.lower()} chuẩn",
                    borderline=f"ranh giới, biên độ {lbl.lower()} hơi lệch mẫu ({target_val:.0f}°)",
                    error=f"lỗi, chưa đạt biên độ {lbl.lower()} như mẫu ({target_val:.0f}°)",
                ),
                fix=f"Điều chỉnh {lbl.lower()} hướng tới mức mẫu chuẩn ~{target_val:.0f}°.",
            ))

    metrics.extend([
        MetricSpec("bar_drift", "bar_x", "bar_drift_cm"),
        MetricSpec("peak_speed", "bar_speed", "concentric_peak_speed"),
        MetricSpec("avg_speed", "bar_speed", "concentric_avg_speed"),
        MetricSpec("speed_ratio", "peak_speed", "speed_ratio"),
    ])
    checks.append(CheckSpec(key="peak_speed", label="Tốc độ đỉnh", fmt_pattern="{v:.2f} m/s", direction="none"))

    spec = ExerciseSpec(
        code=code.strip().lower().replace(" ", "_"),
        name=name,
        description=description or f"Bài tập tự học từ {ref_template['n_reps']} rep mẫu chuẩn (DTW Reference).",
        segmentation=seg_cfg,
        metrics=metrics,
        checks=checks,
        reference_template=ref_template,
        is_builtin=False,
    )
    summary = {
        "code": spec.code,
        "name": spec.name,
        "segmentation": seg_cfg.to_dict(),
        "n_reference_reps": ref_template["n_reps"],
        "active_signals": active_sigs,
        "rom_by_signal": ref_template["rom"],
    }
    return spec, summary


def evaluate_against_reference(
    ctx: dict[str, Any],
    segs: list[tuple[int, int]],
    spec: ExerciseSpec,
) -> list[dict[str, Any]]:
    """So khớp từng rep với Golden Reference bằng DTW để tính sai số & chỉ rõ sai ở khớp nào/pha nào."""
    ref = spec.reference_template
    if not ref:
        return []
    sigs = ctx["signals"]
    active = [k for k in ref.get("active_signals", []) if k in ref.get("mean", {}) and k in sigs]
    if not active:
        return []

    M = int(ref.get("phase_points", PHASE_POINTS))
    ref_mat = np.column_stack([np.array(ref["mean"][k], dtype=float) for k in active])

    results: list[dict[str, Any]] = []
    for s, e in segs:
        rep_mat = np.column_stack([_resample_1d(sigs[k][s:e + 1], M) for k in active])
        dtw_err, path = dtw_align(rep_mat, ref_mat, window=max(6, M // 4))

        # Tìm độ lệch lớn nhất theo từng khớp & pha chuyển động trên đường DTW
        p_idx = np.array([p[0] for p in path])
        r_idx = np.array([p[1] for p in path])
        signed_diffs = rep_mat[p_idx] - ref_mat[r_idx]  # (len_path, D)

        joint_notes: list[str] = []
        worst_list: list[tuple[float, str, int, float]] = []
        for d_i, k in enumerate(active):
            col = signed_diffs[:, d_i]
            j_peak = int(np.argmax(np.abs(col)))
            max_signed = float(col[j_peak])
            if abs(max_signed) >= 10.0:
                phase_pct = int(round(100.0 * r_idx[j_peak] / max(1, M - 1)))
                worst_list.append((abs(max_signed), k, phase_pct, max_signed))

        worst_list.sort(key=lambda x: -x[0])
        for _, k, pct, sdiff in worst_list[:2]:
            phase_name = "đầu rep" if pct < 30 else ("giữa rep" if pct <= 70 else "cuối rep")
            dir_txt = "lớn hơn" if sdiff > 0 else "nhỏ hơn"
            lbl = SIGNAL_LABELS.get(k, k).lower()
            joint_notes.append(f"Pha {phase_name} ({pct}%): {lbl} {dir_txt} mẫu chuẩn {sdiff:+.0f}°")

        results.append({
            "dtw_form_error": round(float(dtw_err), 2),
            "reference_feedback": joint_notes,
        })
    return results
