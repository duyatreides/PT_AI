"""Phân tích động học chuyên sâu: 3D world landmarks + Bar Path + QC camera + tách rep đa bài tập."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .exercises import ExerciseSpec, get_exercise
from .pose import EDGE_ROWS, PoseSequence

log = logging.getLogger(__name__)

LM = dict(
    shoulder=(11, 12), elbow=(13, 14), wrist=(15, 16), hip=(23, 24),
    knee=(25, 26), ankle=(27, 28), heel=(29, 30), toe=(31, 32),
)
NOSE = 0


class AnalysisError(RuntimeError):
    """Video không đủ điều kiện phân tích (không thấy người, không có rep...)."""


def moving_avg(x: np.ndarray, k: int = 5) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if k <= 1 or len(x) < k:
        return x
    pad = k // 2
    return np.convolve(np.pad(x, (pad, pad), mode="edge"), np.ones(k) / k, mode="valid")


def smooth_signal(x: np.ndarray, window: int = 7) -> np.ndarray:
    """Làm mượt Savitzky-Golay (giữ biên độ đỉnh tốc độ tốt hơn moving_avg), fallback sang moving_avg."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 7:
        return moving_avg(x, 3)
    w = min(window, n if n % 2 == 1 else n - 1)
    if w < 5:
        return moving_avg(x, 3)
    try:
        from scipy.signal import savgol_filter
        return savgol_filter(x, window_length=w, polyorder=2, mode="interp")
    except Exception:  # noqa: BLE001
        return moving_avg(x, 5)


def fill_nan(a: np.ndarray) -> np.ndarray:
    a = a.copy()
    for idx in np.ndindex(a.shape[1:]):
        col = a[(slice(None),) + idx]
        bad = np.isnan(col)
        if bad.any() and not bad.all():
            col[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), col[~bad])
    return a


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Tính góc khớp tại b (độ), hỗ trợ cả 2D (N,2) và 3D (N,3)."""
    ba, bc = a - b, c - b
    cosv = (ba * bc).sum(-1) / (np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0)))


def find_segments(mask: np.ndarray) -> list[tuple[int, int]]:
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


def _sagittal_tilt_3d(vec: np.ndarray, foot_xz: np.ndarray) -> np.ndarray:
    """Góc nghiêng so với phương thẳng đứng hướng lên (0,-1,0) chiếu lên mặt phẳng dọc (foot_xz, up)."""
    up = -vec[:, 1]
    fwd = vec[:, 0] * foot_xz[:, 0] + vec[:, 2] * foot_xz[:, 1]
    return np.degrees(np.arctan2(fwd, up))


def _assess_quality(
    seq: PoseSequence,
    pts: np.ndarray,
    vis: np.ndarray,
    detected: float,
    has_3d: bool,
    wpts: np.ndarray | None,
    bar_source: str,
    calib_method: str,
) -> dict[str, Any]:
    warnings: list[str] = []
    score = 100.0

    if detected < 0.75:
        score -= (0.75 - detected) * 45.0
        warnings.append(f"Tỉ lệ nhận diện người thấp ({detected * 100:.0f}%): kiểm tra ánh sáng hoặc vật cản.")

    key_joints = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    mean_vis = float(np.mean(vis[:, key_joints]))
    if mean_vis < 0.70:
        score -= (0.70 - mean_vis) * 35.0
        warnings.append(f"Độ rõ khớp trung bình thấp ({mean_vis * 100:.0f}%): tránh mặc đồ quá rộng.")

    # Kiểm tra cắt mép khung hình
    calib = seq.calibration or {}
    fsize = calib.get("frame_size")
    if fsize and fsize[0] > 0 and fsize[1] > 0:
        W, H = fsize
        margin_x, margin_y = 0.015 * W, 0.015 * H
        clipped = np.mean(
            (pts[:, 0, 0] < margin_x) | (pts[:, 0, 0] > W - margin_x)
            | (pts[:, 27, 1] > H - margin_y) | (pts[:, 28, 1] > H - margin_y)
        )
        if clipped > 0.15:
            score -= 12.0
            warnings.append("Một số khớp sát/bị cắt ở mép khung hình: hãy lùi camera xa hơn.")

    camera_yaw_deg = None
    if has_3d and wpts is not None:
        sh_vec = wpts[:, 11] - wpts[:, 12]
        # Nếu hai vai trải dài theo Z -> camera nhìn ngang (~0°); theo X -> nhìn thẳng (~90°)
        yaw = np.degrees(np.arctan2(np.abs(sh_vec[:, 0]), np.abs(sh_vec[:, 2]) + 1e-6))
        camera_yaw_deg = float(np.median(yaw))
        if camera_yaw_deg > 55.0:
            warnings.append(
                f"Góc camera nghiêng khá nhiều (~{camera_yaw_deg:.0f}° so với phương ngang); "
                "đã dùng 3D world landmarks để bù phối cảnh."
            )
            score -= 6.0
    else:
        warnings.append("Không có dữ liệu 3D (chỉ có 2D): cần đặt camera vuông góc 90° bên hông.")
        score -= 8.0

    if bar_source == "wrist_approx":
        warnings.append("Chưa có bộ theo dõi đầu thanh tạ: đang xấp xỉ vị trí tạ bằng cổ tay.")
        score -= 6.0

    return {
        "qc_score": float(round(max(0.0, min(100.0, score)))),
        "detection_rate": float(detected),
        "joint_visibility": mean_vis,
        "camera_yaw_deg": camera_yaw_deg,
        "has_3d": has_3d,
        "bar_source": bar_source,
        "calib_method": calib_method,
        "warnings": warnings,
    }


def _extract_signals(seq: PoseSequence, height_cm: float = 170.0, use_3d: bool = True) -> dict[str, Any]:
    t, N = seq.t, len(seq.t)
    if N < 10 or t[-1] <= t[0]:
        raise AnalysisError("Chuỗi khung hình quá ngắn để phân tích.")
    fps = (N - 1) / (t[-1] - t[0])
    detected = float(np.mean(~np.isnan(seq.pts[:, 0, 0])))
    if detected < 0.3:
        raise AnalysisError("MediaPipe gần như không nhìn thấy người trong video. Kiểm tra góc quay/ánh sáng.")

    vis = np.nan_to_num(seq.vis)
    pts_raw = fill_nan(seq.pts)
    pts = np.stack([np.stack([smooth_signal(pts_raw[:, j, c], 5) for c in range(2)], -1) for j in range(33)], 1)

    has_3d = bool(
        use_3d
        and seq.world_pts is not None
        and np.mean(~np.isnan(seq.world_pts[:, 0, 0])) >= 0.5
    )
    wpts = None
    if has_3d and seq.world_pts is not None:
        w_raw = fill_nan(seq.world_pts)
        wpts = np.stack([np.stack([smooth_signal(w_raw[:, j, c], 5) for c in range(3)], -1) for j in range(33)], 1)

    names = ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]
    side = int(np.argmax([np.mean(vis[:, [LM[n][s] for n in names]]) for s in (0, 1)]))
    g2 = lambda k: pts[:, LM[k][side]]
    sh, el, wr, hip, kn, an, heel, toe = (
        g2(k) for k in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "toe")
    )
    nose = pts[:, NOSE]

    dirn = float(np.sign(np.median(toe[:, 0] - heel[:, 0])) or 1.0)
    L_px = float(np.median(np.linalg.norm(hip - sh, axis=1)))
    if L_px < 10.0:
        raise AnalysisError("Không xác định được tỉ lệ thân người trong khung hình.")

    # Hiệu chuẩn tỉ lệ pixel -> cm: ưu tiên đĩa tạ chuẩn Olympic nếu tracker nhận diện ổn định
    calib = seq.calibration or {}
    px_cm_plate = calib.get("px_per_cm_plate")
    bar_track_rate = float(calib.get("bar_tracking_rate") or 0.0)
    if px_cm_plate and px_cm_plate > 0.5 and bar_track_rate >= 0.15:
        px_cm = float(px_cm_plate)
        calib_method = f"plate_{int(calib.get('plate_diameter_mm', 450))}mm"
    else:
        span_euclid = np.percentile(np.linalg.norm(an - nose, axis=1), 90)
        chain_len = np.percentile(
            np.linalg.norm(sh - hip, axis=1) + np.linalg.norm(hip - kn, axis=1) + np.linalg.norm(kn - an, axis=1),
            90,
        )
        span = max(float(span_euclid), float(chain_len) * (0.88 / 0.77))
        px_cm = span / (0.88 * height_cm)
        calib_method = "height_3d_hybrid" if has_3d else "height_2d"

    # Hợp nhất đường đi thanh tạ (Bar Path)
    wr_mid = 0.5 * (pts[:, 15] + pts[:, 16])
    both_wr_vis = (vis[:, 15] > 0.45) & (vis[:, 16] > 0.45)
    wr_fallback = np.where(both_wr_vis[:, None], wr_mid, wr)

    if seq.bar_xy is not None and seq.bar_conf is not None and len(seq.bar_xy) == N:
        bconf = np.nan_to_num(seq.bar_conf)
        bxy = seq.bar_xy.copy()
        bad_b = np.isnan(bxy[:, 0]) | (bconf < 0.25)
        bxy[bad_b] = wr_fallback[bad_b]
        bar_px = np.stack([smooth_signal(bxy[:, 0], 7), smooth_signal(bxy[:, 1], 7)], -1)
        bar_source = "plate_tracker" if np.mean(bconf >= 0.6) >= 0.20 else "kalman_hand"
    else:
        bar_px = np.stack([smooth_signal(wr_fallback[:, 0], 7), smooth_signal(wr_fallback[:, 1], 7)], -1)
        bar_source = "wrist_approx"

    # Tính góc khớp (3D nếu có pose_world_landmarks, ngược lại 2D)
    if has_3d and wpts is not None:
        g3 = lambda k: wpts[:, LM[k][side]]
        w_sh, w_el, w_wr, w_hip, w_kn, w_an, w_heel, w_toe = (
            g3(k) for k in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "toe")
        )
        foot_xz = w_toe[:, [0, 2]] - w_heel[:, [0, 2]]
        foot_norm = np.linalg.norm(foot_xz, axis=1, keepdims=True) + 1e-6
        foot_dir = np.median(foot_xz / foot_norm, axis=0)
        foot_dir = foot_dir / (np.linalg.norm(foot_dir) + 1e-6)
        foot_arr = np.broadcast_to(foot_dir, (N, 2))

        knee_a = smooth_signal(joint_angle(w_hip, w_kn, w_an), 5)
        hip_a = smooth_signal(joint_angle(w_sh, w_hip, w_kn), 5)
        elbow_a = smooth_signal(joint_angle(w_sh, w_el, w_wr), 5)
        shoulder_a = smooth_signal(joint_angle(w_hip, w_sh, w_el), 5)
        torso_lean = smooth_signal(_sagittal_tilt_3d(w_sh - w_hip, foot_arr), 5)
        arm_vert = smooth_signal(_sagittal_tilt_3d(w_wr - w_sh, foot_arr), 5)
        forearm_a = smooth_signal(_sagittal_tilt_3d(w_wr - w_el, foot_arr), 5)
        shin_a = smooth_signal(_sagittal_tilt_3d(w_kn - w_an, foot_arr), 5)

        lknee = joint_angle(wpts[:, 23], wpts[:, 25], wpts[:, 27])
        rknee = joint_angle(wpts[:, 24], wpts[:, 26], wpts[:, 28])
        lhip = joint_angle(wpts[:, 11], wpts[:, 23], wpts[:, 25])
        rhip = joint_angle(wpts[:, 12], wpts[:, 24], wpts[:, 26])
        lelbow = joint_angle(wpts[:, 11], wpts[:, 13], wpts[:, 15])
        relbow = joint_angle(wpts[:, 12], wpts[:, 14], wpts[:, 16])
        lr_knee_diff = smooth_signal(np.abs(lknee - rknee), 5)
        lr_hip_diff = smooth_signal(np.abs(lhip - rhip), 5)
        lr_elbow_diff = smooth_signal(np.abs(lelbow - relbow), 5)
        sh_span = np.linalg.norm(wpts[:, 11] - wpts[:, 12], axis=1) + 1e-6
        lr_shoulder_tilt = smooth_signal(
            np.degrees(np.arcsin(np.clip(np.abs(wpts[:, 11, 1] - wpts[:, 12, 1]) / sh_span, 0.0, 1.0))), 5
        )
    else:
        knee_a = smooth_signal(joint_angle(hip, kn, an), 5)
        hip_a = smooth_signal(joint_angle(sh, hip, kn), 5)
        elbow_a = smooth_signal(joint_angle(sh, el, wr), 5)
        shoulder_a = smooth_signal(joint_angle(hip, sh, el), 5)
        torso_lean = smooth_signal(np.degrees(np.arctan2(dirn * (sh[:, 0] - hip[:, 0]), hip[:, 1] - sh[:, 1])), 5)
        arm_vert = smooth_signal(np.degrees(np.arctan2(dirn * (wr[:, 0] - sh[:, 0]), sh[:, 1] - wr[:, 1])), 5)
        forearm_a = smooth_signal(np.degrees(np.arctan2(dirn * (wr[:, 0] - el[:, 0]), el[:, 1] - wr[:, 1])), 5)
        shin_a = smooth_signal(np.degrees(np.arctan2(dirn * (kn[:, 0] - an[:, 0]), an[:, 1] - kn[:, 1])), 5)

        lr_knee_diff = np.abs(joint_angle(pts[:, 23], pts[:, 25], pts[:, 27]) - joint_angle(pts[:, 24], pts[:, 26], pts[:, 28]))
        lr_hip_diff = np.abs(joint_angle(pts[:, 11], pts[:, 23], pts[:, 25]) - joint_angle(pts[:, 12], pts[:, 24], pts[:, 26]))
        lr_elbow_diff = np.abs(joint_angle(pts[:, 11], pts[:, 13], pts[:, 15]) - joint_angle(pts[:, 12], pts[:, 14], pts[:, 16]))
        sh_span_2d = np.linalg.norm(pts[:, 11] - pts[:, 12], axis=1) + 1e-6
        lr_shoulder_tilt = np.degrees(np.arcsin(np.clip(np.abs(pts[:, 11, 1] - pts[:, 12, 1]) / sh_span_2d, 0.0, 1.0)))

    # Đường đi tạ & vị trí cơ thể theo cm
    mid_foot_x_px = (heel[:, 0] + toe[:, 0]) / 2.0
    bar_y_cm = smooth_signal(-bar_px[:, 1] / px_cm, 7)
    bar_x_cm = smooth_signal(dirn * bar_px[:, 0] / px_cm, 7)
    foot_x_cm = dirn * mid_foot_x_px / px_cm
    bar_speed = np.gradient(bar_y_cm, t) / 100.0
    bar_norm = smooth_signal((sh[:, 1] - bar_px[:, 1]) / L_px, 5)
    hip_y_cm = smooth_signal((an[:, 1] - hip[:, 1]) / px_cm, 7)
    hip_vs_knee_cm = smooth_signal((kn[:, 1] - hip[:, 1]) / px_cm, 5)  # âm = hông thấp hơn gối (hạ sâu tốt)

    lum = np.full(N, np.nan)
    if not np.all(np.isnan(seq.edges)):
        bx = seq.edges[:, :, 0 if dirn > 0 else 1]
        w_mid = (EDGE_ROWS[1] - EDGE_ROWS[0]) / (EDGE_ROWS[2] - EDGE_ROWS[0])
        lum = dirn * (bx[:, 1] - (bx[:, 0] + (bx[:, 2] - bx[:, 0]) * w_mid)) / px_cm * 10.0

    qc = _assess_quality(seq, pts, vis, detected, has_3d, wpts, bar_source, calib_method)
    if has_3d and wpts is not None:
        femur_len = float(np.median(np.linalg.norm(w_hip - w_kn, axis=1)))
        torso_len = float(np.median(np.linalg.norm(w_sh - w_hip, axis=1))) + 1e-6
    else:
        femur_len = float(np.median(np.linalg.norm(hip - kn, axis=1)))
        torso_len = float(L_px) + 1e-6
    femur_torso_ratio = float(np.clip(femur_len / torso_len, 0.4, 1.5))

    return {
        "t": t,
        "N": N,
        "fps": float(fps),
        "side": "phải" if side else "trái",
        "dirn": dirn,
        "px_cm": float(px_cm),
        "L_px": L_px,
        "height_cm": float(height_cm),
        "femur_torso_ratio": femur_torso_ratio,
        "pts": pts,
        "hands": seq.hands,
        "sh": sh,
        "wr": wr,
        "bar_px": bar_px,
        "mid_foot_x_cm": foot_x_cm,
        "qc": qc,
        "signals": {
            "knee_angle": knee_a,
            "hip_angle": hip_a,
            "elbow_angle": elbow_a,
            "shoulder_angle": shoulder_a,
            "torso_lean": torso_lean,
            "arm_vertical_angle": arm_vert,
            "forearm_angle": forearm_a,
            "shin_angle": shin_a,
            "bar_y": bar_y_cm,
            "bar_x": bar_x_cm,
            "bar_speed": bar_speed,
            "bar_norm": bar_norm,
            "hip_y": hip_y_cm,
            "hip_vs_knee_cm": hip_vs_knee_cm,
            "lumbar": lum,
            "lr_knee_diff": lr_knee_diff,
            "lr_hip_diff": lr_hip_diff,
            "lr_elbow_diff": lr_elbow_diff,
            "lr_shoulder_tilt": lr_shoulder_tilt,
        },
    }


def _append_dynamic_features(r: dict[str, Any], ctx: dict[str, Any], s: int, e: int) -> None:
    """Bổ sung đặc trưng sinh cơ học động (hiệu suất đường tạ, độ rung giật jerk, sticking point, chiều cao) cho ML."""
    t = ctx["t"]
    sigs = ctx["signals"]
    bx = sigs["bar_x"][s:e + 1]
    by = sigs["bar_y"][s:e + 1]
    sp = sigs["bar_speed"][s:e + 1]
    ts = t[s:e + 1]

    r["rom_bar_cm"] = float(np.ptp(by))
    if len(bx) >= 2:
        dx = np.diff(bx)
        dy = np.diff(by)
        path_len = float(np.sum(np.hypot(dx, dy)))
        vert_len = float(np.sum(np.abs(dy)))
        r["bar_path_efficiency"] = float(np.clip(vert_len / (path_len + 1e-6), 0.0, 1.0))
    else:
        r["bar_path_efficiency"] = 1.0

    if len(sp) >= 5 and ts[-1] > ts[0]:
        acc = np.gradient(sp, ts)
        jerk = np.gradient(acc, ts)
        r["jerk_index"] = float(np.sqrt(np.mean(jerk ** 2)))
    else:
        r["jerk_index"] = 0.0

    ps, av = r.get("peak_speed"), r.get("avg_speed")
    r["sticking_point_ratio"] = float(np.clip(av / ps, 0.0, 1.5)) if (ps and av is not None and ps > 0.05) else None
    r["height_cm"] = float(ctx["height_cm"])
    r["femur_torso_ratio"] = float(ctx.get("femur_torso_ratio", 0.85))

    # Đánh giá cầm nắm & góc cổ tay từ 21 khớp bàn tay (hoặc 4 điểm Pose)
    from .pose import compute_grip_metrics
    hands_arr = ctx.get("hands")
    pts_arr = ctx["pts"]
    closures, exts = [], []
    step_g = max(1, (e - s + 1) // 12)
    for idx_f in range(s, e + 1, step_g):
        h_f = hands_arr[idx_f] if hands_arr is not None else None
        gm = compute_grip_metrics(pts_arr[idx_f], h_f)
        if gm["closure"] is not None:
            closures.append(gm["closure"])
        if gm["wrist_ext_deg"] is not None:
            exts.append(gm["wrist_ext_deg"])
    if closures:
        r["grip_closure"] = float(np.median(closures))
    if exts:
        r["wrist_ext_deg"] = float(np.percentile(exts, 85))


def _build_telemetry(ctx: dict[str, Any], rep_bounds: list[dict[str, Any]]) -> dict[str, Any]:
    """Tạo dữ liệu chuỗi thời gian nén (~180 điểm) để vẽ biểu đồ Bar Path & góc khớp trên Web UI."""
    N = ctx["N"]
    step = max(1, N // 180)
    idx = np.arange(0, N, step)
    sigs = ctx["signals"]
    bx = sigs["bar_x"][idx] - np.median(sigs["bar_x"][:max(5, N // 10)])
    by = sigs["bar_y"][idx] - np.min(sigs["bar_y"][idx])
    return {
        "t": [round(float(v), 3) for v in ctx["t"][idx]],
        "bar_x_cm": [round(float(v), 2) for v in bx],
        "bar_y_cm": [round(float(v), 2) for v in by],
        "bar_speed": [round(float(v), 3) for v in sigs["bar_speed"][idx]],
        "knee_angle": [round(float(v), 1) for v in sigs["knee_angle"][idx]],
        "hip_angle": [round(float(v), 1) for v in sigs["hip_angle"][idx]],
        "elbow_angle": [round(float(v), 1) for v in sigs["elbow_angle"][idx]],
        "torso_lean": [round(float(v), 1) for v in sigs["torso_lean"][idx]],
        "reps": rep_bounds,
    }


def _analyze_push_press(ctx: dict[str, Any], spec: ExerciseSpec) -> dict[str, Any]:
    """Bộ tách rep và tính chỉ số chuyên biệt cho Push Press / Strict Press (tương thích ngược + nâng cấp 3D/BarPath)."""
    t, N, fps = ctx["t"], ctx["N"], ctx["fps"]
    sigs = ctx["signals"]
    hn = sigs["bar_norm"]
    lo, hi = float(np.percentile(hn, 5)), float(np.percentile(hn, 98))
    rng = hi - lo
    if rng < 0.5:
        raise AnalysisError("Không thấy chuyển động đẩy tạ qua đầu. Kiểm tra camera/góc quay.")

    rack_th, top_th = lo + 0.20 * rng, lo + 0.65 * rng
    segs = [
        (s, e) for s, e in find_segments(hn > rack_th)
        if hn[s:e + 1].max() > top_th and (t[e] - t[s]) >= 0.4
    ]
    if not segs:
        raise AnalysisError("Không phát hiện được rep nào.")

    first_s = segs[0][0]
    bl = slice(0, max(min(first_s - 1, N), 5))
    base_tilt = float(np.median(sigs["torso_lean"][bl]))
    base_foot_cm = float(np.median(ctx["mid_foot_x_cm"][bl]))
    lum = sigs["lumbar"]
    base_lum = float(np.nanmedian(lum[bl])) if not np.all(np.isnan(lum[bl])) else np.nan

    reps, prev_e, bounds = [], 0, []
    for n, (s, e) in enumerate(segs, 1):
        i_top = s + int(np.argmax(hn[s:e + 1]))
        w0, w1 = max(prev_e, s - int(1.0 * fps)), min(s + int(0.25 * fps), i_top)
        i_dip = w0 + int(np.argmin(sigs["knee_angle"][w0:w1 + 1]))
        k = max(1, int(0.15 * fps))
        a, b = max(0, i_top - k), min(N, i_top + k + 1)

        r: dict[str, Any] = {"rep_no": n, "t_top": float(t[i_top])}
        r["torso_dip"] = float(sigs["torso_lean"][i_dip] - base_tilt)
        r["dip_knee"] = float(sigs["knee_angle"][i_dip])
        r["elbow_lockout"] = float(sigs["elbow_angle"][a:b].max())
        r["knee_lockout"] = float(sigs["knee_angle"][a:b].max())
        r["arm_top"] = float(sigs["arm_vertical_angle"][i_top])
        r["bar_foot"] = float(sigs["bar_x"][i_top] - base_foot_cm)
        r["lean_top"] = float(max(0.0, -sigs["torso_lean"][i_top]))
        r["forearm_rack"] = float(sigs["forearm_angle"][i_dip])
        if not np.isnan(base_lum):
            seg_lum = lum[max(0, i_top - 2):i_top + 3]
            if not np.all(np.isnan(seg_lum)):
                r["lumbar"] = float(np.nanmedian(seg_lum) - base_lum)

        near_top = np.flatnonzero(hn[s:e + 1] >= lo + 0.9 * rng)
        k90 = s + int(near_top[-1]) if near_top.size else i_top
        if e < N - 1:
            r["lowering"] = float(t[e] - t[k90])
        r["peak_speed"] = float(sigs["bar_speed"][s:i_top + 1].max())
        dt = t[i_top] - t[s]
        r["avg_speed"] = float((sigs["bar_y"][i_top] - sigs["bar_y"][s]) / dt / 100.0) if dt > 0 else None
        r["bar_drift"] = float(np.ptp(sigs["bar_x"][s:e + 1]))
        r["lr_elbow_diff"] = float(np.mean(sigs["lr_elbow_diff"][s:e + 1]))
        _append_dynamic_features(r, ctx, s, e)
        reps.append(r)
        bounds.append({"rep_no": n, "t_start": round(float(t[s]), 2), "t_key": round(float(t[i_top]), 2), "t_end": round(float(t[e]), 2)})
        prev_e = e

    p0 = reps[0]["peak_speed"]
    for r in reps:
        r["speed_ratio"] = float(r["peak_speed"] / p0) if p0 > 0 else None
    drop = (1.0 - reps[-1]["speed_ratio"]) * 100.0 if len(reps) > 1 and reps[-1]["speed_ratio"] is not None else 0.0
    med_knee = float(np.median([r["dip_knee"] for r in reps]))
    qc = ctx["qc"]
    meta = dict(
        fps=ctx["fps"],
        frames=ctx["N"],
        detection_rate=qc["detection_rate"],
        side=ctx["side"],
        px_per_cm=ctx["px_cm"],
        variant="push" if med_knee < 160 else "strict",
        med_knee=med_knee,
        speed_drop_pct=float(drop),
        height_cm=ctx["height_cm"],
        quality=qc,
        calibration={"method": qc["calib_method"], "bar_source": qc["bar_source"], "px_per_cm": ctx["px_cm"]},
    )
    return {"meta": meta, "reps": reps, "telemetry": _build_telemetry(ctx, bounds)}


def _analyze_declarative(ctx: dict[str, Any], spec: ExerciseSpec) -> dict[str, Any]:
    """Bộ tách rep và tính chỉ số tổng quát cho mọi bài tập (squat, deadlift, bench_press, bài tự tạo)."""
    t, N, fps = ctx["t"], ctx["N"], ctx["fps"]
    sigs = ctx["signals"]
    seg_cfg = spec.segmentation
    if seg_cfg.signal not in sigs:
        raise AnalysisError(f"Bài tập '{spec.code}' tham chiếu tín hiệu không tồn tại: {seg_cfg.signal}")

    sig = sigs[seg_cfg.signal]
    lo, hi = float(np.percentile(sig, 5)), float(np.percentile(sig, 95))
    rng = hi - lo
    if rng < seg_cfg.min_range:
        raise AnalysisError(
            f"Không thấy chuyển động đủ biên độ cho bài '{spec.name}' "
            f"(đo được {rng:.1f}, cần ≥ {seg_cfg.min_range:.1f}). Kiểm tra góc quay hoặc chọn đúng bài tập."
        )

    if seg_cfg.mode == "down_up":
        enter_th = lo + seg_cfg.enter_frac * rng
        peak_th = lo + seg_cfg.peak_frac * rng
        raw_segs = find_segments(sig < enter_th)
        segs = [
            (s, e) for s, e in raw_segs
            if sig[s:e + 1].min() < peak_th and (t[e] - t[s]) >= seg_cfg.min_duration_s
        ]
    else:  # up_down
        enter_th = lo + seg_cfg.enter_frac * rng
        peak_th = lo + seg_cfg.peak_frac * rng
        raw_segs = find_segments(sig > enter_th)
        segs = [
            (s, e) for s, e in raw_segs
            if sig[s:e + 1].max() > peak_th and (t[e] - t[s]) >= seg_cfg.min_duration_s
        ]

    if not segs:
        raise AnalysisError(f"Không phát hiện được rep nào cho bài '{spec.name}'.")

    first_s = segs[0][0]
    bl = slice(0, max(min(first_s - 1, N), 5))
    base_foot_cm = float(np.median(ctx["mid_foot_x_cm"][bl]))
    k_win = max(1, int(0.15 * fps))
    ref_results: list[dict[str, Any]] = []
    if spec.reference_template:
        from .reference import evaluate_against_reference
        ref_results = evaluate_against_reference(ctx, segs, spec)
    reps, bounds = [], []

    for n, (s, e) in enumerate(segs, 1):
        i_peak = s + int(np.argmax(sig[s:e + 1]))
        i_val = s + int(np.argmin(sig[s:e + 1]))
        i_key = i_val if seg_cfg.mode == "down_up" else i_peak
        r: dict[str, Any] = {"rep_no": n, "t_top": float(t[i_key])}

        for m in spec.metrics:
            if m.agg == "speed_ratio":
                continue
            arr = sigs.get(m.signal)
            if arr is None and m.signal != "peak_speed":
                continue
            if arr is not None and np.all(np.isnan(arr)):
                continue

            base_val = float(np.nanmedian(arr[bl])) if (m.baseline_subtract and arr is not None and not np.all(np.isnan(arr[bl]))) else 0.0
            val: float | None = None

            if m.agg == "at_peak":
                val = float(arr[i_peak] - base_val)
            elif m.agg == "at_valley":
                val = float(arr[i_val] - base_val)
            elif m.agg == "at_start":
                val = float(arr[s] - base_val)
            elif m.agg == "at_end":
                val = float(arr[e] - base_val)
            elif m.agg == "min":
                val = float(np.nanmin(arr[s:e + 1]) - base_val)
            elif m.agg == "max":
                val = float(np.nanmax(arr[s:e + 1]) - base_val)
            elif m.agg == "mean":
                val = float(np.nanmean(arr[s:e + 1]) - base_val)
            elif m.agg == "abs_at_peak":
                val = float(abs(arr[i_peak] - base_val))
            elif m.agg == "abs_at_valley":
                val = float(abs(arr[i_val] - base_val))
            elif m.agg == "neg_clamped_at_peak":
                val = float(max(0.0, -arr[i_peak]))
            elif m.agg == "max_near_peak":
                a, b = max(0, i_peak - k_win), min(N, i_peak + k_win + 1)
                val = float(np.nanmax(arr[a:b]))
            elif m.agg == "max_delta_from_baseline":
                b_ref = float(np.nanmedian(arr[bl])) if not np.all(np.isnan(arr[bl])) else np.nan
                if not np.isnan(b_ref):
                    diffs = arr[s:e + 1] - b_ref
                    val = float(diffs[int(np.nanargmax(np.abs(diffs)))])
            elif m.agg == "bar_drift_cm":
                val = float(np.ptp(arr[s:e + 1]))
            elif m.agg == "bar_vs_foot_peak":
                val = float(arr[i_peak] - base_foot_cm)
            elif m.agg == "bar_vs_foot_valley":
                val = float(arr[i_val] - base_foot_cm)
            elif m.agg == "bar_vs_foot_start":
                val = float(arr[s] - base_foot_cm)
            elif m.agg == "concentric_peak_speed":
                c0, c1 = (i_val, e) if seg_cfg.mode == "down_up" else (s, i_peak)
                val = float(np.max(arr[c0:c1 + 1])) if c1 >= c0 else 0.0
            elif m.agg == "concentric_avg_speed":
                c0, c1 = (i_val, e) if seg_cfg.mode == "down_up" else (s, i_peak)
                dt = float(t[c1] - t[c0])
                by = sigs["bar_y"]
                val = float((by[c1] - by[c0]) / dt / 100.0) if dt > 0 else 0.0
            elif m.agg == "eccentric_time":
                if seg_cfg.mode == "down_up":
                    val = float(t[i_val] - t[s])
                else:
                    val = float(t[e] - t[i_peak])
            elif m.agg == "concentric_time":
                c0, c1 = (i_val, e) if seg_cfg.mode == "down_up" else (s, i_peak)
                val = float(t[c1] - t[c0])
            elif m.agg == "bottom_pause_time":
                seg_v = sig[s:e + 1]
                vmin = float(seg_v.min())
                near = np.flatnonzero(seg_v <= vmin + 0.08 * rng)
                val = float(t[s + int(near[-1])] - t[s + int(near[0])]) if near.size > 1 else 0.0
            elif m.agg == "hip_rise_lead_deg":
                # Khi deadlift bắt đầu kéo, nếu góc gập thân (torso_lean) tăng thêm ngay đầu pha kéo => hông bật sớm
                early_end = min(i_peak, s + max(2, int(0.35 * (i_peak - s))))
                val = float(max(0.0, np.max(arr[s:early_end + 1]) - arr[s]))

            r[m.key] = val

        _append_dynamic_features(r, ctx, s, e)
        if ref_results and (n - 1) < len(ref_results):
            r["dtw_form_error"] = ref_results[n - 1]["dtw_form_error"]
            r["reference_feedback"] = ref_results[n - 1]["reference_feedback"]
        reps.append(r)
        bounds.append({"rep_no": n, "t_start": round(float(t[s]), 2), "t_key": round(float(t[i_key]), 2), "t_end": round(float(t[e]), 2)})

    if any("peak_speed" in r and r["peak_speed"] is not None for r in reps):
        p0 = reps[0].get("peak_speed") or 0.0
        for r in reps:
            ps = r.get("peak_speed")
            r["speed_ratio"] = float(ps / p0) if (ps is not None and p0 > 0) else None
        drop = (1.0 - reps[-1]["speed_ratio"]) * 100.0 if len(reps) > 1 and reps[-1].get("speed_ratio") is not None else 0.0
    else:
        drop = 0.0

    variant = spec.variant_labels[0]
    med_knee = float(np.median([r.get("dip_knee") or r.get("bottom_knee") or r.get("knee_lockout") or 0.0 for r in reps]))
    if spec.variant_metric and spec.variant_threshold is not None:
        vvals = [r[spec.variant_metric] for r in reps if r.get(spec.variant_metric) is not None]
        if vvals:
            variant = spec.variant_labels[0] if float(np.median(vvals)) < spec.variant_threshold else spec.variant_labels[1]

    qc = ctx["qc"]
    meta = dict(
        fps=ctx["fps"],
        frames=ctx["N"],
        detection_rate=qc["detection_rate"],
        side=ctx["side"],
        px_per_cm=ctx["px_cm"],
        variant=variant,
        med_knee=med_knee,
        speed_drop_pct=float(drop),
        height_cm=ctx["height_cm"],
        quality=qc,
        calibration={"method": qc["calib_method"], "bar_source": qc["bar_source"], "px_per_cm": ctx["px_cm"]},
    )
    return {"meta": meta, "reps": reps, "telemetry": _build_telemetry(ctx, bounds)}


def analyze(
    seq: PoseSequence,
    height_cm: float = 170.0,
    exercise: str | ExerciseSpec = "push_press",
    use_3d: bool = True,
    settings: Any = None,
    repo: Any = None,
) -> dict[str, Any]:
    """Phân tích chuỗi khớp thành các rep & chỉ số cho bài tập chỉ định."""
    spec = exercise if isinstance(exercise, ExerciseSpec) else get_exercise(exercise, settings, repo)
    ctx = _extract_signals(seq, height_cm=height_cm, use_3d=use_3d)
    if spec.custom_analyzer is not None:
        return spec.custom_analyzer(ctx, spec)
    if spec.code == "push_press":
        return _analyze_push_press(ctx, spec)
    return _analyze_declarative(ctx, spec)
