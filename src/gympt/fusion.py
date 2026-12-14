"""Hợp nhất đa camera 3D (Multi-Camera Fusion), đọc cảm biến Apple Watch/IMU & đối chiếu chuẩn VBT."""
from __future__ import annotations

import csv
import io
from typing import Any

import numpy as np

from .pose import PoseSequence


def _motion_curve(seq: PoseSequence) -> np.ndarray:
    """Đường cong năng lượng chuyển động tổng hợp để đồng bộ thời gian hai camera."""
    pts = seq.pts
    wr = 0.5 * (np.nan_to_num(pts[:, 15, 1]) + np.nan_to_num(pts[:, 16, 1]))
    hp = 0.5 * (np.nan_to_num(pts[:, 23, 1]) + np.nan_to_num(pts[:, 24, 1]))
    sig = -(wr + hp)
    if np.std(sig) < 1e-6:
        return np.zeros_like(sig)
    return (sig - np.mean(sig)) / (np.std(sig) + 1e-6)


def _estimate_time_lag(t_a: np.ndarray, sig_a: np.ndarray, t_b: np.ndarray, sig_b: np.ndarray, max_lag_s: float = 3.0) -> float:
    """Tìm độ lệch thời gian tối ưu (giây) để t_b + lag khớp với t_a."""
    dt = 1.0 / 30.0
    t0 = max(float(t_a[0]), float(t_b[0]))
    t1 = min(float(t_a[-1]), float(t_b[-1]))
    if t1 - t0 < 0.8:
        return 0.0
    grid = np.arange(t0, t1, dt)
    ua = np.interp(grid, t_a, sig_a)
    ub = np.interp(grid, t_b, sig_b)
    max_shift = min(int(max_lag_s / dt), len(grid) // 3)
    best_lag, best_corr = 0.0, -1e9
    for k in range(-max_shift, max_shift + 1):
        if k >= 0:
            a_sl, b_sl = ua[k:], ub[:len(ub) - k]
        else:
            a_sl, b_sl = ua[:len(ua) + k], ub[-k:]
        if len(a_sl) < 10:
            continue
        corr = float(np.mean(a_sl * b_sl))
        if corr > best_corr:
            best_corr = corr
            best_lag = k * dt
    return float(best_lag)


def _fit_xz_rotation(wa: np.ndarray, wb: np.ndarray) -> np.ndarray:
    """Tìm ma trận xoay 2x2 quanh trục đứng Y để đưa hệ tọa độ 3D của Cam B về Cam A."""
    core = [11, 12, 23, 24]
    a_xz = wa[:, core, :][:, :, [0, 2]].reshape(-1, 2)
    b_xz = wb[:, core, :][:, :, [0, 2]].reshape(-1, 2)
    ok = ~(np.isnan(a_xz).any(axis=1) | np.isnan(b_xz).any(axis=1))
    if ok.sum() < 8:
        return np.eye(2)
    A = a_xz[ok] - np.mean(a_xz[ok], axis=0)
    B = b_xz[ok] - np.mean(b_xz[ok], axis=0)
    H = B.T @ A
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return R


def fuse_multi_camera(seq_a: PoseSequence, seq_b: PoseSequence) -> PoseSequence:
    """Hợp nhất 2 góc quay (Cam A làm chuẩn + Cam B bù che khuất bằng world_pts 3D có trọng số visibility)."""
    t_a, t_b = seq_a.t, seq_b.t
    lag = _estimate_time_lag(t_a, _motion_curve(seq_a), t_b, _motion_curve(seq_b))
    t_b_aligned = t_b + lag

    vis_b_on_a = np.column_stack([np.interp(t_a, t_b_aligned, np.nan_to_num(seq_b.vis[:, j])) for j in range(33)])
    vis_a = np.nan_to_num(seq_a.vis)
    vis_fused = np.maximum(vis_a, vis_b_on_a)

    w_fused = seq_a.world_pts
    if seq_a.world_pts is not None and seq_b.world_pts is not None:
        wb_interp = np.stack(
            [np.column_stack([np.interp(t_a, t_b_aligned, seq_b.world_pts[:, j, c]) for c in range(3)]) for j in range(33)],
            axis=1,
        )
        R_xz = _fit_xz_rotation(seq_a.world_pts, wb_interp)
        wb_rot = wb_interp.copy()
        xz = wb_interp[:, :, [0, 2]].reshape(-1, 2) @ R_xz.T
        xz_3 = xz.reshape(len(t_a), 33, 2)
        wb_rot[:, :, 0] = xz_3[:, :, 0]
        wb_rot[:, :, 2] = xz_3[:, :, 1]

        wa_ok = ~np.isnan(seq_a.world_pts)
        wb_ok = ~np.isnan(wb_rot)
        wa_val = np.where(wa_ok, seq_a.world_pts, 0.0)
        wb_val = np.where(wb_ok, wb_rot, 0.0)
        weight_a = np.where(wa_ok, np.maximum(0.05, vis_a[:, :, None]), 0.0)
        weight_b = np.where(wb_ok, np.maximum(0.05, vis_b_on_a[:, :, None]), 0.0)
        denom = weight_a + weight_b
        w_fused = np.where(denom > 0, (wa_val * weight_a + wb_val * weight_b) / (denom + 1e-9), np.nan)

    calib = dict(seq_a.calibration or {})
    calib.update({"multi_camera": True, "n_cameras": 2, "sync_lag_s": round(lag, 3)})
    return PoseSequence(
        t=seq_a.t,
        pts=seq_a.pts,
        vis=vis_fused,
        edges=seq_a.edges,
        world_pts=w_fused,
        bar_xy=seq_a.bar_xy,
        bar_conf=seq_a.bar_conf,
        hands=seq_a.hands,
        calibration=calib,
    )


def _pick_col(headers: list[str], candidates: tuple[str, ...]) -> str | None:
    low = {h.strip().lower(): h for h in headers}
    for c in candidates:
        if c in low:
            return low[c]
    for h in headers:
        hl = h.strip().lower()
        if any(c in hl for c in candidates):
            return h
    return None


def parse_imu_csv(text: str) -> dict[str, np.ndarray]:
    """Đọc CSV cảm biến gia tốc (Apple Watch Sensor Logger / IMU): hỗ trợ seconds_elapsed, ax/ay/az."""
    reader = csv.DictReader(io.StringIO(text.strip()))
    headers = reader.fieldnames or []
    t_col = _pick_col(headers, ("seconds_elapsed", "time", "t", "timestamp"))
    ax_col = _pick_col(headers, ("accelerationx", "useraccelerationx", "ax", "x"))
    ay_col = _pick_col(headers, ("accelerationy", "useraccelerationy", "ay", "y"))
    az_col = _pick_col(headers, ("accelerationz", "useraccelerationz", "az", "z"))
    if not (t_col and ax_col and ay_col and az_col):
        raise ValueError("File IMU cần có cột thời gian (seconds_elapsed/t) và gia tốc 3 trục (x/y/z).")

    ts, ax, ay, az = [], [], [], []
    for row in reader:
        try:
            ts.append(float(row[t_col]))
            ax.append(float(row[ax_col]))
            ay.append(float(row[ay_col]))
            az.append(float(row[az_col]))
        except (TypeError, ValueError):
            continue
    if len(ts) < 10:
        raise ValueError("File IMU có quá ít mẫu dữ liệu.")

    t = np.array(ts, dtype=float)
    t = t - t[0]
    a_mag = np.sqrt(np.array(ax) ** 2 + np.array(ay) ** 2 + np.array(az) ** 2)
    # Nếu là tổng gia tốc có trọng lực (~9.81 m/s^2 hoặc ~1.0g), chuẩn hóa sang m/s^2 không trọng lực
    med = float(np.median(a_mag))
    if 0.7 <= med <= 1.3:  # đơn vị g
        a_net = (a_mag - med) * 9.81
    else:
        a_net = a_mag - med
    return {"t": t, "a_net": a_net}


def fuse_imu_with_reps(reps: list[dict[str, Any]], imu: dict[str, np.ndarray]) -> dict[str, Any]:
    """Khớp tín hiệu gia tốc Apple Watch/IMU vào từng rep để bổ sung & đối chiếu vận tốc."""
    t_imu, a_net = imu["t"], imu["a_net"]
    if len(t_imu) < 10:
        return {"matched": 0, "reps": []}

    # Tích phân vận tốc theo cửa sổ ngắn quanh mỗi rep (reset mỗi rep để tránh trôi tích phân)
    diffs = []
    out_rows = []
    for r in reps:
        t_key = float(r.get("t_top") or 0.0)
        mask = (t_imu >= max(0.0, t_key - 1.2)) & (t_imu <= t_key + 0.4)
        if mask.sum() < 5:
            continue
        tw = t_imu[mask]
        aw = np.maximum(0.0, a_net[mask])
        vel_est = np.zeros_like(aw)
        for i in range(1, len(tw)):
            vel_est[i] = vel_est[i - 1] + 0.5 * (aw[i] + aw[i - 1]) * (tw[i] - tw[i - 1])
        imu_peak = float(np.max(vel_est))
        cam_peak = r.get("peak_speed")
        r["imu_peak_speed"] = round(imu_peak, 3)
        if cam_peak is not None:
            r["fused_peak_speed"] = round(0.6 * float(cam_peak) + 0.4 * imu_peak, 3)
            diffs.append(abs(float(cam_peak) - imu_peak))
        out_rows.append({"rep_no": r["rep_no"], "cam_peak": cam_peak, "imu_peak": round(imu_peak, 3)})

    return {
        "matched": len(out_rows),
        "mae_vs_imu_mps": round(float(np.mean(diffs)), 3) if diffs else None,
        "reps": out_rows,
    }


def parse_vbt_csv(text: str) -> list[dict[str, float]]:
    """Đọc file đối chiếu chuẩn từ cảm biến VBT (Vitruve/RepOne/GymAware): rep_no, peak_speed, avg_speed."""
    reader = csv.DictReader(io.StringIO(text.strip()))
    headers = reader.fieldnames or []
    rep_col = _pick_col(headers, ("rep_no", "rep"))
    pk_col = _pick_col(headers, ("peak_speed", "peak_velocity", "peak_v"))
    av_col = _pick_col(headers, ("avg_speed", "mean_velocity", "mean_v"))
    if not (rep_col and pk_col):
        raise ValueError("File đối chiếu VBT cần có cột rep_no (hoặc rep) và peak_speed (hoặc peak_velocity).")
    out = []
    for row in reader:
        try:
            item = {"rep_no": int(float(row[rep_col])), "vbt_peak_speed": float(row[pk_col])}
            if av_col and row.get(av_col):
                item["vbt_avg_speed"] = float(row[av_col])
            out.append(item)
        except (TypeError, ValueError):
            continue
    if not out:
        raise ValueError("Không đọc được dòng dữ liệu VBT hợp lệ nào.")
    return out


def benchmark_against_vbt(reps: list[dict[str, Any]], vbt_rows: list[dict[str, float]]) -> dict[str, Any]:
    """So sánh sai số giữa Camera và thiết bị VBT chuẩn (MAE, RMSE, độ lệch bias & hệ số hiệu chuẩn)."""
    vbt_map = {int(v["rep_no"]): v for v in vbt_rows}
    peak_errs, peak_bias, ratios, details = [], [], [], []
    for r in reps:
        rn = int(r["rep_no"])
        if rn not in vbt_map or r.get("peak_speed") is None:
            continue
        cam_p = float(r["peak_speed"])
        vbt_p = float(vbt_map[rn]["vbt_peak_speed"])
        err = cam_p - vbt_p
        peak_errs.append(abs(err))
        peak_bias.append(err)
        if cam_p > 0.05:
            ratios.append(vbt_p / cam_p)
        details.append({
            "rep_no": rn,
            "camera_peak_mps": round(cam_p, 3),
            "vbt_peak_mps": round(vbt_p, 3),
            "diff_mps": round(err, 3),
        })
    if not details:
        raise ValueError("Không khớp được rep nào giữa buổi tập và file VBT.")
    return {
        "n_matched": len(details),
        "mae_peak_mps": round(float(np.mean(peak_errs)), 3),
        "rmse_peak_mps": round(float(np.sqrt(np.mean(np.square(peak_bias)))), 3),
        "bias_peak_mps": round(float(np.mean(peak_bias)), 3),
        "recommended_scale_factor": round(float(np.median(ratios)), 3) if ratios else 1.0,
        "details": details,
    }
