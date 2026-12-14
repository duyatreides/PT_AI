"""Dữ liệu mô phỏng đa bài tập: dùng cho test, lệnh `gympt demo`, và thử nghiệm khi chưa có camera thật."""
from __future__ import annotations

import numpy as np

from .pose import PoseSequence


def make_pose_sequence(
    fps: int = 30,
    reps: int = 3,
    lower_s: float = 0.8,
    dip_deg: float = 50,
    elbow_bend: float = 4,
    forearm_px: float = 25,
    lean_deg: float = 0,
    fatigue: float = 0.0,
    seed: int = 0,
) -> PoseSequence:
    rng = np.random.default_rng(seed)
    seq = []
    for r in range(reps):
        seq += [("stand", 0.5), ("dip", 0.3), ("drive", 0.45 * (1 + fatigue * r)), ("hold", 0.25), ("lower", lower_s)]
    seq.append(("stand", 0.5))
    T, PTS, VIS, t = [], [], [], 0.0
    for name, dur in seq:
        n = max(2, int(dur * fps))
        for i in range(n):
            u = i / (n - 1)
            k, p = 0.0, 0.0
            if name == "dip":
                k = u
            if name == "drive":
                k, p = 1 - u, min(1.0, u * 1.4) * 0.97
            if name == "hold":
                p = 0.97
            if name == "lower":
                k, p = 0.1 * np.sin(u * np.pi), 0.97 * (1 - u)
            flex = np.radians(dip_deg * k)
            phi = flex / 2
            ank = np.array([300.0, 900.0])
            knee = ank + 200 * np.array([np.sin(phi), -np.cos(phi)])
            hp = knee + 200 * np.array([-np.sin(phi), -np.cos(phi)])
            tilt = np.radians(2 + 3 * k - (lean_deg + 2) * p)
            shd = hp + 250 * np.array([np.sin(tilt), -np.cos(tilt)])
            wrist = shd + np.array([forearm_px * (1 - p), -5 - p * 300])
            elbow = shd + np.array([60 * (1 - p) + elbow_bend * p, 100 * (1 - p) - p * 150])
            P, V = np.full((33, 2), np.nan), np.zeros(33)
            for idx, pt in {
                0: shd + [20, -60], 12: shd, 14: elbow, 16: wrist, 24: hp, 26: knee,
                28: ank, 30: ank + [-20, 0], 32: ank + [80, 0],
            }.items():
                P[idx] = pt + rng.normal(0, 0.8, 2)
                V[idx] = 0.99
            T.append(t)
            PTS.append(P)
            VIS.append(V)
            t += 1 / fps
    N = len(T)
    return PoseSequence(np.array(T), np.array(PTS), np.array(VIS), np.full((N, 3, 2), np.nan))


def _to_world_from_2d(P: np.ndarray, px_per_m: float = 450.0) -> np.ndarray:
    """Dựng tọa độ 3D world_pts tương ứng (tâm hông) từ khung xương 2D mô phỏng."""
    hp = 0.5 * (P[23] + P[24]) if not np.isnan(P[23, 0]) else P[24]
    W = np.full((33, 3), np.nan)
    for j in range(33):
        if not np.isnan(P[j, 0]):
            # x_world ~ z-depth bên, y_world ~ (P.y - hp.y)/px_per_m, z_world ~ (P.x - hp.x)/px_per_m
            lr = -0.18 if j % 2 == 1 else 0.18
            if j == 0:
                lr = 0.0
            W[j] = np.array([lr, (P[j, 1] - hp[1]) / px_per_m, (P[j, 0] - hp[0]) / px_per_m])
    return W


def _fill_both_sides(base: dict[int, np.ndarray], asym: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    P, V = np.full((33, 2), np.nan), np.zeros(33)
    pairs = {12: 11, 14: 13, 16: 15, 24: 23, 26: 25, 28: 27, 30: 29, 32: 31}
    for idx, pt in base.items():
        P[idx] = pt
        V[idx] = 0.98
        if idx in pairs:
            opp = pairs[idx]
            shift = np.array([asym if opp in (13, 25) else 0.0, 0.0])
            P[opp] = pt + shift
            V[opp] = 0.94
    return P, V


def make_squat_sequence(
    fps: int = 30, reps: int = 4, depth_deg: float = 95.0, lean_deg: float = 28.0,
    lower_s: float = 1.6, drift_px: float = 10.0, seed: int = 1,
) -> PoseSequence:
    rng = np.random.default_rng(seed)
    seq = [("stand", 0.6)]
    for _ in range(reps):
        seq += [("desc", lower_s), ("hold", 0.2), ("asc", 0.8), ("stand", 0.5)]
    T, PTS, VIS, WPTS, BXY, BCONF, t = [], [], [], [], [], [], 0.0
    for name, dur in seq:
        n = max(2, int(dur * fps))
        for i in range(n):
            u = i / (n - 1)
            d = u if name == "desc" else (1.0 if name == "hold" else (1.0 - u if name == "asc" else 0.0))
            flex = np.radians(depth_deg * d)
            ank = np.array([400.0, 900.0])
            shin_ang = np.radians(24.0 * d)
            knee = ank + 195 * np.array([np.sin(shin_ang), -np.cos(shin_ang)])
            femur_ang = np.radians(max(5.0, (depth_deg * 0.95) * d - 10.0))
            hp = knee + 205 * np.array([-np.sin(femur_ang), -np.cos(femur_ang)])
            tl = np.radians(4.0 + lean_deg * d)
            shd = hp + 255 * np.array([np.sin(tl), -np.cos(tl)])
            bar = shd + np.array([drift_px * d - 8.0, -10.0])
            elbow = shd + np.array([-30.0, 120.0])
            wrist = bar + np.array([-15.0, 5.0])
            P, V = _fill_both_sides({
                0: shd + [20, -60], 12: shd, 14: elbow, 16: wrist,
                24: hp, 26: knee, 28: ank, 30: ank + [-22, 0], 32: ank + [82, 0],
            })
            P += rng.normal(0, 0.7, P.shape)
            T.append(t)
            PTS.append(P)
            VIS.append(V)
            WPTS.append(_to_world_from_2d(P))
            BXY.append(bar + rng.normal(0, 0.5, 2))
            BCONF.append(0.95)
            t += 1 / fps
    N = len(T)
    return PoseSequence(
        np.array(T), np.array(PTS), np.array(VIS), np.full((N, 3, 2), np.nan),
        world_pts=np.array(WPTS), bar_xy=np.array(BXY), bar_conf=np.array(BCONF),
        calibration={"frame_size": [960, 1080], "plate_diameter_mm": 450.0, "bar_tracking_rate": 1.0, "has_world_3d": True},
    )


def make_deadlift_sequence(
    fps: int = 30, reps: int = 4, start_lean_deg: float = 55.0, drift_px: float = 12.0, seed: int = 2,
) -> PoseSequence:
    rng = np.random.default_rng(seed)
    seq = [("rest", 0.5)]
    for _ in range(reps):
        seq += [("pull", 0.7), ("lock", 0.35), ("lower", 0.8), ("rest", 0.45)]
    T, PTS, VIS, WPTS, BXY, BCONF, t = [], [], [], [], [], [], 0.0
    for name, dur in seq:
        n = max(2, int(dur * fps))
        for i in range(n):
            u = i / (n - 1)
            up = u if name == "pull" else (1.0 if name == "lock" else (1.0 - u if name == "lower" else 0.0))
            ank = np.array([400.0, 900.0])
            shin_ang = np.radians(16.0 * (1.0 - up))
            knee = ank + 195 * np.array([np.sin(shin_ang), -np.cos(shin_ang)])
            femur_ang = np.radians(48.0 * (1.0 - up))
            hp = knee + 205 * np.array([-np.sin(femur_ang), -np.cos(femur_ang)])
            tl = np.radians(start_lean_deg * (1.0 - up) + 2.0)
            shd = hp + 255 * np.array([np.sin(tl), -np.cos(tl)])
            wrist = shd + np.array([15.0 * (1.0 - up), 260.0])
            elbow = 0.5 * (shd + wrist)
            bar = wrist + np.array([drift_px * (1.0 - up), 4.0])
            P, V = _fill_both_sides({
                0: shd + [20, -60], 12: shd, 14: elbow, 16: wrist,
                24: hp, 26: knee, 28: ank, 30: ank + [-22, 0], 32: ank + [82, 0],
            })
            P += rng.normal(0, 0.7, P.shape)
            T.append(t)
            PTS.append(P)
            VIS.append(V)
            WPTS.append(_to_world_from_2d(P))
            BXY.append(bar + rng.normal(0, 0.5, 2))
            BCONF.append(0.95)
            t += 1 / fps
    N = len(T)
    return PoseSequence(
        np.array(T), np.array(PTS), np.array(VIS), np.full((N, 3, 2), np.nan),
        world_pts=np.array(WPTS), bar_xy=np.array(BXY), bar_conf=np.array(BCONF),
        calibration={"frame_size": [960, 1080], "plate_diameter_mm": 450.0, "bar_tracking_rate": 1.0, "has_world_3d": True},
    )


def make_bench_sequence(
    fps: int = 30, reps: int = 4, pause_s: float = 0.25, seed: int = 3,
) -> PoseSequence:
    rng = np.random.default_rng(seed)
    seq = [("top", 0.5)]
    for _ in range(reps):
        seq += [("desc", 1.2), ("pause", pause_s), ("press", 0.65), ("top", 0.4)]
    T, PTS, VIS, WPTS, BXY, BCONF, t = [], [], [], [], [], [], 0.0
    for name, dur in seq:
        n = max(2, int(dur * fps))
        for i in range(n):
            u = i / (n - 1)
            dn = u if name == "desc" else (1.0 if name == "pause" else (1.0 - u if name == "press" else 0.0))
            shd = np.array([340.0, 520.0])
            hp = np.array([620.0, 535.0])
            knee = np.array([800.0, 540.0])
            ank = np.array([840.0, 740.0])
            bar_y = 260.0 + 205.0 * dn
            bar_x = 345.0 + 35.0 * dn
            wrist = np.array([bar_x, bar_y])
            elbow = np.array([365.0 + 55.0 * dn, 390.0 + 175.0 * dn])
            P, V = _fill_both_sides({
                0: shd + [-55, -25], 12: shd, 14: elbow, 16: wrist,
                24: hp, 26: knee, 28: ank, 30: ank + [-15, 0], 32: ank + [65, 0],
            })
            P += rng.normal(0, 0.7, P.shape)
            T.append(t)
            PTS.append(P)
            VIS.append(V)
            WPTS.append(_to_world_from_2d(P))
            BXY.append(wrist + rng.normal(0, 0.5, 2))
            BCONF.append(0.95)
            t += 1 / fps
    N = len(T)
    return PoseSequence(
        np.array(T), np.array(PTS), np.array(VIS), np.full((N, 3, 2), np.nan),
        world_pts=np.array(WPTS), bar_xy=np.array(BXY), bar_conf=np.array(BCONF),
        calibration={"frame_size": [960, 720], "plate_diameter_mm": 450.0, "bar_tracking_rate": 1.0, "has_world_3d": True},
    )


def make_arm_pull_sequence(
    fps: int = 30, reps: int = 4, torso_tilt_deg: float = 8.0, flex_deg: float = 115.0, seed: int = 4,
) -> PoseSequence:
    """Sinh chuỗi pose cho bài kéo/cuốn tay (Row, Bicep Curl, Pull) có biên độ góc khuỷu rõ."""
    rng = np.random.default_rng(seed)
    seq = [("rest", 0.5)]
    for _ in range(reps):
        seq += [("pull", 0.65), ("hold", 0.2), ("lower", 0.9), ("rest", 0.4)]
    T, PTS, VIS, WPTS, BXY, BCONF, t = [], [], [], [], [], [], 0.0
    for name, dur in seq:
        n = max(2, int(dur * fps))
        for i in range(n):
            u = i / (n - 1)
            f = u if name == "pull" else (1.0 if name == "hold" else (1.0 - u if name == "lower" else 0.0))
            ank = np.array([380.0, 900.0])
            knee = ank + np.array([14.0, -195.0])
            hp = knee + np.array([-22.0, -200.0])
            tl = np.radians(torso_tilt_deg + 2.0 * f)
            shd = hp + 250 * np.array([np.sin(tl), -np.cos(tl)])
            elbow = shd + np.array([15.0 - 20.0 * f, 130.0])
            forearm_ang = np.radians(5.0 + flex_deg * f)
            wrist = elbow + 145 * np.array([np.sin(forearm_ang), np.cos(forearm_ang)])
            P, V = _fill_both_sides({
                0: shd + [20, -55], 12: shd, 14: elbow, 16: wrist,
                24: hp, 26: knee, 28: ank, 30: ank + [-20, 0], 32: ank + [75, 0],
            })
            P += rng.normal(0, 0.7, P.shape)
            T.append(t)
            PTS.append(P)
            VIS.append(V)
            WPTS.append(_to_world_from_2d(P))
            BXY.append(wrist + rng.normal(0, 0.5, 2))
            BCONF.append(0.95)
            t += 1 / fps
    N = len(T)
    return PoseSequence(
        np.array(T), np.array(PTS), np.array(VIS), np.full((N, 3, 2), np.nan),
        world_pts=np.array(WPTS), bar_xy=np.array(BXY), bar_conf=np.array(BCONF),
        calibration={"frame_size": [960, 1080], "plate_diameter_mm": 450.0, "bar_tracking_rate": 1.0, "has_world_3d": True},
    )


def random_params(rng: np.random.Generator) -> dict:
    return dict(
        reps=int(rng.integers(3, 6)),
        lower_s=float(rng.uniform(0.5, 2.0)),
        dip_deg=float(rng.uniform(35, 70)),
        elbow_bend=float(rng.uniform(3, 45)),
        forearm_px=float(rng.uniform(25, 85)),
        lean_deg=float(rng.uniform(0, 12)),
        fatigue=float(rng.uniform(0, 0.4)),
        seed=int(rng.integers(0, 10_000)),
    )


def make_demo_sequence(exercise_code: str, rng: np.random.Generator, spec: object | None = None) -> PoseSequence:
    if exercise_code == "squat":
        return make_squat_sequence(
            reps=int(rng.integers(3, 6)),
            depth_deg=float(rng.uniform(75, 110)),
            lean_deg=float(rng.uniform(22, 46)),
            lower_s=float(rng.uniform(0.9, 2.0)),
            drift_px=float(rng.uniform(5, 24)),
            seed=int(rng.integers(0, 10_000)),
        )
    if exercise_code == "deadlift":
        return make_deadlift_sequence(
            reps=int(rng.integers(3, 6)),
            start_lean_deg=float(rng.uniform(45, 68)),
            drift_px=float(rng.uniform(4, 22)),
            seed=int(rng.integers(0, 10_000)),
        )
    if exercise_code == "bench_press":
        return make_bench_sequence(
            reps=int(rng.integers(3, 6)),
            pause_s=float(rng.uniform(0.05, 0.45)),
            seed=int(rng.integers(0, 10_000)),
        )
    sig = getattr(getattr(spec, "segmentation", None), "signal", "") if spec is not None else ""
    code_l = exercise_code.lower()
    if sig in ("knee_angle", "hip_y") or any(k in code_l for k in ("squat", "lunge", "split")):
        return make_squat_sequence(
            reps=int(rng.integers(3, 6)),
            depth_deg=float(rng.uniform(78, 108)),
            lean_deg=float(rng.uniform(20, 42)),
            lower_s=float(rng.uniform(0.9, 1.8)),
            drift_px=float(rng.uniform(4, 18)),
            seed=int(rng.integers(0, 10_000)),
        )
    if sig == "hip_angle" or any(k in code_l for k in ("rdl", "deadlift", "hinge", "thrust")):
        return make_deadlift_sequence(
            reps=int(rng.integers(3, 6)),
            start_lean_deg=float(rng.uniform(42, 65)),
            drift_px=float(rng.uniform(4, 18)),
            seed=int(rng.integers(0, 10_000)),
        )
    if sig == "elbow_angle" or any(k in code_l for k in ("row", "curl", "pull")):
        tilt = float(rng.uniform(42, 58)) if "row" in code_l else float(rng.uniform(4, 14))
        return make_arm_pull_sequence(
            reps=int(rng.integers(3, 6)),
            torso_tilt_deg=tilt,
            flex_deg=float(rng.uniform(90, 122)),
            seed=int(rng.integers(0, 10_000)),
        )
    return make_pose_sequence(**random_params(rng))


def simulated_coach(rep: dict, rng: np.random.Generator) -> tuple[float, dict[str, bool]]:
    """Huấn luyện viên GIẢ LẬP (chỉ để demo/test)."""
    score = rep["rule_score"] + rng.normal(0, 2.0)
    flags = {k: v != "ok" for k, v in rep["status"].items()}
    low = rep.get("lowering")
    if low is not None and low < 1.0:
        score -= 6
        if "lowering" in flags:
            flags["lowering"] = True
    return float(np.clip(round(score), 0, 100)), flags
