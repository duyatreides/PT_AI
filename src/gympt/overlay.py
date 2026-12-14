"""Vẽ khung xương, khớp thanh thoát (anti-aliased), đường đi thanh tạ và HUD kính mờ cho camera trực tiếp."""
from __future__ import annotations

from typing import Sequence

import numpy as np

# Phân nhóm xương theo màu (BGR) dịu mắt, thể thao
_TORSO_EDGES = ((11, 12), (11, 23), (12, 24), (23, 24))
_LEFT_EDGES = ((11, 13), (13, 15), (23, 25), (25, 27), (27, 29), (27, 31))
_RIGHT_EDGES = ((12, 14), (14, 16), (24, 26), (26, 28), (28, 30), (28, 32))

_COL_TORSO = (232, 212, 38)    # Cyan ngọc thanh thoát
_COL_LEFT = (166, 224, 94)     # Mint dịu
_COL_RIGHT = (248, 189, 56)    # Sky blue sáng
_COL_BAR = (48, 178, 255)      # Cam hổ phách cho tạ / Bar Path
_COL_LOW_VIS = (120, 145, 255) # San hô nhạt khi khớp khuất
_COL_BG = (20, 16, 13)         # Than tối (BGR của #0d1014)

# Chỉ vẽ các khớp vận động chính, tránh rối mắt bởi mặt/ngón tay
_PRIMARY_JOINTS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
_MINOR_JOINTS = (29, 30, 31, 32)
_HAND_CONNS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)
_POSE_HAND_EDGES = ((15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20))


def _pt_ok(p: np.ndarray, v: np.ndarray, idx: int, min_v: float = 0.2) -> bool:
    return not np.isnan(p[idx, 0]) and not np.isnan(p[idx, 1]) and float(v[idx]) >= min_v


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float | None:
    if np.isnan(a[0]) or np.isnan(b[0]) or np.isnan(c[0]):
        return None
    ba, bc = a - b, c - b
    na, nc = float(np.linalg.norm(ba)), float(np.linalg.norm(bc))
    if na < 1e-3 or nc < 1e-3:
        return None
    cosv = float(np.dot(ba, bc) / (na * nc))
    return float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0))))


def _draw_pill(cv2, canvas: np.ndarray, text: str, org: tuple[int, int], accent: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.45, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    x, y = org
    x0, y0 = max(4, x - 6), max(4, y - th - 5)
    x1, y1 = min(canvas.shape[1] - 4, x + tw + 6), min(canvas.shape[0] - 4, y + 5)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), _COL_BG, -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), accent, 1, cv2.LINE_AA)
    cv2.putText(canvas, text, (x0 + 6, y1 - 5), font, scale, (240, 244, 248), thick, cv2.LINE_AA)


def render_live_frame(
    frame: np.ndarray,
    p: np.ndarray,
    v: np.ndarray,
    bar_xy: np.ndarray,
    bar_conf: float,
    plate_r: float | None,
    bar_history: Sequence[np.ndarray],
    elapsed_s: float,
    has_3d: bool = True,
    hands: np.ndarray | None = None,
) -> np.ndarray:
    """Vẽ khung xương thanh thoát, góc khớp live, đường tạ mờ dần và HUD kính mờ lên frame."""
    import cv2

    H, W = frame.shape[:2]
    layer = frame.copy()

    # 1. Vẽ xương mảnh anti-aliased theo nhóm màu
    person_visible = not np.isnan(p[0, 0]) or not np.isnan(p[11, 0]) or not np.isnan(p[12, 0])
    if person_visible:
        for edges, col in ((_TORSO_EDGES, _COL_TORSO), (_LEFT_EDGES, _COL_LEFT), (_RIGHT_EDGES, _COL_RIGHT)):
            for a, b in edges:
                if _pt_ok(p, v, a, 0.15) and _pt_ok(p, v, b, 0.15):
                    pa = (int(round(p[a, 0])), int(round(p[a, 1])))
                    pb = (int(round(p[b, 0])), int(round(p[b, 1])))
                    vis_min = min(float(v[a]), float(v[b]))
                    draw_col = col if vis_min >= 0.45 else _COL_LOW_VIS
                    cv2.line(layer, pa, pb, draw_col, 2, cv2.LINE_AA)

        # 2. Vẽ các khớp thanh thoát: vòng ngoài trắng/mảnh + tâm màu nhỏ
        for idx in _PRIMARY_JOINTS:
            if not _pt_ok(p, v, idx, 0.15):
                continue
            cx, cy = int(round(p[idx, 0])), int(round(p[idx, 1]))
            if idx in (11, 12, 23, 24):
                col = _COL_TORSO
            elif idx % 2 == 1:
                col = _COL_LEFT
            else:
                col = _COL_RIGHT
            if float(v[idx]) < 0.45:
                col = _COL_LOW_VIS
            cv2.circle(layer, (cx, cy), 5, (245, 248, 250), 1, cv2.LINE_AA)
            cv2.circle(layer, (cx, cy), 3, col, -1, cv2.LINE_AA)

        for idx in _MINOR_JOINTS:
            if _pt_ok(p, v, idx, 0.25):
                cx, cy = int(round(p[idx, 0])), int(round(p[idx, 1]))
                cv2.circle(layer, (cx, cy), 2, (200, 210, 220), -1, cv2.LINE_AA)

        # 2b. Vẽ bàn tay & ngón tay cầm nắm (21 khớp HandLandmarker hoặc fallback 4 điểm Pose)
        drew_21 = False
        if hands is not None:
            for side_idx, col in ((0, _COL_LEFT), (1, _COL_RIGHT)):
                hpts = hands[side_idx]
                if np.isnan(hpts[0, 0]):
                    continue
                drew_21 = True
                for a, b in _HAND_CONNS:
                    if not (np.isnan(hpts[a, 0]) or np.isnan(hpts[b, 0])):
                        pa = (int(round(hpts[a, 0])), int(round(hpts[a, 1])))
                        pb = (int(round(hpts[b, 0])), int(round(hpts[b, 1])))
                        cv2.line(layer, pa, pb, col, 1, cv2.LINE_AA)
                for j in range(21):
                    if not np.isnan(hpts[j, 0]):
                        cx, cy = int(round(hpts[j, 0])), int(round(hpts[j, 1]))
                        rad_j = 3 if j in (0, 4, 8, 12, 16, 20) else 2
                        cv2.circle(layer, (cx, cy), rad_j, (245, 250, 255) if j in (4, 8, 12, 16, 20) else col, -1, cv2.LINE_AA)
        if not drew_21:
            for a, b in _POSE_HAND_EDGES:
                if _pt_ok(p, v, a, 0.25) and _pt_ok(p, v, b, 0.25):
                    col = _COL_LEFT if a % 2 == 1 else _COL_RIGHT
                    cv2.line(layer, (int(p[a, 0]), int(p[a, 1])), (int(p[b, 0]), int(p[b, 1])), col, 1, cv2.LINE_AA)

    # 3. Vẽ dải đường đi thanh tạ (Bar Path) mờ dần theo thời gian
    pts_hist = [xy for xy in bar_history[-45:] if not np.isnan(xy[0])]
    if len(pts_hist) >= 2:
        n_seg = len(pts_hist) - 1
        for i in range(n_seg):
            frac = (i + 1) / n_seg
            p1 = (int(round(pts_hist[i][0])), int(round(pts_hist[i][1])))
            p2 = (int(round(pts_hist[i + 1][0])), int(round(pts_hist[i + 1][1])))
            c_seg = (
                int(40 + 40 * frac),
                int(120 + 70 * frac),
                int(160 + 95 * frac),
            )
            cv2.line(layer, p1, p2, c_seg, 1 if frac < 0.5 else 2, cv2.LINE_AA)

    # Tâm thanh tạ / đĩa tạ với vòng ngắm mảnh
    if not np.isnan(bar_xy[0]):
        bx, by = int(round(bar_xy[0])), int(round(bar_xy[1]))
        rad = int(round(plate_r)) if (plate_r and plate_r > 8) else 11
        cv2.circle(layer, (bx, by), rad, _COL_BAR, 1, cv2.LINE_AA)
        cv2.circle(layer, (bx, by), 4, _COL_BAR, -1, cv2.LINE_AA)
        cv2.line(layer, (bx - 8, by), (bx + 8, by), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(layer, (bx, by - 8), (bx, by + 8), (255, 255, 255), 1, cv2.LINE_AA)

    # Trộn lớp đồ họa nhẹ nhàng (alpha = 0.80) để không che mất đường nét cơ thể
    out = cv2.addWeighted(layer, 0.80, frame, 0.20, 0)

    # 4. Nhãn số đo góc khớp trực tiếp (bên rõ hơn)
    left_vis = float(np.mean(v[[11, 13, 15, 23, 25, 27]]))
    right_vis = float(np.mean(v[[12, 14, 16, 24, 26, 28]]))
    s_off = 0 if left_vis >= right_vis else 1
    knee_a = _angle_deg(p[23 + s_off], p[25 + s_off], p[27 + s_off])
    elbow_a = _angle_deg(p[11 + s_off], p[13 + s_off], p[15 + s_off])
    if knee_a is not None and _pt_ok(p, v, 25 + s_off, 0.35):
        kx, ky = int(p[25 + s_off, 0]) + 10, int(p[25 + s_off, 1])
        _draw_pill(cv2, out, f"{knee_a:.0f} deg", (kx, ky), _COL_LEFT if s_off == 0 else _COL_RIGHT)
    if elbow_a is not None and _pt_ok(p, v, 13 + s_off, 0.35):
        ex, ey = int(p[13 + s_off, 0]) + 10, int(p[13 + s_off, 1])
        _draw_pill(cv2, out, f"{elbow_a:.0f} deg", (ex, ey), _COL_LEFT if s_off == 0 else _COL_RIGHT)

    # 5. Thanh HUD kính mờ trên cùng
    hud = out.copy()
    cv2.rectangle(hud, (0, 0), (W, 42), _COL_BG, -1)
    out = cv2.addWeighted(hud, 0.62, out, 0.38, 0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    mins, secs = divmod(elapsed_s, 60.0)
    timer_txt = f"{int(mins):02d}:{secs:04.1f}"
    cv2.circle(out, (18, 21), 5, (80, 220, 120) if person_visible else (90, 90, 240), -1, cv2.LINE_AA)
    cv2.putText(out, f"GYM PT AI  {timer_txt}", (32, 26), font, 0.56, (240, 245, 250), 1, cv2.LINE_AA)

    from .pose import compute_grip_metrics
    grip = compute_grip_metrics(p, hands)
    grip_txt = f"  |  GRIP {grip['label']}" if grip["label"] != "—" else ""
    mode_txt = ("3D ON" if has_3d else "2D") + f"  |  BAR {bar_conf * 100:.0f}%" + grip_txt
    cv2.putText(out, mode_txt, (215, 26), font, 0.45, (180, 210, 230), 1, cv2.LINE_AA)

    hint = "[Q] Ket thuc & Bao cao"
    (hw, _), _ = cv2.getTextSize(hint, font, 0.46, 1)
    cv2.putText(out, hint, (max(10, W - hw - 14), 26), font, 0.46, (170, 190, 205), 1, cv2.LINE_AA)
    return out
