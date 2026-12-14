"""Lấy chuỗi điểm khớp 2D/3D và theo dõi thanh tạ từ camera/video bằng MediaPipe + OpenCV."""
from __future__ import annotations

import io
import json
import logging
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

log = logging.getLogger(__name__)

MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}
HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
SKELETON = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 31), (28, 32), (27, 29), (28, 30),
]
EDGE_ROWS = (0.10, 0.65, 0.95)   # các hàng ảnh dọc thân (vai -> hông) để đo đường cong lưng dưới


@dataclass
class PoseSequence:
    """Dữ liệu thô của một set tập: thời gian, 2D pixel, độ tin cậy, mép lưng, 3D world & vị trí thanh tạ."""
    t: np.ndarray                         # (N,)
    pts: np.ndarray                       # (N, 33, 2) pixel, NaN nếu không thấy người
    vis: np.ndarray                       # (N, 33)
    edges: np.ndarray                     # (N, 3, 2) [min_x, max_x] của mặt nạ phân đoạn ở 3 hàng
    world_pts: np.ndarray | None = None   # (N, 33, 3) mét (tọa độ 3D từ tâm hông của MediaPipe)
    bar_xy: np.ndarray | None = None      # (N, 2) pixel tâm đầu thanh tạ / đĩa tạ được theo dõi
    bar_conf: np.ndarray | None = None    # (N,) độ tin cậy phát hiện tạ [0..1]
    hands: np.ndarray | None = None       # (N, 2, 21, 2) pixel 21 khớp bàn tay [trái, phải]
    calibration: dict[str, Any] | None = None

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        payload: dict[str, Any] = {
            "t": self.t.astype("float64"),
            "pts": self.pts.astype("float32"),
            "vis": self.vis.astype("float16"),
            "edges": self.edges.astype("float32"),
        }
        if self.world_pts is not None:
            payload["world_pts"] = self.world_pts.astype("float32")
        if self.bar_xy is not None:
            payload["bar_xy"] = self.bar_xy.astype("float32")
        if self.bar_conf is not None:
            payload["bar_conf"] = self.bar_conf.astype("float16")
        if self.hands is not None:
            payload["hands"] = self.hands.astype("float32")
        if self.calibration is not None:
            payload["calibration_json"] = np.frombuffer(
                json.dumps(self.calibration, ensure_ascii=False).encode("utf-8"), dtype=np.uint8
            )
        np.savez_compressed(buf, **payload)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, b: bytes) -> "PoseSequence":
        z = np.load(io.BytesIO(b), allow_pickle=False)
        files = set(z.files)
        world_pts = z["world_pts"].astype(float) if "world_pts" in files else None
        bar_xy = z["bar_xy"].astype(float) if "bar_xy" in files else None
        bar_conf = z["bar_conf"].astype(float) if "bar_conf" in files else None
        hands = z["hands"].astype(float) if "hands" in files else None
        calibration = None
        if "calibration_json" in files:
            raw = z["calibration_json"].tobytes().decode("utf-8")
            calibration = json.loads(raw) if raw else None
        return cls(
            t=z["t"].astype(float),
            pts=z["pts"].astype(float),
            vis=z["vis"].astype(float),
            edges=z["edges"].astype(float),
            world_pts=world_pts,
            bar_xy=bar_xy,
            bar_conf=bar_conf,
            hands=hands,
            calibration=calibration,
        )


def ensure_model(name: str, cache_dir: Path) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"pose_landmarker_{name}.task"
    if not path.exists():
        log.info("Đang tải mô hình MediaPipe '%s' (chỉ lần đầu)...", name)
        urllib.request.urlretrieve(MODEL_URLS[name], path)
    return str(path)


def ensure_hand_model(cache_dir: Path) -> str | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "hand_landmarker.task"
    if not path.exists():
        try:
            log.info("Đang tải mô hình HandLandmarker 21 khớp (chỉ lần đầu)...")
            urllib.request.urlretrieve(HAND_MODEL_URL, path)
        except Exception as e:  # noqa: BLE001
            log.warning("Không tải được HandLandmarker (%s). Dùng 4 điểm bàn tay mặc định của Pose.", e)
            return None
    return str(path)


def compute_grip_metrics(p: np.ndarray, hands_21: np.ndarray | None = None) -> dict[str, Any]:
    """Tính độ nắm chặt (grip_closure) và góc gập/ngửa cổ tay (wrist_ext_deg) từ 21 khớp tay hoặc 4 điểm Pose."""
    closures, exts = [], []
    for side in (0, 1):
        w_idx, e_idx, idx_kn, pnk_kn = (15, 13, 19, 17) if side == 0 else (16, 14, 20, 18)
        h21 = hands_21[side] if (hands_21 is not None and not np.isnan(hands_21[side, 0, 0])) else None
        if h21 is not None:
            wrist = h21[0]
            palm_c = (h21[0] + h21[5] + h21[9] + h21[13] + h21[17]) / 5.0
            palm_sz = float(np.linalg.norm(h21[9] - h21[0])) + 1e-6
            tips = h21[[4, 8, 12, 16, 20]]
            tip_dist = float(np.mean(np.linalg.norm(tips - palm_c, axis=1)))
            closures.append(tip_dist / palm_sz)
            hand_dir = h21[9] - h21[0]
        elif not np.isnan(p[w_idx, 0]) and not np.isnan(p[idx_kn, 0]):
            wrist = p[w_idx]
            palm_sz = float(np.linalg.norm(p[idx_kn] - wrist)) + 1e-6
            if not np.isnan(p[pnk_kn, 0]):
                hand_dir = 0.5 * (p[idx_kn] + p[pnk_kn]) - wrist
            else:
                hand_dir = p[idx_kn] - wrist
        else:
            continue
        if not np.isnan(p[e_idx, 0]):
            forearm = wrist - p[e_idx]
            nf, nh = float(np.linalg.norm(forearm)), float(np.linalg.norm(hand_dir))
            if nf > 1e-3 and nh > 1e-3:
                cosv = float(np.dot(forearm, hand_dir) / (nf * nh))
                exts.append(float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0)))))
    closure = float(np.mean(closures)) if closures else None
    wrist_ext = float(np.mean(exts)) if exts else None
    label = "—"
    if closure is not None:
        label = "Nắm chắc" if closure <= 0.95 else ("Nắm vừa" if closure <= 1.18 else "Tay mở")
    elif wrist_ext is not None:
        label = "Cổ tay thẳng" if wrist_ext <= 22.0 else "Cổ tay gập"
    return {"closure": closure, "wrist_ext_deg": wrist_ext, "label": label}


def back_edges(mask: np.ndarray, p: np.ndarray) -> np.ndarray:
    H, W = mask.shape
    sh, hp = (p[11] + p[12]) / 2, (p[23] + p[24]) / 2
    L = np.linalg.norm(hp - sh)
    out = np.full((3, 2), np.nan)
    x0, x1 = int(max(0, hp[0] - 0.7 * L)), int(min(W, hp[0] + 0.7 * L))
    for i, f in enumerate(EDGE_ROWS):
        y = int(round(sh[1] + f * (hp[1] - sh[1])))
        if 0 <= y < H and x1 > x0:
            xs = np.flatnonzero(mask[y, x0:x1] > 0.5)
            if xs.size > 3:
                out[i] = (x0 + xs.min(), x0 + xs.max())
    return out


class Kalman2D:
    """Bộ lọc Kalman vận tốc không đổi 2D (thuần NumPy) để làm mượt quỹ đạo thanh tạ."""

    def __init__(self, process_var: float = 250.0, meas_var: float = 16.0):
        self.x: np.ndarray | None = None  # [px, py, vx, vy]
        self.P = np.eye(4, dtype=float) * 100.0
        self.process_var = process_var
        self.base_meas_var = meas_var

    def predict(self, dt: float) -> np.ndarray | None:
        if self.x is None:
            return None
        dt = max(1e-3, min(dt, 0.25))
        F = np.array([[1, 0, dt, 0],
                      [0, 1, 0, dt],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]], dtype=float)
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4
        q = self.process_var
        Q = q * np.array([
            [dt4 / 4, 0, dt3 / 2, 0],
            [0, dt4 / 4, 0, dt3 / 2],
            [dt3 / 2, 0, dt2, 0],
            [0, dt3 / 2, 0, dt2],
        ], dtype=float)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x[:2].copy()

    def update(self, z: np.ndarray, conf: float = 1.0) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        if self.x is None:
            self.x = np.array([z[0], z[1], 0.0, 0.0], dtype=float)
            return z.copy()
        H = np.array([[1, 0, 0, 0],
                      [0, 1, 0, 0]], dtype=float)
        r_scale = 1.0 / max(0.05, conf ** 2)
        R = np.eye(2, dtype=float) * (self.base_meas_var * r_scale)
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P
        return self.x[:2].copy()


class BarbellTracker:
    """Theo dõi vị trí đầu thanh tạ / đĩa tạ trong khung hình quanh bàn tay người tập."""

    def __init__(self):
        self.kf = Kalman2D()
        self.prev_gray: np.ndarray | None = None
        self.lk_pts: np.ndarray | None = None
        self.plate_radii: list[float] = []
        self.last_radius: float | None = None

    @staticmethod
    def _hand_anchor(p: np.ndarray, v: np.ndarray) -> tuple[np.ndarray | None, float]:
        left_ok = v[15] > 0.35 and not np.isnan(p[15, 0])
        right_ok = v[16] > 0.35 and not np.isnan(p[16, 0])
        if not left_ok and not right_ok:
            return None, 120.0
        # Nếu thấy một bên rõ hơn (quay ngang), bám theo bàn tay đó; nếu thấy cả hai rõ (góc chéo), lấy trung điểm hoặc tay rõ nhất
        if left_ok and right_ok:
            if abs(v[15] - v[16]) > 0.15:
                idx = 15 if v[15] > v[16] else 16
                kn, pk = (19, 17) if idx == 15 else (20, 18)
                if v[kn] > 0.3 and not np.isnan(p[kn, 0]) and not np.isnan(p[pk, 0]):
                    anchor = 0.55 * p[idx] + 0.25 * p[kn] + 0.20 * p[pk]
                else:
                    anchor = p[idx]
            else:
                anchor = 0.5 * (p[15] + p[16])
        else:
            idx = 15 if left_ok else 16
            kn, pk = (19, 17) if idx == 15 else (20, 18)
            if v[kn] > 0.3 and not np.isnan(p[kn, 0]) and not np.isnan(p[pk, 0]):
                anchor = 0.55 * p[idx] + 0.25 * p[kn] + 0.20 * p[pk]
            else:
                anchor = p[idx]
        sh, hp = (p[11] + p[12]) / 2, (p[23] + p[24]) / 2
        torso = float(np.linalg.norm(hp - sh)) if not (np.isnan(sh[0]) or np.isnan(hp[0])) else 160.0
        return anchor, max(60.0, torso)

    def step(self, frame_bgr: np.ndarray, p: np.ndarray, v: np.ndarray, dt: float) -> tuple[np.ndarray, float, float | None]:
        """Trả về (bar_xy, confidence, detected_plate_radius_px)."""
        import cv2

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        pred = self.kf.predict(dt)
        anchor, torso = self._hand_anchor(p, v)
        center_hint = anchor if anchor is not None else pred
        if center_hint is None:
            self.prev_gray = gray
            return np.array([np.nan, np.nan]), 0.0, None

        # 1) Thử tìm đĩa tạ hình tròn trong vùng quanh bàn tay (HoughCircles)
        win = int(max(60, min(220, 0.95 * torso)))
        x0, x1 = max(0, int(center_hint[0] - win)), min(W, int(center_hint[0] + win))
        y0, y1 = max(0, int(center_hint[1] - win)), min(H, int(center_hint[1] + win))
        plate_xy, plate_r = None, None
        if x1 - x0 > 40 and y1 - y0 > 40:
            roi = cv2.GaussianBlur(gray[y0:y1, x0:x1], (7, 7), 1.5)
            r_min = int(max(12, 0.14 * torso))
            r_max = int(max(r_min + 8, min(win - 4, 0.65 * torso)))
            circles = cv2.HoughCircles(
                roi, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(20, r_min),
                param1=90, param2=32, minRadius=r_min, maxRadius=r_max,
            )
            if circles is not None:
                cands = circles[0]
                best_score, best = 1e9, None
                ref_r = float(np.median(self.plate_radii[-15:])) if self.plate_radii else None
                for cx, cy, cr in cands:
                    gx, gy = x0 + float(cx), y0 + float(cy)
                    dist = float(np.hypot(gx - center_hint[0], gy - center_hint[1]))
                    jump_ok = True if pred is None else float(np.hypot(gx - pred[0], gy - pred[1])) < 0.55 * torso
                    r_pen = abs(float(cr) - ref_r) * 1.8 if ref_r else 0.0
                    # Loại bỏ đĩa tạ nền có bán kính lệch quá lớn (>35%) so với đĩa đã khóa
                    if ref_r and abs(float(cr) - ref_r) > 0.35 * ref_r:
                        continue
                    score = dist + r_pen
                    if dist < 0.65 * torso and jump_ok and score < best_score:
                        best_score = score
                        best = (np.array([gx, gy]), float(cr))
                if best is not None:
                    plate_xy, plate_r = best
                    self.plate_radii.append(plate_r)
                    self.last_radius = plate_r
                    self.lk_pts = np.array([[[plate_xy[0], plate_xy[1]]]], dtype=np.float32)
                    xy = self.kf.update(plate_xy, conf=0.95)
                    self.prev_gray = gray
                    return xy, 0.95, plate_r

        # 2) Nếu không thấy hình tròn đĩa tạ (góc chéo/mờ chuyển động), dùng Optical Flow từ khung trước
        if self.prev_gray is not None and self.lk_pts is not None:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.lk_pts, None, winSize=(21, 21), maxLevel=2)
            if st is not None and st[0, 0] == 1:
                pt = nxt[0, 0].astype(float)
                if anchor is None or np.linalg.norm(pt - anchor) < 0.65 * torso:
                    self.lk_pts = nxt
                    xy = self.kf.update(pt, conf=0.65)
                    self.prev_gray = gray
                    return xy, 0.65, None

        # 3) Fallback mềm về vị trí cổ tay/bàn tay qua Kalman
        self.prev_gray = gray
        if anchor is not None:
            self.lk_pts = np.array([[[anchor[0], anchor[1]]]], dtype=np.float32)
            xy = self.kf.update(anchor, conf=0.35)
            return xy, 0.35, None
        return pred, 0.15, None


def extract(
    source: str,
    model_name: str,
    cache_dir: Path,
    use_mask: bool = True,
    show: bool = False,
    max_seconds: float = 0.0,
    track_barbell: bool = True,
    plate_diameter_mm: float = 450.0,
    use_3d: bool = True,
    track_hands: bool = True,
    progress_cb: Callable[[float], None] | None = None,
) -> PoseSequence:
    """source: chỉ số webcam ('0') hoặc đường dẫn video. Webcam: bấm 'q' để kết thúc set."""
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError:
        sys.exit("Thiếu thư viện thị giác. Cài: pip install mediapipe opencv-python")

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=ensure_model(model_name, cache_dir)),
        running_mode=vision.RunningMode.VIDEO,
        output_segmentation_masks=use_mask,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    hand_landmarker = None
    if track_hands:
        hpath = ensure_hand_model(cache_dir)
        if hpath:
            hand_landmarker = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=hpath),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.45,
                    min_hand_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
            )

    src = int(source) if str(source).isdigit() else source
    live = isinstance(src, int)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Không mở được nguồn video: {source}")
    file_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if not live else 0
    show = show or live
    if live:
        print("Đang quay. Đặt camera ổn định (hỗ trợ 3D góc nghiêng hoặc góc ngang 90°). Bấm 'q' để kết thúc.")

    tracker = BarbellTracker() if track_barbell else None
    T, PTS, VIS, EDG, WPTS, BXY, BCONF, HANDS = [], [], [], [], [], [], [], []
    t0, last_ts, prev_t, i = time.perf_counter(), -1, 0.0, 0
    frame_size: list[int] = [0, 0]

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if w > 960:
            frame = cv2.resize(frame, (960, int(h * 960 / w)))
            h, w = frame.shape[:2]
        frame_size = [int(w), int(h)]
        t = (time.perf_counter() - t0) if live else i / file_fps
        if max_seconds and t > max_seconds:
            break
        dt = (t - prev_t) if i > 0 else (1.0 / file_fps)
        prev_t = t
        ts = max(int(t * 1000), last_ts + 1)
        last_ts = ts

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = landmarker.detect_for_video(mp_img, ts)
        if res.pose_landmarks:
            lms = res.pose_landmarks[0]
            p = np.array([[l.x * w, l.y * h] for l in lms], dtype=float)
            v = np.array([l.visibility for l in lms], dtype=float)
            e = back_edges(res.segmentation_masks[0].numpy_view(), p) if res.segmentation_masks \
                else np.full((3, 2), np.nan)
            if use_3d and getattr(res, "pose_world_landmarks", None):
                wlms = res.pose_world_landmarks[0]
                wp = np.array([[l.x, l.y, l.z] for l in wlms], dtype=float)
            else:
                wp = np.full((33, 3), np.nan)
        else:
            p = np.full((33, 2), np.nan)
            v = np.zeros(33)
            e = np.full((3, 2), np.nan)
            wp = np.full((33, 3), np.nan)

        h21 = np.full((2, 21, 2), np.nan)
        if hand_landmarker is not None:
            hres = hand_landmarker.detect_for_video(mp_img, ts)
            if hres.hand_landmarks:
                for hi, hlms in enumerate(hres.hand_landmarks[:2]):
                    side_idx = hi
                    if hres.handedness and hi < len(hres.handedness) and hres.handedness[hi]:
                        cat = hres.handedness[hi][0].category_name.lower()
                        side_idx = 0 if "left" in cat else 1
                    h21[side_idx] = np.array([[l.x * w, l.y * h] for l in hlms], dtype=float)

        if tracker is not None:
            bxy, bconf, br = tracker.step(frame, p, v, dt)
        else:
            bxy, bconf, br = np.array([np.nan, np.nan]), 0.0, None

        if show:
            from .overlay import render_live_frame
            vis_frame = render_live_frame(
                frame, p, v, bxy, bconf, br, BXY, t, has_3d=use_3d, hands=h21 if hand_landmarker else None
            )
            try:
                cv2.imshow("Gym PT AI", vis_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error:
                show = False

        T.append(t)
        PTS.append(p)
        VIS.append(v)
        EDG.append(e)
        WPTS.append(wp)
        BXY.append(bxy)
        BCONF.append(bconf)
        HANDS.append(h21)
        i += 1
        if progress_cb is not None and total_frames > 0 and (i % 5 == 0 or i == total_frames):
            progress_cb(min(95.0, 100.0 * i / total_frames))

    cap.release()
    if hand_landmarker is not None:
        try:
            hand_landmarker.close()
        except Exception:
            pass
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass
    if len(T) < 20:
        sys.exit("Quá ít khung hình để phân tích.")

    plate_px = float(np.median(tracker.plate_radii) * 2.0) if (tracker and len(tracker.plate_radii) >= 5) else None
    has_hands = bool(hand_landmarker is not None and not np.all(np.isnan(HANDS)))
    calib = {
        "frame_size": frame_size,
        "model_name": model_name,
        "plate_diameter_mm": float(plate_diameter_mm),
        "plate_diameter_px": plate_px,
        "px_per_cm_plate": float(plate_px / (plate_diameter_mm / 10.0)) if plate_px else None,
        "bar_tracking_rate": float(np.mean(np.array(BCONF) >= 0.6)) if BCONF else 0.0,
        "has_world_3d": bool(use_3d and not np.all(np.isnan(WPTS))),
        "has_hands_21": has_hands,
    }
    return PoseSequence(
        t=np.array(T),
        pts=np.array(PTS),
        vis=np.array(VIS),
        edges=np.array(EDG),
        world_pts=np.array(WPTS) if calib["has_world_3d"] else None,
        bar_xy=np.array(BXY) if tracker is not None else None,
        bar_conf=np.array(BCONF) if tracker is not None else None,
        hands=np.array(HANDS) if has_hands else None,
        calibration=calib,
    )
