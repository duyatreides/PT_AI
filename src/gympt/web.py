"""API Server (FastAPI) & Web UI tích hợp cho Gym PT AI."""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import importlib.util
import io
import logging
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from . import __version__
from .apple_health import parse_apple_health_export
from .auth import (
    AuthError,
    confirm_password_reset,
    get_authenticated_user,
    login_user,
    logout_user,
    register_user,
    request_password_reset,
    sanitize_user,
    send_auth_email,
)
from .coach_ai import chat_with_pt
from .config import Settings
from .db import Repository, open_repository
from .exercises import (
    ADMIN_EXERCISE_PRESETS,
    ExerciseSpec,
    delete_custom_exercise,
    get_exercise,
    load_all_exercises,
    save_custom_exercise,
)
from .fusion import benchmark_against_vbt, fuse_imu_with_reps, fuse_multi_camera, parse_imu_csv, parse_vbt_csv
from .kinematics import AnalysisError, _extract_signals
from .ml import TrainingError, label_priority, prioritize_unlabeled, train
from .nutrition import CARDIO_METS, calculate_daily_energy
from .pose import PoseSequence
from .reference import build_reference_spec
from .report import build_report, render_html
from .service import (
    get_auto_train_status,
    process_session,
    reanalyze_all,
    reanalyze_session,
    schedule_auto_train,
    session_telemetry,
)
from .synthetic import make_demo_sequence, simulated_coach

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


class DemoRequest(BaseModel):
    athlete: str = "demo"
    exercise: str = "push_press"
    sessions: int = Field(default=1, ge=1, le=50)
    with_labels: bool = True
    seed: int = 7


class ReanalyzeRequest(BaseModel):
    exercise: str | None = None
    height_cm: float | None = None
    use_3d: bool | None = None


class ReanalyzeAllRequest(BaseModel):
    exercise: str | None = None
    use_3d: bool | None = None


class LabelRequest(BaseModel):
    labeler: str = "coach"
    coach_score: float = Field(ge=0, le=100)
    flags: dict[str, bool] = Field(default_factory=dict)


class TrainRequest(BaseModel):
    exercise: str = "push_press"
    include_demo: bool = False
    force: bool = False


class ProfileRequest(BaseModel):
    full_name: str | None = None
    height_cm: float | None = Field(default=None, ge=80, le=250)
    weight_kg: float | None = Field(default=None, ge=25, le=300)
    body_fat_pct: float | None = Field(default=None, ge=3, le=60)
    age: int | None = Field(default=None, ge=10, le=100)
    sex: str | None = None
    goal: str | None = None
    target_deficit_kcal: float | None = Field(default=None, ge=0, le=1500)


class DailyLogRequest(BaseModel):
    log_date: str | None = None
    steps: int = Field(default=0, ge=0, le=150000)
    cardio_minutes: float = Field(default=0.0, ge=0, le=600)
    cardio_type: str = "brisk_walk"
    calories_in: float | None = Field(default=None, ge=0, le=15000)
    weight_kg: float | None = Field(default=None, ge=25, le=300)
    watch_active_kcal: float | None = Field(default=None, ge=0, le=10000)
    avg_hr: float | None = Field(default=None, ge=30, le=230)
    notes: str | None = None


class BenchmarkRequest(BaseModel):
    csv_text: str
    mode: str = "vbt"   # vbt | imu


class ChatRequest(BaseModel):
    athlete: str = "nguyen"
    message: str
    history: list[dict[str, str]] = Field(default_factory=list)
    api_key: str | None = None
    date: str | None = None


class ReferenceSessionsRequest(BaseModel):
    code: str
    name: str
    description: str = ""
    session_ids: list[int] = Field(..., min_length=1)
    signal: str | None = None
    mode: str | None = None
    append: bool = False
    use_3d: bool = True


class AdminCreateExerciseRequest(BaseModel):
    spec: dict[str, Any]
    generate_reference: bool = True
    seed_sessions: int = Field(default=0, ge=0, le=30)
    with_labels: bool = True
    auto_train_model: bool = False
    seed: int = 19


class SessionContextRequest(BaseModel):
    load_kg: float | None = Field(default=None, ge=0, le=600)
    rpe: float | None = Field(default=None, ge=1, le=10)
    rest_sec: int | None = Field(default=None, ge=0, le=900)
    session_goal: str | None = None
    sleep_hours: float | None = Field(default=None, ge=0, le=24)
    energy_level: int | None = Field(default=None, ge=1, le=5)
    pain_area: str | None = None
    body_weight_kg: float | None = Field(default=None, ge=25, le=300)
    notes: str | None = None


class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str
    full_name: str | None = None
    height_cm: float | None = Field(default=None, ge=80, le=250)
    weight_kg: float | None = Field(default=None, ge=25, le=300)
    age: int | None = Field(default=None, ge=10, le=100)
    sex: str | None = None
    goal: str = "cut"


class LoginRequest(BaseModel):
    identifier: str
    password: str


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    email: str
    reset_code: str
    new_password: str


class AdminUserStatusRequest(BaseModel):
    action: str  # approve | reject | suspend | activate | release_session
    admin_name: str = "admin"


def _clean_workout_context(
    load_kg: float | None = None,
    rpe: float | None = None,
    rest_sec: int | None = None,
    session_goal: str | None = None,
    sleep_hours: float | None = None,
    energy_level: int | None = None,
    pain_area: str | None = None,
    body_weight_kg: float | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if load_kg is not None:
        out["load_kg"] = float(load_kg)
    if rpe is not None:
        out["rpe"] = float(rpe)
    if rest_sec is not None:
        out["rest_sec"] = int(rest_sec)
    if session_goal:
        out["session_goal"] = session_goal.strip()
    if sleep_hours is not None:
        out["sleep_hours"] = float(sleep_hours)
    if energy_level is not None:
        out["energy_level"] = int(energy_level)
    if pain_area is not None:
        out["pain_area"] = pain_area.strip()
    if body_weight_kg is not None:
        out["body_weight_kg"] = float(body_weight_kg)
    if notes is not None:
        out["notes"] = notes.strip()
    return out


def create_app(settings: Settings | None = None) -> FastAPI:
    st = settings or Settings.from_env()
    lock = threading.RLock()
    repo_holder: dict[str, Repository] = {}
    job_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gympt-videojob")
    jobs: dict[str, dict[str, Any]] = {}

    def get_repo() -> Repository:
        if "repo" not in repo_holder:
            r = open_repository(st)
            r.init_schema()
            repo_holder["repo"] = r
        return repo_holder["repo"]

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        with lock:
            get_repo()
        try:
            yield
        finally:
            job_pool.shutdown(wait=False)
            with lock:
                r = repo_holder.pop("repo", None)
                if r is not None:
                    r.close()

    app = FastAPI(
        title="Gym PT AI API",
        version=__version__,
        description="API phân tích kỹ thuật tập gym (3D MediaPipe + theo dõi thanh tạ), quản lý bài tập, re-analyze BLOB và huấn luyện ML.",
        lifespan=lifespan,
    )

    def _require_admin(request: Request) -> None:
        if st.admin_token:
            tok = request.headers.get("X-Admin-Token") or request.query_params.get("token") or ""
            if tok != st.admin_token:
                raise HTTPException(status_code=401, detail="Sai hoặc thiếu Admin Token (X-Admin-Token).")

    def _extract_user_token(request: Request) -> str | None:
        tok = request.headers.get("X-User-Token") or request.query_params.get("user_token")
        if not tok:
            auth_h = request.headers.get("Authorization") or ""
            if auth_h.lower().startswith("bearer "):
                tok = auth_h[7:].strip()
        return tok.strip() if tok else None

    def _authorize_athlete(request: Request, target_username: str | None = None) -> dict[str, Any] | None:
        if st.admin_token:
            adm_tok = request.headers.get("X-Admin-Token") or request.query_params.get("token") or ""
            if adm_tok == st.admin_token:
                return None
        tok = _extract_user_token(request)
        if not tok:
            if st.require_user_auth:
                raise HTTPException(status_code=401, detail="Vui lòng đăng nhập tài khoản đã được Admin duyệt.")
            return None
        with lock:
            user = get_authenticated_user(get_repo(), tok)
        if not user:
            raise HTTPException(status_code=401, detail="Phiên đăng nhập hết hạn hoặc đã bị đăng xuất ở nơi khác.")
        if target_username and user["username"] != target_username.strip().lower():
            raise HTTPException(status_code=403, detail="Bạn chỉ được phép xem và thao tác dữ liệu của chính tài khoản mình.")
        return user

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>Gym PT AI</h1><p>Thiếu file giao diện static/index.html</p>", status_code=500)
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/admin", response_class=HTMLResponse)
    def admin_page() -> HTMLResponse:
        html_path = STATIC_DIR / "admin.html"
        if not html_path.exists():
            return HTMLResponse("<h1>Gym PT AI Admin</h1><p>Thiếu file static/admin.html</p>", status_code=500)
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        with lock:
            r = get_repo()
            return {
                "status": "ok",
                "version": __version__,
                "backend": r.dialect,
                "gemini_configured": bool(st.gemini_api_key),
                "admin_protected": bool(st.admin_token),
                "require_user_auth": bool(st.require_user_auth),
                "smtp_configured": bool(st.smtp_host and st.smtp_user),
            }

    # ----- AUTH: ĐĂNG KÝ QUA EMAIL / DUYỆT / ĐĂNG NHẬP 1 NGƯỜI / RESET PASS -----
    @app.post("/api/auth/register")
    def auth_register(req: RegisterRequest) -> dict[str, Any]:
        with lock:
            try:
                return register_user(
                    get_repo(), st,
                    username=req.username, email=req.email, password=req.password,
                    full_name=req.full_name, height_cm=req.height_cm, weight_kg=req.weight_kg,
                    age=req.age, sex=req.sex, goal=req.goal,
                )
            except AuthError as e:
                raise HTTPException(status_code=e.status_code, detail=str(e))

    @app.post("/api/auth/login")
    def auth_login(req: LoginRequest) -> dict[str, Any]:
        with lock:
            try:
                return login_user(get_repo(), req.identifier, req.password)
            except AuthError as e:
                raise HTTPException(status_code=e.status_code, detail=str(e))

    @app.get("/api/auth/me")
    def auth_me(request: Request) -> dict[str, Any]:
        tok = _extract_user_token(request)
        with lock:
            user = get_authenticated_user(get_repo(), tok)
        if not user:
            raise HTTPException(status_code=401, detail="Chưa đăng nhập hoặc phiên đã kết thúc.")
        return {"user": sanitize_user(user)}

    @app.post("/api/auth/logout")
    def auth_logout(request: Request) -> dict[str, Any]:
        tok = _extract_user_token(request)
        with lock:
            ok = logout_user(get_repo(), tok)
        return {"logged_out": ok}

    @app.post("/api/auth/forgot-password")
    def auth_forgot_password(req: ForgotPasswordRequest) -> dict[str, Any]:
        with lock:
            try:
                return request_password_reset(get_repo(), st, req.email)
            except AuthError as e:
                raise HTTPException(status_code=e.status_code, detail=str(e))

    @app.post("/api/auth/reset-password")
    def auth_reset_password(req: ResetPasswordRequest) -> dict[str, Any]:
        with lock:
            try:
                return confirm_password_reset(get_repo(), req.email, req.reset_code, req.new_password)
            except AuthError as e:
                raise HTTPException(status_code=e.status_code, detail=str(e))

    @app.get("/api/stats")
    def stats() -> dict[str, Any]:
        with lock:
            return get_repo().stats()

    @app.get("/api/exercises")
    def list_exercises() -> list[dict[str, Any]]:
        with lock:
            reg = load_all_exercises(st, get_repo())
            return [spec.to_dict() for spec in reg.values()]

    @app.post("/api/exercises")
    def upsert_exercise(spec: dict[str, Any], request: Request) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            try:
                saved = save_custom_exercise(spec, st, get_repo())
                return saved.to_dict()
            except (KeyError, ValueError, TypeError) as e:
                raise HTTPException(status_code=400, detail=str(e))

    @app.delete("/api/exercises/{code}")
    def remove_exercise(code: str, request: Request) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            try:
                ok = delete_custom_exercise(code, st, get_repo())
                if not ok:
                    raise HTTPException(status_code=404, detail=f"Không tìm thấy bài tập tự tạo '{code}'")
                return {"deleted": code}
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/exercises/from-reference-raw")
    async def create_exercise_from_reference_raw(
        request: Request,
        code: str = Query(...),
        name: str = Query(...),
        description: str = Query(""),
        filename: str = Query("reference.mp4"),
        height: float = Query(170.0, ge=100, le=240),
        signal: str | None = Query(None),
        mode: str | None = Query(None),
        model: str | None = Query(None),
        use_3d: bool = Query(True),
        append: bool = Query(False),
    ) -> dict[str, Any]:
        _require_admin(request)
        raw = await request.body()
        if not raw:
            raise HTTPException(status_code=400, detail="Video mẫu rỗng.")
        from .pose import extract

        suffix = Path(filename or "reference.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(raw)
        try:
            seq = extract(
                str(tmp_path),
                model or st.pose_model,
                st.cache_dir,
                use_mask=False,
                show=False,
                track_barbell=True,
                use_3d=use_3d,
                track_hands=False,
            )
            ctx = _extract_signals(seq, height_cm=float(height), use_3d=use_3d)
            with lock:
                r = get_repo()
                existing = None
                if append:
                    try:
                        existing = get_exercise(code, st, r)
                    except KeyError:
                        existing = None
                spec, summary = build_reference_spec(
                    [ctx],
                    code=code,
                    name=name,
                    description=description,
                    signal_override=signal or None,
                    mode_override=mode or None,
                    existing_spec=existing,
                )
                saved = save_custom_exercise(spec.to_dict(), st, r)
                return {"spec": saved.to_dict(), "summary": summary}
        except (AnalysisError, ValueError, KeyError) as e:
            raise HTTPException(status_code=422, detail=str(e))
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/api/exercises/from-sessions")
    def create_exercise_from_sessions(body: ReferenceSessionsRequest, request: Request) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            r = get_repo()
            ctxs: list[dict[str, Any]] = []
            for sid in body.session_ids:
                cur = r.load_session(sid)
                blob = r.get_pose(sid)
                if not cur or not blob:
                    raise HTTPException(status_code=404, detail=f"Buổi #{sid} không tồn tại hoặc thiếu SESSION_POSE BLOB.")
                seq = PoseSequence.from_bytes(blob)
                height = float((cur.get("session") or {}).get("height_cm") or 170.0)
                ctxs.append(_extract_signals(seq, height_cm=height, use_3d=body.use_3d))
            existing = None
            if body.append:
                try:
                    existing = get_exercise(body.code, st, r)
                except KeyError:
                    existing = None
            try:
                spec, summary = build_reference_spec(
                    ctxs,
                    code=body.code,
                    name=body.name,
                    description=body.description,
                    signal_override=body.signal or None,
                    mode_override=body.mode or None,
                    existing_spec=existing,
                )
                saved = save_custom_exercise(spec.to_dict(), st, r)
                return {"spec": saved.to_dict(), "summary": summary}
            except (AnalysisError, ValueError, KeyError) as e:
                raise HTTPException(status_code=422, detail=str(e))

    @app.get("/api/sessions")
    def sessions(
        request: Request,
        athlete: str | None = None,
        exercise: str | None = None,
        q: str | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        u = _authorize_athlete(request, athlete)
        eff_athlete = u["username"] if u else athlete
        with lock:
            return get_repo().list_sessions(username=eff_athlete, limit=limit, exercise_code=exercise, query=q)

    @app.patch("/api/sessions/{session_id}/context")
    def update_session_ctx(session_id: int, req: SessionContextRequest, request: Request) -> dict[str, Any]:
        with lock:
            r = get_repo()
            cur = r.load_session(session_id)
            if not cur:
                raise HTTPException(status_code=404, detail=f"Không tìm thấy buổi tập #{session_id}")
            _authorize_athlete(request, cur["session"]["username"])
            ctx = req.model_dump()
            r.update_session_context(session_id, ctx)
            view = r.load_session(session_id)
            assert view is not None
            rep = build_report(view, st, r)
            return {**view, "report": rep}

    @app.get("/api/sessions/{session_id}")
    def session_detail(session_id: int, request: Request) -> dict[str, Any]:
        with lock:
            r = get_repo()
            view = r.load_session(session_id)
            if not view:
                raise HTTPException(status_code=404, detail=f"Không tìm thấy buổi tập #{session_id}")
            _authorize_athlete(request, view["session"]["username"])
            rep = build_report(view, st, r)
            ex_code = view["session"].get("exercise_code", "push_press")
            try:
                spec = get_exercise(ex_code, st, r).to_dict()
            except KeyError:
                spec = None
            has_pose = r.get_pose(session_id) is not None
            reps_enriched = [{**rep_row, "label_priority": label_priority(rep_row)} for rep_row in view["reps"]]
            return {
                "session": view["session"],
                "reps": reps_enriched,
                "previous": view["previous"],
                "report": rep,
                "exercise_spec": spec,
                "has_pose": has_pose,
            }

    @app.get("/api/sessions/{session_id}/telemetry")
    def get_telemetry(session_id: int) -> dict[str, Any]:
        with lock:
            r = get_repo()
            try:
                tel = session_telemetry(r, st, session_id)
            except AnalysisError as e:
                raise HTTPException(status_code=422, detail=str(e))
            if tel is None:
                raise HTTPException(status_code=404, detail="Không có SESSION_POSE BLOB cho buổi tập này.")
            return tel

    @app.get("/api/sessions/{session_id}/report.html", response_class=HTMLResponse)
    def download_report_html(session_id: int) -> HTMLResponse:
        with lock:
            r = get_repo()
            view = r.load_session(session_id)
            if not view:
                raise HTTPException(status_code=404, detail=f"Không tìm thấy buổi tập #{session_id}")
            rep = build_report(view, st, r)
            html_doc = render_html(rep)
            return HTMLResponse(
                content=html_doc,
                headers={"Content-Disposition": f'attachment; filename="bao_cao_buoi_{session_id}.html"'},
            )

    @app.websocket("/ws/pose-preview")
    async def ws_pose_preview(ws: WebSocket) -> None:
        """Nhận frame JPEG từ webcam trình duyệt, trả về 33 khớp chuẩn hóa, góc live & vị trí thanh tạ."""
        await ws.accept()
        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            from .pose import BarbellTracker, compute_grip_metrics, ensure_hand_model, ensure_model
        except ImportError as e:
            await ws.send_json({"error": f"Thiếu thư viện thị giác: {e}"})
            await ws.close()
            return

        model_name = ws.query_params.get("model") or st.pose_model or "lite"
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model(model_name, st.cache_dir)),
            running_mode=vision.RunningMode.IMAGE,
            output_segmentation_masks=False,
            min_pose_detection_confidence=0.45,
            min_pose_presence_confidence=0.45,
        )
        landmarker = vision.PoseLandmarker.create_from_options(options)
        hand_landmarker = None
        if st.track_hands:
            hp = ensure_hand_model(st.cache_dir)
            if hp:
                hand_landmarker = vision.HandLandmarker.create_from_options(
                    vision.HandLandmarkerOptions(
                        base_options=mp_python.BaseOptions(model_asset_path=hp),
                        running_mode=vision.RunningMode.IMAGE,
                        num_hands=2,
                        min_hand_detection_confidence=0.45,
                        min_hand_presence_confidence=0.45,
                    )
                )
        tracker = BarbellTracker()
        prev_t = time.perf_counter()

        def _ang3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float | None:
            ba, bc = a - b, c - b
            na, nc = float(np.linalg.norm(ba)), float(np.linalg.norm(bc))
            if na < 1e-6 or nc < 1e-6:
                return None
            return round(float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / (na * nc), -1.0, 1.0)))), 1)

        try:
            while True:
                data = await ws.receive_bytes()
                arr = np.frombuffer(data, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                h, w = frame.shape[:2]
                now = time.perf_counter()
                dt = max(0.01, now - prev_t)
                prev_t = now

                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                res = landmarker.detect(mp_img)
                if not res.pose_landmarks:
                    await ws.send_json({"detected": False})
                    continue

                lms = res.pose_landmarks[0]
                p = np.array([[l.x * w, l.y * h] for l in lms], dtype=float)
                v = np.array([l.visibility for l in lms], dtype=float)
                bxy, bconf, br = tracker.step(frame, p, v, dt)

                h21_px = np.full((2, 21, 2), np.nan)
                hands_norm: list[list[list[float]] | None] = [None, None]
                if hand_landmarker is not None:
                    hres = hand_landmarker.detect(mp_img)
                    if hres.hand_landmarks:
                        for hi, hlms in enumerate(hres.hand_landmarks[:2]):
                            s_idx = hi
                            if hres.handedness and hi < len(hres.handedness) and hres.handedness[hi]:
                                s_idx = 0 if "left" in hres.handedness[hi][0].category_name.lower() else 1
                            h21_px[s_idx] = np.array([[l.x * w, l.y * h] for l in hlms], dtype=float)
                            hands_norm[s_idx] = [[round(float(l.x), 4), round(float(l.y), 4)] for l in hlms]

                grip = compute_grip_metrics(p, h21_px if hand_landmarker is not None else None)

                # Chọn bên rõ hơn để tính góc live (ưu tiên 3D world landmarks nếu có)
                left_vis = float(np.mean(v[[11, 13, 15, 23, 25, 27]]))
                right_vis = float(np.mean(v[[12, 14, 16, 24, 26, 28]]))
                s_off = 0 if left_vis >= right_vis else 1
                if getattr(res, "pose_world_landmarks", None):
                    wl = res.pose_world_landmarks[0]
                    wp = np.array([[l.x, l.y, l.z] for l in wl], dtype=float)
                else:
                    wp = p
                knee_a = _ang3(wp[23 + s_off], wp[25 + s_off], wp[27 + s_off])
                hip_a = _ang3(wp[11 + s_off], wp[23 + s_off], wp[25 + s_off])
                elbow_a = _ang3(wp[11 + s_off], wp[13 + s_off], wp[15 + s_off])

                await ws.send_json({
                    "detected": True,
                    "side": "L" if s_off == 0 else "R",
                    "pts": [[round(float(l.x), 4), round(float(l.y), 4), round(float(l.visibility), 2)] for l in lms],
                    "hands": hands_norm,
                    "grip": grip,
                    "bar": (
                        [round(float(bxy[0] / w), 4), round(float(bxy[1] / h), 4),
                         round(float(bconf), 2), round(float((br or 10) / w), 4)]
                        if not np.isnan(bxy[0]) else None
                    ),
                    "angles": {"knee": knee_a, "hip": hip_a, "elbow": elbow_a},
                })
        except WebSocketDisconnect:
            pass
        finally:
            for lm in (landmarker, hand_landmarker):
                if lm is not None:
                    try:
                        lm.close()
                    except Exception:
                        pass

    def _run_video_analysis(
        raw_bytes: bytes,
        filename: str,
        athlete: str,
        name: str | None,
        height: float | None,
        exercise: str,
        model: str | None,
        use_3d: bool,
        track_barbell: bool,
        plate_mm: float,
        use_mask: bool,
        notes: str | None,
        progress_cb=None,
        workout_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from .pose import extract

        suffix = Path(filename or "upload.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(raw_bytes)
        try:
            seq = extract(
                str(tmp_path),
                model or st.pose_model,
                st.cache_dir,
                use_mask=use_mask,
                show=False,
                track_barbell=track_barbell,
                plate_diameter_mm=plate_mm,
                use_3d=use_3d,
                track_hands=st.track_hands,
                progress_cb=progress_cb,
            )
            with lock:
                r = get_repo()
                view = process_session(
                    r, st, seq, athlete_username=athlete, athlete_name=name, height_cm=height,
                    source_type="upload", source_ref=filename or "upload.mp4", notes=notes,
                    exercise=exercise, use_3d=use_3d, auto_train=st.auto_train,
                    workout_context=workout_context,
                )
                rep = build_report(view, st, r)
                return {**view, "report": rep, "auto_train": get_auto_train_status()}
        except (AnalysisError, KeyError) as e:
            raise HTTPException(status_code=422, detail=str(e))
        finally:
            tmp_path.unlink(missing_ok=True)

    def _start_async_job(
        raw_bytes: bytes,
        filename: str,
        athlete: str,
        name: str | None,
        height: float | None,
        exercise: str,
        model: str | None,
        use_3d: bool,
        track_barbell: bool,
        plate_mm: float,
        use_mask: bool,
        notes: str | None,
        workout_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        jid = uuid.uuid4().hex[:12]
        jobs[jid] = {"job_id": jid, "status": "running", "progress": 2.0, "error": None, "result": None}

        def _worker():
            try:
                res = _run_video_analysis(
                    raw_bytes, filename, athlete, name, height, exercise, model,
                    use_3d, track_barbell, plate_mm, use_mask, notes,
                    progress_cb=lambda pct: jobs[jid].update({"progress": round(pct, 1)}),
                    workout_context=workout_context,
                )
                jobs[jid].update({"status": "done", "progress": 100.0, "result": res})
            except HTTPException as e:
                jobs[jid].update({"status": "error", "error": e.detail})
            except Exception as e:  # noqa: BLE001
                jobs[jid].update({"status": "error", "error": str(e)})

        job_pool.submit(_worker)
        return {"job_id": jid, "status": "running"}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình phân tích.")
        return job

    @app.post("/api/analyze-async-raw")
    async def analyze_async_raw(
        request: Request,
        athlete: str = Query(...),
        filename: str = Query("upload.mp4"),
        name: str | None = Query(None),
        height: float | None = Query(None),
        exercise: str = Query("push_press"),
        model: str | None = Query(None),
        use_3d: bool = Query(True),
        track_barbell: bool = Query(True),
        plate_mm: float = Query(450.0),
        use_mask: bool = Query(True),
        notes: str | None = Query(None),
        load_kg: float | None = Query(None),
        rpe: float | None = Query(None),
        rest_sec: int | None = Query(None),
        session_goal: str | None = Query(None),
        sleep_hours: float | None = Query(None),
        energy_level: int | None = Query(None),
        pain_area: str | None = Query(None),
        body_weight_kg: float | None = Query(None),
    ) -> dict[str, Any]:
        _authorize_athlete(request, athlete)
        wc = _clean_workout_context(load_kg, rpe, rest_sec, session_goal, sleep_hours, energy_level, pain_area, body_weight_kg, notes)
        return _start_async_job(
            await request.body(), filename, athlete, name, height, exercise, model,
            use_3d, track_barbell, plate_mm, use_mask, notes, workout_context=wc,
        )

    if importlib.util.find_spec("multipart") is not None:
        @app.post("/api/analyze")
        async def analyze_upload(
            file: UploadFile = File(...),
            athlete: str = Form(...),
            name: str | None = Form(None),
            height: float | None = Form(None),
            exercise: str = Form("push_press"),
            model: str | None = Form(None),
            use_3d: bool = Form(True),
            track_barbell: bool = Form(True),
            plate_mm: float = Form(450.0),
            use_mask: bool = Form(True),
            notes: str | None = Form(None),
        ) -> dict[str, Any]:
            return _run_video_analysis(
                await file.read(), file.filename or "upload.mp4",
                athlete, name, height, exercise, model, use_3d, track_barbell, plate_mm, use_mask, notes,
            )
    else:
        @app.post("/api/analyze")
        async def analyze_upload_missing_multipart() -> dict[str, Any]:
            raise HTTPException(
                status_code=501,
                detail="Thiếu gói 'python-multipart' để upload form. Cài bằng: pip install python-multipart (hoặc dùng /api/analyze-raw).",
            )

    @app.post("/api/analyze-raw")
    async def analyze_raw(
        request: Request,
        athlete: str = Query(...),
        filename: str = Query("upload.mp4"),
        name: str | None = Query(None),
        height: float | None = Query(None),
        exercise: str = Query("push_press"),
        model: str | None = Query(None),
        use_3d: bool = Query(True),
        track_barbell: bool = Query(True),
        plate_mm: float = Query(450.0),
        use_mask: bool = Query(True),
        notes: str | None = Query(None),
        load_kg: float | None = Query(None),
        rpe: float | None = Query(None),
        rest_sec: int | None = Query(None),
        session_goal: str | None = Query(None),
        sleep_hours: float | None = Query(None),
        energy_level: int | None = Query(None),
        pain_area: str | None = Query(None),
        body_weight_kg: float | None = Query(None),
    ) -> dict[str, Any]:
        _authorize_athlete(request, athlete)
        wc = _clean_workout_context(load_kg, rpe, rest_sec, session_goal, sleep_hours, energy_level, pain_area, body_weight_kg, notes)
        return _run_video_analysis(
            await request.body(), filename,
            athlete, name, height, exercise, model, use_3d, track_barbell, plate_mm, use_mask, notes,
            workout_context=wc,
        )

    @app.post("/api/demo")
    def run_demo(req: DemoRequest, request: Request) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            r = get_repo()
            try:
                spec = get_exercise(req.exercise, st, r)
            except KeyError as e:
                raise HTTPException(status_code=400, detail=str(e))
            rng = np.random.default_rng(req.seed)
            created = []
            for i in range(req.sessions):
                seq = make_demo_sequence(req.exercise, rng, spec=spec)
                view = process_session(
                    r, st, seq, req.athlete, f"Demo ({req.exercise})", 175.0,
                    source_type="synthetic", source_ref=f"demo-{req.exercise}-{i}",
                    exercise=req.exercise, is_demo=True,
                )
                if req.with_labels:
                    for rep_row in view["reps"]:
                        sc, fl = simulated_coach(rep_row, rng)
                        r.add_label(rep_row["rep_id"], "simulated-coach", sc, fl)
                created.append({
                    "session_id": view["session"]["session_id"],
                    "n_reps": len(view["reps"]),
                    "avg_score": view["session"]["avg_score"],
                })
            return {"exercise": req.exercise, "created": created}

    @app.get("/api/admin/exercise-presets")
    def admin_exercise_presets(request: Request) -> list[dict[str, Any]]:
        _require_admin(request)
        return [{"code": k, **v} for k, v in ADMIN_EXERCISE_PRESETS.items()]

    @app.post("/api/admin/exercises/create-and-seed")
    def admin_create_and_seed(req: AdminCreateExerciseRequest, request: Request) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            r = get_repo()
            raw_spec = dict(req.spec)
            try:
                temp_spec = ExerciseSpec.from_dict(raw_spec, is_builtin=False)
            except (KeyError, ValueError, TypeError) as e:
                raise HTTPException(status_code=400, detail=f"Đặc tả bài tập chưa hợp lệ: {e}")

            rng = np.random.default_rng(req.seed)
            if req.generate_reference and not temp_spec.reference_template:
                ref_seq = make_demo_sequence(temp_spec.code, rng, spec=temp_spec)
                ctx_ref = _extract_signals(ref_seq, height_cm=170.0, use_3d=st.use_3d)
                ref_built, _ = build_reference_spec(
                    [ctx_ref],
                    code=temp_spec.code,
                    name=temp_spec.name,
                    description=temp_spec.description,
                    signal_override=temp_spec.segmentation.signal,
                    mode_override=temp_spec.segmentation.mode,
                )
                raw_spec["reference_template"] = ref_built.reference_template
                checks = list(raw_spec.get("checks") or [])
                if not any(c.get("key") == "dtw_form_error" for c in checks):
                    dtw_chk = next((c.to_dict() for c in ref_built.checks if c.key == "dtw_form_error"), None)
                    if dtw_chk:
                        checks.append(dtw_chk)
                        raw_spec["checks"] = checks

            try:
                saved = save_custom_exercise(raw_spec, st, r)
            except (KeyError, ValueError, TypeError) as e:
                raise HTTPException(status_code=400, detail=str(e))

            seeded = []
            for i in range(req.seed_sessions):
                seq = make_demo_sequence(saved.code, rng, spec=saved)
                view = process_session(
                    r, st, seq, f"demo_{saved.code}", f"Mẫu ({saved.name})", 172.0,
                    source_type="synthetic", source_ref=f"seed-{saved.code}-{i}",
                    exercise=saved.code, is_demo=True,
                    workout_context={
                        "load_kg": float(round(30 + rng.uniform(0, 35), 1)),
                        "rpe": float(round(rng.uniform(6.5, 9.0), 1)),
                        "session_goal": "technique",
                        "notes": f"Dữ liệu mẫu khởi tạo cho bài {saved.name}",
                    },
                )
                if req.with_labels:
                    for rep_row in view["reps"]:
                        sc, fl = simulated_coach(rep_row, rng)
                        r.add_label(rep_row["rep_id"], "simulated-coach", sc, fl)
                seeded.append({
                    "session_id": view["session"]["session_id"],
                    "n_reps": len(view["reps"]),
                    "avg_score": view["session"]["avg_score"],
                })

            train_res = None
            if req.auto_train_model and req.seed_sessions > 0:
                try:
                    train_res = train(r, st, exercise_code=saved.code, include_demo=True, force=True)
                except TrainingError as e:
                    train_res = {"skipped": str(e)}

            return {"spec": saved.to_dict(), "seeded_sessions": seeded, "train_result": train_res}

    @app.post("/api/sessions/{session_id}/reanalyze")
    def reanalyze_one(session_id: int, req: ReanalyzeRequest) -> dict[str, Any]:
        with lock:
            r = get_repo()
            try:
                view = reanalyze_session(
                    r, st, session_id, exercise=req.exercise, height_cm=req.height_cm, use_3d=req.use_3d
                )
                rep = build_report(view, st, r)
                return {**view, "report": rep}
            except ValueError as e:
                raise HTTPException(status_code=404, detail=str(e))
            except (AnalysisError, KeyError) as e:
                raise HTTPException(status_code=422, detail=str(e))

    @app.post("/api/reanalyze-all")
    def reanalyze_batch(req: ReanalyzeAllRequest, request: Request) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            return reanalyze_all(get_repo(), st, exercise_code=req.exercise, use_3d=req.use_3d)

    @app.post("/api/reps/{rep_id}/label")
    def label_rep(rep_id: int, req: LabelRequest, request: Request) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            r = get_repo()
            r.add_label(rep_id, req.labeler, req.coach_score, req.flags)
            ex_code = r.get_rep_exercise(rep_id)
            scheduled = schedule_auto_train(st, ex_code) if ex_code else False
            return {"rep_id": rep_id, "labeler": req.labeler, "saved": True, "auto_train_scheduled": scheduled}

    @app.get("/api/auto-train")
    def auto_train_status() -> dict[str, Any]:
        return get_auto_train_status()

    @app.get("/api/label-queue")
    def label_queue(labeler: str = "coach_web", limit: int = Query(default=15, ge=1, le=100)) -> list[dict[str, Any]]:
        with lock:
            rows = get_repo().unlabeled_reps(labeler)
            return prioritize_unlabeled(rows, limit=limit)

    @app.get("/api/cardio-types")
    def cardio_types() -> list[dict[str, Any]]:
        return [{"code": k, "label": v[0], "met": v[1]} for k, v in CARDIO_METS.items()]

    @app.get("/api/athletes")
    def athletes_list() -> list[dict[str, Any]]:
        with lock:
            return get_repo().list_athletes(include_demo=False)

    @app.get("/api/athletes/{username}/profile")
    def get_profile(username: str, request: Request) -> dict[str, Any]:
        _authorize_athlete(request, username)
        with lock:
            r = get_repo()
            return r.get_athlete_profile(username) or r.upsert_athlete(username)

    @app.put("/api/athletes/{username}/profile")
    def update_profile(username: str, req: ProfileRequest, request: Request) -> dict[str, Any]:
        _authorize_athlete(request, username)
        with lock:
            return get_repo().upsert_athlete_profile(username, req.model_dump())

    @app.get("/api/athletes/{username}/daily-logs")
    def get_daily_logs(username: str, request: Request, limit: int = Query(default=30, ge=1, le=180)) -> list[dict[str, Any]]:
        _authorize_athlete(request, username)
        with lock:
            return get_repo().list_daily_logs(username, limit=limit)

    @app.post("/api/athletes/{username}/daily-logs")
    def save_daily_log(username: str, req: DailyLogRequest, request: Request) -> dict[str, Any]:
        _authorize_athlete(request, username)
        d_str = req.log_date or dt.date.today().isoformat()
        with lock:
            r = get_repo()
            row = r.upsert_daily_log(username, d_str, req.model_dump())
            prof = r.get_athlete_profile(username) or {"username": username}
            logs = r.list_daily_logs(username, limit=60)
            sess = r.sessions_on_date(username, d_str)
            return {"log": row, "energy": calculate_daily_energy(prof, row, sess, recent_logs=logs)}

    @app.get("/api/athletes/{username}/energy-summary")
    def energy_summary(username: str, request: Request, date: str | None = None) -> dict[str, Any]:
        _authorize_athlete(request, username)
        d_str = date or dt.date.today().isoformat()
        with lock:
            r = get_repo()
            prof = r.get_athlete_profile(username) or r.upsert_athlete(username)
            logs = r.list_daily_logs(username, limit=60)
            row = next((l for l in logs if l["log_date"] == d_str), None)
            sess = r.sessions_on_date(username, d_str)
            return {"date": d_str, "profile": prof, "log": row,
                    "energy": calculate_daily_energy(prof, row, sess, recent_logs=logs)}

    @app.post("/api/athletes/{username}/import-apple-health")
    async def import_apple_health(
        username: str,
        request: Request,
        days: int = Query(default=30, ge=1, le=365),
    ) -> dict[str, Any]:
        raw = await request.body()
        if not raw:
            raise HTTPException(status_code=400, detail="File Apple Health trống.")
        try:
            parsed = parse_apple_health_export(raw, days=days)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Không đọc được Apple Health export: {e}")

        with lock:
            r = get_repo()
            saved_days = []
            for day, row_data in parsed.items():
                r.upsert_daily_log(username, day, row_data)
                saved_days.append(day)
            logs = r.list_daily_logs(username, limit=60)
            prof = r.get_athlete_profile(username) or {"username": username}
            today_str = dt.date.today().isoformat()
            t_row = next((l for l in logs if l["log_date"] == today_str), logs[0] if logs else None)
            t_date = t_row["log_date"] if t_row else today_str
            sess = r.sessions_on_date(username, t_date)
            return {
                "imported_days": len(saved_days),
                "days": saved_days,
                "energy": calculate_daily_energy(prof, t_row, sess, recent_logs=logs),
            }

    @app.post("/api/athletes/{username}/health-sync")
    def health_sync_shortcut(username: str, req: DailyLogRequest) -> dict[str, Any]:
        """Webhook dành cho iPhone Shortcuts / Health Auto Export đồng bộ trực tiếp Bước chân + Watch Active kcal."""
        d_str = req.log_date or dt.date.today().isoformat()
        with lock:
            r = get_repo()
            payload = req.model_dump()
            if not payload.get("notes"):
                payload["notes"] = "Synced from iPhone + Apple Watch"
            row = r.upsert_daily_log(username, d_str, payload)
            prof = r.get_athlete_profile(username) or {"username": username}
            logs = r.list_daily_logs(username, limit=60)
            sess = r.sessions_on_date(username, d_str)
            return {"synced": True, "log_date": d_str, "log": row,
                    "energy": calculate_daily_energy(prof, row, sess, recent_logs=logs)}

    @app.post("/api/sessions/{session_id}/benchmark")
    def benchmark_session(session_id: int, req: BenchmarkRequest) -> dict[str, Any]:
        with lock:
            r = get_repo()
            view = r.load_session(session_id)
            if not view:
                raise HTTPException(status_code=404, detail=f"Không tìm thấy buổi tập #{session_id}")
            try:
                if req.mode == "imu":
                    imu = parse_imu_csv(req.csv_text)
                    res = fuse_imu_with_reps(view["reps"], imu)
                    return {"mode": "imu", "session_id": session_id, **res}
                vbt_rows = parse_vbt_csv(req.csv_text)
                res = benchmark_against_vbt(view["reps"], vbt_rows)
                return {"mode": "vbt", "session_id": session_id, **res}
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/sessions/{session_id}/fuse-camera-raw")
    async def fuse_second_camera(
        session_id: int,
        request: Request,
        filename: str = Query("cam2.mp4"),
        model: str | None = Query(None),
    ) -> dict[str, Any]:
        from .pose import PoseSequence, extract
        from .service import _score_and_finalize

        raw_bytes = await request.body()
        suffix = Path(filename or "cam2.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(raw_bytes)
        try:
            seq_b = extract(
                str(tmp_path), model or st.pose_model, st.cache_dir,
                use_mask=False, show=False, track_barbell=True, use_3d=True, track_hands=False,
            )
            with lock:
                r = get_repo()
                cur = r.load_session(session_id)
                if not cur:
                    raise HTTPException(status_code=404, detail=f"Không tìm thấy buổi tập #{session_id}")
                blob = r.get_pose(session_id)
                if not blob:
                    raise HTTPException(status_code=422, detail="Buổi tập gốc chưa có SESSION_POSE BLOB.")
                seq_a = PoseSequence.from_bytes(blob)
                fused = fuse_multi_camera(seq_a, seq_b)
                s = cur["session"]
                meta, reps, telemetry = _score_and_finalize(
                    r, st, fused, s["exercise_code"], float(s.get("height_cm") or 170.0), use_3d=True
                )
                r.update_reanalyzed_session(session_id, meta, reps)
                with r.tx():
                    r._exec("UPDATE session_pose SET pose_blob = :b WHERE session_id = :sid",
                            {"b": fused.to_bytes(), "sid": session_id}, {"b": "blob"})
                view = r.load_session(session_id)
                assert view is not None
                rep = build_report(view, st, r)
                return {**view, "report": rep, "telemetry": telemetry, "multi_camera": fused.calibration}
        except (AnalysisError, KeyError) as e:
            raise HTTPException(status_code=422, detail=str(e))
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/api/chat")
    def pt_chat(req: ChatRequest, request: Request) -> dict[str, Any]:
        _authorize_athlete(request, req.athlete)
        with lock:
            return chat_with_pt(
                get_repo(), st, username=req.athlete, message=req.message,
                history=req.history, api_key=req.api_key, today=req.date,
            )

    @app.get("/api/athletes/{username}/history")
    def athlete_history(username: str, request: Request, exercise: str | None = None) -> list[dict[str, Any]]:
        _authorize_athlete(request, username)
        with lock:
            return get_repo().history(username, exercise_code=exercise)

    @app.get("/api/athletes/{username}/dashboard")
    def athlete_dashboard(username: str, request: Request, exercise: str | None = None) -> dict[str, Any]:
        _authorize_athlete(request, username)
        with lock:
            r = get_repo()
            prof = r.get_athlete_profile(username) or r.upsert_athlete(username)
            sessions_list = r.list_sessions(username=username, limit=200, exercise_code=exercise)
            prog = r.history(username, exercise_code=exercise)
            daily_logs = r.list_daily_logs(username, limit=14)
            scores = [float(s["avg_score"]) for s in sessions_list if s.get("avg_score") is not None]
            loads = [float(s["load_kg"]) for s in sessions_list if s.get("load_kg") is not None]
            total_reps = sum(int(s.get("n_reps") or 0) for s in sessions_list)
            total_vol = sum(
                float(s["load_kg"]) * int(s.get("n_reps") or 0)
                for s in sessions_list if s.get("load_kg") is not None
            )
            active_days = len({str(s["recorded_at"])[:10] for s in sessions_list if s.get("recorded_at")})
            return {
                "profile": prof,
                "stats": {
                    "total_sessions": len(sessions_list),
                    "total_reps": total_reps,
                    "total_volume_kg": round(total_vol, 1),
                    "avg_score": round(float(np.mean(scores)), 1) if scores else None,
                    "best_score": round(max(scores), 1) if scores else None,
                    "best_load_kg": round(max(loads), 1) if loads else None,
                    "active_days": active_days,
                },
                "progression": prog,
                "sessions": sessions_list,
                "daily_logs": daily_logs,
            }

    @app.get("/api/admin/overview")
    def admin_overview(
        request: Request,
        athlete: str | None = None,
        exercise: str | None = None,
        q: str | None = None,
        limit: int = Query(default=150, ge=1, le=500),
    ) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            r = get_repo()
            return {
                "stats": r.stats(),
                "athletes": r.admin_athletes_overview(include_demo=False),
                "sessions": r.list_sessions(username=athlete or None, limit=limit, exercise_code=exercise or None, query=q or None),
            }

    @app.get("/api/admin/users")
    def admin_users(request: Request) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            return get_repo().list_admin_users_full()

    @app.get("/api/admin/users/{user_id}")
    def admin_user_detail(user_id: int, request: Request) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            r = get_repo()
            u = r.get_user_by_id(user_id)
            if not u:
                raise HTTPException(status_code=404, detail=f"Không tìm thấy user #{user_id}")
            uname = u["username"]
            prof = r.get_athlete_profile(uname) or {}
            logs = r.list_daily_logs(uname, limit=30)
            today_str = dt.date.today().isoformat()
            t_log = next((l for l in logs if l["log_date"] == today_str), logs[0] if logs else None)
            t_sess = r.sessions_on_date(uname, t_log["log_date"] if t_log else today_str)
            energy = calculate_daily_energy(prof, t_log, t_sess, recent_logs=logs)
            sessions_list = r.list_sessions(username=uname, limit=100)
            prog = r.history(uname)
            return {
                "user": sanitize_user(u),
                "profile": prof,
                "energy": energy,
                "daily_logs": logs,
                "sessions": sessions_list,
                "progression": prog,
                "reset_code_plain": u.get("reset_code_plain"),
                "reset_expires_at": str(u["reset_expires_at"])[:19] if u.get("reset_expires_at") else None,
            }

    @app.post("/api/admin/users/{user_id}/status")
    def admin_user_status(user_id: int, req: AdminUserStatusRequest, request: Request) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            r = get_repo()
            u = r.get_user_by_id(user_id)
            if not u:
                raise HTTPException(status_code=404, detail=f"Không tìm thấy user #{user_id}")
            act = req.action.strip().lower()
            if act == "release_session":
                r.clear_user_session_token(user_id)
                return {"user": sanitize_user(r.get_user_by_id(user_id) or u), "action": act}
            status_map = {
                "approve": "approved",
                "activate": "approved",
                "reject": "rejected",
                "suspend": "suspended",
            }
            if act not in status_map:
                raise HTTPException(status_code=400, detail="action phải là approve | reject | suspend | activate | release_session")
            upd = r.set_user_status(user_id, status_map[act], approved_by=req.admin_name)
            if act in ("approve", "activate") and upd:
                send_auth_email(
                    st,
                    upd["email"],
                    "[Gym PT AI] Tài khoản của bạn đã được phê duyệt!",
                    f"Chào {upd.get('full_name') or upd['username']},\n\n"
                    "Tài khoản Gym PT AI của bạn đã được Admin phê duyệt. "
                    "Hãy đăng nhập để bắt đầu phân tích form tập và theo dõi calo!",
                )
            return {"user": sanitize_user(upd or u), "action": act}

    @app.get("/api/admin/sessions.csv")
    def admin_sessions_csv(request: Request, athlete: str | None = None, exercise: str | None = None) -> Response:
        _require_admin(request)
        with lock:
            rows = get_repo().list_sessions(username=athlete or None, limit=500, exercise_code=exercise or None)
        buf = io.StringIO()
        buf.write("\ufeff")
        w = csv.writer(buf)
        w.writerow([
            "session_id", "username", "full_name", "exercise_code", "recorded_at",
            "n_reps", "load_kg", "volume_kg", "rpe", "rest_sec", "session_goal",
            "sleep_hours", "energy_level", "pain_area", "body_weight_kg",
            "avg_score", "rule_avg_score", "avg_speed", "speed_drop_pct", "variant", "notes",
        ])
        for r in rows:
            vol = round(float(r["load_kg"]) * int(r.get("n_reps") or 0), 1) if r.get("load_kg") is not None else ""
            w.writerow([
                r.get("session_id"), r.get("username"), r.get("full_name") or "", r.get("exercise_code"),
                str(r.get("recorded_at") or "")[:19], r.get("n_reps"),
                r.get("load_kg") if r.get("load_kg") is not None else "", vol,
                r.get("rpe") if r.get("rpe") is not None else "",
                r.get("rest_sec") if r.get("rest_sec") is not None else "",
                r.get("session_goal") or "",
                r.get("sleep_hours") if r.get("sleep_hours") is not None else "",
                r.get("energy_level") if r.get("energy_level") is not None else "",
                r.get("pain_area") or "",
                r.get("body_weight_kg") if r.get("body_weight_kg") is not None else "",
                round(r["avg_score"], 1) if r.get("avg_score") is not None else "",
                round(r["rule_avg_score"], 1) if r.get("rule_avg_score") is not None else "",
                round(r["avg_speed"], 3) if r.get("avg_speed") is not None else "",
                round(r["speed_drop_pct"], 1) if r.get("speed_drop_pct") is not None else "",
                r.get("variant") or "", r.get("notes") or "",
            ])
        return Response(
            content=buf.getvalue().encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="gympt_sessions.csv"'},
        )

    @app.get("/api/models")
    def models(exercise: str | None = None) -> list[dict[str, Any]]:
        with lock:
            return get_repo().list_models(exercise_code=exercise)

    @app.post("/api/train")
    def train_model(req: TrainRequest, request: Request) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            try:
                return train(
                    get_repo(), st, exercise_code=req.exercise,
                    include_demo=req.include_demo, force=req.force,
                )
            except (TrainingError, KeyError) as e:
                raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/models/{model_id}/activate")
    def activate_model(model_id: int, request: Request) -> dict[str, Any]:
        _require_admin(request)
        with lock:
            try:
                get_repo().set_active_model(model_id)
                return {"activated": model_id}
            except ValueError as e:
                raise HTTPException(status_code=404, detail=str(e))

    return app
