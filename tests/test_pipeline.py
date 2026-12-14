import numpy as np
import pytest

from gympt.config import Settings
from gympt.db import SqliteRepository
from gympt.exercises import delete_custom_exercise, get_exercise, save_custom_exercise
from gympt.kinematics import analyze
from gympt.ml import TrainingError, load_active, train
from gympt.pose import PoseSequence
from gympt.report import build_report
from gympt.service import process_session, reanalyze_session
from gympt.synthetic import (
    make_bench_sequence,
    make_deadlift_sequence,
    make_demo_sequence,
    make_pose_sequence,
    make_squat_sequence,
    random_params,
    simulated_coach,
)


@pytest.fixture()
def env(tmp_path):
    st = Settings(
        db_url=f"sqlite:///{tmp_path / 't.db'}",
        min_train_reps=20,
        cache_dir=tmp_path,
        exercises_dir=tmp_path / "exercises",
    )
    repo = SqliteRepository(st.sqlite_path)
    repo.init_schema()
    yield st, repo
    repo.close()


def test_analyze_detects_reps():
    res = analyze(make_pose_sequence(reps=4), 175)
    assert len(res["reps"]) == 4
    assert res["meta"]["variant"] == "push"
    assert all(r["speed_ratio"] is not None for r in res["reps"])


def test_pose_roundtrip():
    seq = make_pose_sequence()
    back = PoseSequence.from_bytes(seq.to_bytes())
    assert back.pts.shape == seq.pts.shape
    assert np.allclose(np.nan_to_num(back.pts), np.nan_to_num(seq.pts), atol=1e-3)


def test_pose_roundtrip_3d_and_barbell():
    seq = make_squat_sequence(reps=3)
    back = PoseSequence.from_bytes(seq.to_bytes())
    assert back.world_pts is not None and back.world_pts.shape == seq.world_pts.shape
    assert back.bar_xy is not None and back.bar_conf is not None
    assert back.calibration is not None and back.calibration["has_world_3d"] is True


@pytest.mark.parametrize("exercise,factory,expected_reps", [
    ("squat", lambda: make_squat_sequence(reps=4), 4),
    ("deadlift", lambda: make_deadlift_sequence(reps=3), 3),
    ("bench_press", lambda: make_bench_sequence(reps=3), 3),
])
def test_multi_exercise_analyze_and_report(env, exercise, factory, expected_reps):
    st, repo = env
    view = process_session(repo, st, factory(), "lifter", "Lifter", 175, exercise=exercise)
    assert len(view["reps"]) == expected_reps
    assert view["session"]["exercise_code"] == exercise
    assert view["session"]["quality"]["has_3d"] is True
    rep = build_report(view, st, repo)
    assert rep["stats"]["n"] == expected_reps
    assert len(rep["rows"]) >= 4


def test_custom_exercise_creation_and_analyze(env):
    st, repo = env
    custom = {
        "code": "custom_squat_test",
        "name": "Box Squat Tuy Chinh",
        "segmentation": {
            "signal": "hip_y", "mode": "down_up", "min_range": 15.0,
            "min_duration_s": 0.5, "enter_frac": 0.78, "peak_frac": 0.35,
        },
        "metrics": [
            {"key": "bottom_knee", "signal": "knee_angle", "agg": "at_valley"},
            {"key": "torso_lean", "signal": "torso_lean", "agg": "max"},
            {"key": "peak_speed", "signal": "bar_speed", "agg": "concentric_peak_speed"},
            {"key": "speed_ratio", "signal": "peak_speed", "agg": "speed_ratio"},
        ],
        "checks": [
            {"key": "torso_lean", "label": "Do do than", "fmt_pattern": "{v:.0f}°",
             "direction": "low_good", "ok": 35.0, "border": 45.0,
             "msg": {"ok": "dat", "borderline": "ranh gioi", "error": "loi"}, "fix": "Giu lung thang"},
        ],
    }
    saved = save_custom_exercise(custom, st, repo)
    assert saved.code == "custom_squat_test"
    loaded = get_exercise("custom_squat_test", st, repo)
    assert loaded.name == "Box Squat Tuy Chinh"
    view = process_session(repo, st, make_squat_sequence(reps=3), "tester", exercise="custom_squat_test")
    assert len(view["reps"]) == 3
    assert delete_custom_exercise("custom_squat_test", st, repo) is True


def test_save_load_and_report(env):
    st, repo = env
    view = process_session(repo, st, make_pose_sequence(fatigue=0.3), "nguyen", "Nguyễn", 175)
    assert view["session"]["session_id"] == 1 and len(view["reps"]) == 3
    assert repo.get_pose(1) is not None
    rep = build_report(repo.load_session(1), st, repo)
    assert rep["stats"]["n"] == 3
    v2 = process_session(repo, st, make_pose_sequence(), "nguyen")
    assert v2["previous"]["session_id"] == 1


def test_reanalyze_preserves_coach_labels(env):
    st, repo = env
    view = process_session(repo, st, make_squat_sequence(reps=3), "nguyen", "Nguyễn", 175, exercise="squat")
    sid = view["session"]["session_id"]
    first_rep_id = view["reps"][0]["rep_id"]
    repo.add_label(first_rep_id, "hlv_an", 88.0, {"torso_lean": False})

    re_view = reanalyze_session(repo, st, sid, height_cm=180.0)
    assert re_view["session"]["session_id"] == sid
    assert len(re_view["reps"]) == 3
    assert re_view["reps"][0]["rep_id"] == first_rep_id
    rows = repo.training_rows(include_demo=True, exercise_code="squat")
    labeled = [r for r in rows if r["rep_id"] == first_rep_id]
    assert labeled and labeled[0]["coach_score"] == 88.0


def test_train_needs_data(env):
    st, repo = env
    with pytest.raises(TrainingError):
        train(repo, st)


def test_full_learning_loop(env):
    st, repo = env
    rng = np.random.default_rng(3)
    for _ in range(14):
        view = process_session(repo, st, make_pose_sequence(**random_params(rng)), "tester", None, 175)
        for r in view["reps"]:
            s, f = simulated_coach(r, rng)
            repo.add_label(r["rep_id"], "coach1", s, f)
    m = train(repo, st, exercise_code="push_press")
    assert m["validated"] and m["n_coach_reps"] >= 20
    assert m["promoted"] and repo.get_active_model("push_press")["model_id"] == m["model_id"]
    bundle, mid = load_active(repo, "push_press")
    assert bundle is not None and mid == m["model_id"]
    v = process_session(repo, st, make_pose_sequence(**random_params(rng)), "tester")
    assert v["session"]["model_id"] == mid
    assert all(r["ml_score"] is not None for r in v["reps"])
    m2 = train(repo, st, exercise_code="push_press")
    assert m2["model_id"] != m["model_id"] and "champion_metric" in m2


def test_per_exercise_ml_isolation(env):
    st, repo = env
    rng = np.random.default_rng(9)
    for _ in range(8):
        view = process_session(repo, st, make_demo_sequence("squat", rng), "sq_user", None, 175, exercise="squat")
        for r in view["reps"]:
            s, f = simulated_coach(r, rng)
            repo.add_label(r["rep_id"], "coach1", s, f)
    msq = train(repo, st, exercise_code="squat")
    assert msq["promoted"]
    assert repo.get_active_model("squat")["model_id"] == msq["model_id"]
    assert repo.get_active_model("push_press") is None


def test_demo_athletes_excluded(env):
    st, repo = env
    rng = np.random.default_rng(1)
    for _ in range(8):
        process_session(repo, st, make_pose_sequence(**random_params(rng)), "demo", is_demo=True)
    assert repo.training_rows(include_demo=False) == []
    assert len(repo.training_rows(include_demo=True)) > 0


def test_web_api_endpoints(tmp_path):
    pytest.importorskip("fastapi")
    import asyncio
    import httpx
    from gympt.web import create_app

    st = Settings(
        db_url=f"sqlite:///{tmp_path / 'web.db'}",
        min_train_reps=12,
        cache_dir=tmp_path,
        exercises_dir=tmp_path / "exercises",
    )
    app = create_app(st)

    async def _run():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                r = await client.get("/api/health")
                assert r.status_code == 200 and r.json()["status"] == "ok"

                idx = await client.get("/")
                assert idx.status_code == 200 and "Gym PT AI" in idx.text
                assert "Huấn luyện ML" not in idx.text and "GEMINI_API_KEY" not in idx.text

                adm = await client.get("/admin")
                assert adm.status_code == 200 and "ADMIN STUDIO" in adm.text

                exs = (await client.get("/api/exercises")).json()
                assert {e["code"] for e in exs} >= {"push_press", "squat", "deadlift", "bench_press"}

                d = await client.post("/api/demo", json={"exercise": "squat", "sessions": 1, "with_labels": True})
                assert d.status_code == 200
                sid = d.json()["created"][0]["session_id"]

                det = await client.get(f"/api/sessions/{sid}")
                assert det.status_code == 200 and det.json()["has_pose"] is True

                tel = await client.get(f"/api/sessions/{sid}/telemetry")
                assert tel.status_code == 200 and len(tel.json()["bar_y_cm"]) > 0

                re_res = await client.post(f"/api/sessions/{sid}/reanalyze", json={"height_cm": 178})
                assert re_res.status_code == 200 and re_res.json()["session"]["height_cm"] == 178

                rep_html = await client.get(f"/api/sessions/{sid}/report.html")
                assert rep_html.status_code == 200 and "<html" in rep_html.text

                rep_id = det.json()["reps"][0]["rep_id"]
                lbl = await client.post(
                    f"/api/reps/{rep_id}/label",
                    json={"labeler": "hlv", "coach_score": 90, "flags": {"torso_lean": False}},
                )
                assert lbl.status_code == 200 and lbl.json()["saved"] is True

                cex = await client.post("/api/exercises", json={
                    "code": "api_custom_squat",
                    "name": "API Squat",
                    "segmentation": {
                        "signal": "hip_y", "mode": "down_up", "min_range": 15.0,
                        "min_duration_s": 0.5, "enter_frac": 0.78, "peak_frac": 0.35,
                    },
                    "metrics": [{"key": "bottom_knee", "signal": "knee_angle", "agg": "at_valley"}],
                    "checks": [{"key": "bottom_knee", "label": "Goi", "direction": "none"}],
                })
                assert cex.status_code == 200 and cex.json()["code"] == "api_custom_squat"
                dex = await client.delete("/api/exercises/api_custom_squat")
                assert dex.status_code == 200

                at = await client.get("/api/auto-train")
                assert at.status_code == 200 and "status" in at.json()

                lq = await client.get("/api/label-queue")
                assert lq.status_code == 200 and isinstance(lq.json(), list)

    asyncio.run(_run())


def test_cli_reanalyze_and_exercises(tmp_path, monkeypatch):
    from gympt import cli

    db_path = tmp_path / "cli.db"
    monkeypatch.setenv("GYMPT_DB_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("GYMPT_EXERCISES_DIR", str(tmp_path / "ex"))

    cli.main(["init-db"])
    cli.main(["exercises"])
    cli.main(["demo", "--exercise", "squat", "--sessions", "2", "--with-labels"])
    cli.main(["reanalyze", "--session", "1", "--height", "180"])
    cli.main(["reanalyze-all", "--exercise", "squat"])


def test_overlay_render_live_frame():
    pytest.importorskip("cv2")
    from gympt.overlay import render_live_frame

    seq = make_squat_sequence(reps=1)
    frame = np.zeros((720, 960, 3), dtype=np.uint8)
    out = render_live_frame(
        frame, seq.pts[10], seq.vis[10], seq.bar_xy[10], 0.95, 28.0,
        seq.bar_xy[:11], elapsed_s=1.2, has_3d=True,
    )
    assert out.shape == frame.shape and out.dtype == np.uint8


def test_dynamic_features_and_auto_train(tmp_path):
    from gympt.ml import prioritize_unlabeled
    from gympt.service import get_auto_train_status, wait_auto_train

    st = Settings(
        db_url=f"sqlite:///{tmp_path / 'auto.db'}",
        min_train_reps=15,
        cache_dir=tmp_path,
        exercises_dir=tmp_path / "exercises",
        auto_train=True,
    )
    repo = SqliteRepository(st.sqlite_path)
    repo.init_schema()
    try:
        rng = np.random.default_rng(11)
        for i in range(6):
            view = process_session(
                repo, st, make_squat_sequence(reps=3, seed=i), "real_lifter", "Real", 178.0,
                exercise="squat", is_demo=False, auto_train=(i == 5),
            )
            for r in view["reps"]:
                assert r.get("bar_path_efficiency") is not None
                assert r.get("jerk_index") is not None
                assert r.get("rom_bar_cm") is not None
                s, f = simulated_coach(r, rng)
                repo.add_label(r["rep_id"], "coach_real", s, f)
        wait_auto_train(timeout=15.0)
        st_info = get_auto_train_status()
        assert st_info["by_exercise"]["squat"]["status"] == "trained"
        assert repo.get_active_model("squat") is not None

        # Active learning queue prioritizes borderline/disagreement reps
        q = prioritize_unlabeled([
            {"rep_id": 1, "status": {"a": "ok"}, "rule_score": 95, "ml_score": 94, "ml_flags": {}},
            {"rep_id": 2, "status": {"a": "borderline", "b": "borderline"}, "rule_score": 90, "ml_score": 76, "ml_flags": {"a": 0.5}},
        ])
        assert q[0]["rep_id"] == 2 and q[0]["priority_score"] > q[1]["priority_score"]
    finally:
        repo.close()


def test_hand_grip_overlay_and_adaptive_proportion():
    from gympt.exercises import get_exercise
    from gympt.pose import compute_grip_metrics

    seq = make_squat_sequence(reps=1)
    N = len(seq.t)
    hands = np.full((N, 2, 21, 2), np.nan)
    # Bàn tay nắm chặt (các đầu ngón tay 4,8,12,16,20 gần tâm lòng bàn tay)
    for i in range(N):
        w = seq.pts[i, 16]
        h = np.zeros((21, 2))
        h[0] = w
        for k in (5, 9, 13, 17):
            h[k] = w + np.array([0.0, -24.0])
        for tip in (4, 8, 12, 16, 20):
            h[tip] = w + np.array([3.0, -14.0])
        hands[i, 1] = h
    seq.hands = hands
    back = PoseSequence.from_bytes(seq.to_bytes())
    assert back.hands is not None and back.hands.shape == (N, 2, 21, 2)

    gm = compute_grip_metrics(seq.pts[5], hands[5])
    assert gm["closure"] is not None and gm["closure"] <= 0.95 and gm["label"] == "Nắm chắc"

    # Kiểm tra thích ứng tỉ lệ xương đùi dài ở Squat
    sq = get_exercise("squat")
    r_short = [{"torso_lean": 42.0, "femur_torso_ratio": 0.78}]
    r_long = [{"torso_lean": 42.0, "femur_torso_ratio": 1.05}]
    sq.evaluate_reps(r_short)
    sq.evaluate_reps(r_long)
    assert r_short[0]["status"]["torso_lean"] == "borderline"
    assert r_long[0]["status"]["torso_lean"] == "ok"


def test_nutrition_cardio_and_pt_chat_endpoints(tmp_path):
    pytest.importorskip("fastapi")
    import asyncio
    import datetime as dt
    import httpx
    from gympt.web import create_app

    st = Settings(
        db_url=f"sqlite:///{tmp_path / 'nut.db'}",
        cache_dir=tmp_path,
        exercises_dir=tmp_path / "exercises",
        auto_train=False,
    )
    app = create_app(st)
    today = dt.date.today().isoformat()

    async def _run():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                r = await client.put("/api/athletes/nguyen/profile", json={
                    "height_cm": 175, "weight_kg": 72, "age": 25, "sex": "M",
                    "goal": "cut", "target_deficit_kcal": 400,
                })
                assert r.status_code == 200 and r.json()["weight_kg"] == 72

                # Tạo 1 buổi squat hôm nay để cộng calo tập tạ tự động
                await client.post("/api/demo", json={"athlete": "nguyen", "exercise": "squat", "sessions": 1})

                log_res = await client.post("/api/athletes/nguyen/daily-logs", json={
                    "log_date": today, "steps": 9000, "cardio_minutes": 30,
                    "cardio_type": "brisk_walk", "calories_in": 1900,
                })
                assert log_res.status_code == 200
                e = log_res.json()["energy"]
                assert e["steps_kcal"] > 0 and e["cardio_kcal"] > 0 and e["strength_kcal"] > 0
                assert e["total_tdee_kcal"] > e["bmr_kcal"]
                assert e["calorie_balance_kcal"] < 0  # đang thâm hụt

                chat_res = await client.post("/api/chat", json={
                    "athlete": "nguyen", "message": "Tính giúp tôi thâm hụt hôm nay", "date": today,
                })
                assert chat_res.status_code == 200
                assert "TDEE" in chat_res.json()["reply"]

    asyncio.run(_run())


def test_admin_token_protection(tmp_path):
    pytest.importorskip("fastapi")
    import asyncio
    import httpx
    from gympt.web import create_app

    st = Settings(
        db_url=f"sqlite:///{tmp_path / 'adm.db'}",
        cache_dir=tmp_path,
        exercises_dir=tmp_path / "exercises",
        admin_token="secret-admin-123",
    )
    app = create_app(st)

    async def _run():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                r1 = await client.post("/api/train", json={"exercise": "push_press"})
                assert r1.status_code == 401
                r2 = await client.post(
                    "/api/train",
                    json={"exercise": "push_press"},
                    headers={"X-Admin-Token": "secret-admin-123"},
                )
                assert r2.status_code == 400  # passed auth, failed only due to insufficient data

    asyncio.run(_run())


def test_multicam_fusion_vbt_benchmark_and_adaptive_tdee(tmp_path):
    from gympt.fusion import benchmark_against_vbt, fuse_imu_with_reps, fuse_multi_camera, parse_imu_csv, parse_vbt_csv
    from gympt.nutrition import calculate_daily_energy

    # 1. Multi-camera fusion recovers occluded joint visibility & aligns time lag
    seq_a = make_squat_sequence(reps=2, seed=10)
    seq_b = make_squat_sequence(reps=2, seed=10)
    seq_b.t = seq_b.t + 0.35  # Cam B trễ 0.35s
    seq_a.vis[:, 25] = 0.05   # Cam A bị khuất gối trái
    seq_b.vis[:, 25] = 0.96   # Cam B thấy rõ
    fused = fuse_multi_camera(seq_a, seq_b)
    assert fused.calibration["multi_camera"] is True
    assert np.mean(fused.vis[:, 25]) > 0.8

    # 2. VBT Benchmark & Apple Watch IMU fusion
    reps = [{"rep_no": 1, "t_top": 1.8, "peak_speed": 0.92}, {"rep_no": 2, "t_top": 4.5, "peak_speed": 0.84}]
    vbt_csv = "rep_no,peak_velocity,mean_velocity\n1,0.95,0.62\n2,0.80,0.55\n"
    bench = benchmark_against_vbt(reps, parse_vbt_csv(vbt_csv))
    assert bench["n_matched"] == 2 and bench["mae_peak_mps"] < 0.05

    imu_csv = "seconds_elapsed,ax,ay,az\n" + "\n".join(
        f"{t:.2f},0.05,{9.81 + (2.5 if 1.1 <= t <= 1.8 or 3.8 <= t <= 4.5 else 0.0):.2f},0.02"
        for t in np.arange(0.0, 5.2, 0.05)
    )
    imu_res = fuse_imu_with_reps(reps, parse_imu_csv(imu_csv))
    assert imu_res["matched"] == 2 and reps[0].get("fused_peak_speed") is not None

    # 3. Katch-McArdle + Adaptive TDEE calibration over 6 days
    prof = {"height_cm": 175, "weight_kg": 72, "body_fat_pct": 15.0, "age": 25, "sex": "M", "goal": "cut", "target_deficit_kcal": 400}
    logs = [
        {"log_date": f"2026-12-0{d}", "steps": 9000, "cardio_minutes": 25, "cardio_type": "brisk_walk",
         "calories_in": 2000, "weight_kg": 72.0 - 0.07 * d, "watch_active_kcal": 580}
        for d in range(1, 7)
    ]
    energy = calculate_daily_energy(prof, logs[-1], [], recent_logs=logs)
    assert "Katch-McArdle" in energy["bmr_formula"]
    assert energy["adaptive"] is not None and energy["adaptive"]["calibrated_days"] == 6
    assert "Apple Watch" in energy["active_source"]


def test_apple_health_watch_iphone_fusion_and_endpoints(tmp_path):
    pytest.importorskip("fastapi")
    import asyncio
    import datetime as dt
    import io
    import zipfile
    import httpx
    from gympt.apple_health import parse_apple_health_export
    from gympt.web import create_app

    today = dt.date.today().isoformat()
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <HealthData>
      <Record type="HKQuantityTypeIdentifierStepCount" sourceName="Apple Watch cua Nguyen" unit="count"
              startDate="{today} 08:00:00 +0700" endDate="{today} 08:10:00 +0700" value="1000"/>
      <Record type="HKQuantityTypeIdentifierStepCount" sourceName="iPhone cua Nguyen" unit="count"
              startDate="{today} 08:00:00 +0700" endDate="{today} 08:10:00 +0700" value="950"/>
      <Record type="HKQuantityTypeIdentifierStepCount" sourceName="iPhone cua Nguyen" unit="count"
              startDate="{today} 12:00:00 +0700" endDate="{today} 12:15:00 +0700" value="1500"/>
      <Record type="HKQuantityTypeIdentifierActiveEnergyBurned" sourceName="Apple Watch cua Nguyen" unit="kcal"
              startDate="{today} 08:00:00 +0700" endDate="{today} 08:30:00 +0700" value="320"/>
      <Record type="HKQuantityTypeIdentifierHeartRate" sourceName="Apple Watch cua Nguyen" unit="count/min"
              startDate="{today} 08:05:00 +0700" endDate="{today} 08:05:00 +0700" value="138"/>
      <Record type="HKQuantityTypeIdentifierBodyMass" sourceName="iPhone Health" unit="kg"
              startDate="{today} 07:00:00 +0700" endDate="{today} 07:00:00 +0700" value="71.5"/>
      <Workout workoutActivityType="HKWorkoutActivityTypeRunning" duration="25" durationUnit="min"
               startDate="{today} 08:00:00 +0700" endDate="{today} 08:25:00 +0700"/>
    </HealthData>""".encode("utf-8")

    # Watch 1000 (08:00-08:10) overrides overlapping iPhone 950; non-overlapping iPhone 1500 (12:00-12:15) is added -> 2500
    parsed = parse_apple_health_export(xml, days=7, today=dt.date.today())
    assert parsed[today]["steps"] == 2500
    assert parsed[today]["watch_active_kcal"] == 320.0
    assert parsed[today]["cardio_minutes"] == 25.0 and parsed[today]["cardio_type"] == "jog"
    assert parsed[today]["weight_kg"] == 71.5

    # Also test ZIP export + API endpoints
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("apple_health_export/export.xml", xml)

    st = Settings(db_url=f"sqlite:///{tmp_path / 'ah.db'}", cache_dir=tmp_path, exercises_dir=tmp_path / "ex", auto_train=False)
    app = create_app(st)

    async def _run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
                r1 = await client.post("/api/athletes/nguyen/import-apple-health?days=7", content=zbuf.getvalue())
                assert r1.status_code == 200 and r1.json()["imported_days"] == 1
                assert r1.json()["energy"]["steps"] == 2500

                r2 = await client.post("/api/athletes/nguyen/health-sync", json={
                    "log_date": today, "steps": 6000, "cardio_minutes": 20, "cardio_type": "jog",
                    "watch_active_kcal": 450, "avg_hr": 140,
                })
                assert r2.status_code == 200 and r2.json()["synced"] is True
                assert r2.json()["energy"]["steps"] == 6000

    asyncio.run(_run())


def test_reference_dtw_learning_and_deviation(tmp_path):
    from gympt.db import open_repository
    from gympt.exercises import load_all_exercises, save_custom_exercise
    from gympt.kinematics import _extract_signals, analyze
    from gympt.reference import build_reference_spec
    from gympt.report import build_report
    from gympt.synthetic import make_squat_sequence

    st = Settings(db_url=f"sqlite:///{tmp_path / 'ref.db'}", cache_dir=tmp_path, exercises_dir=tmp_path / "ex", auto_train=False)
    repo = open_repository(st)
    repo.init_schema()

    ref_seq = make_squat_sequence(reps=4, depth_deg=95.0, lean_deg=25.0, seed=11)
    ctx_ref = _extract_signals(ref_seq, height_cm=170.0, use_3d=True)
    spec, summary = build_reference_spec([ctx_ref], code="custom_bss", name="Bulgarian Split Squat")
    assert spec.reference_template is not None
    assert summary["n_reference_reps"] == 4
    assert summary["active_signals"]
    assert any(c.key == "dtw_form_error" for c in spec.checks)

    save_custom_exercise(spec.to_dict(), st, repo)
    reloaded = load_all_exercises(st, repo)["custom_bss"]
    assert reloaded.reference_template is not None
    assert reloaded.reference_template["n_reps"] == 4

    # 1) Video khop form chuan -> DTW error thap
    good_seq = make_squat_sequence(reps=3, depth_deg=94.0, lean_deg=26.0, seed=12)
    view_good = process_session(repo, st, good_seq, "athlete_ref", exercise="custom_bss", is_demo=False)
    assert len(view_good["reps"]) == 3
    assert all(r["dtw_form_error"] < 11.0 for r in view_good["reps"])

    # 2) Video lech form (nong sau & do than manh) -> DTW tang + bao chi tiet pha/khop
    bad_seq = make_squat_sequence(reps=3, depth_deg=55.0, lean_deg=54.0, seed=13)
    res_bad = analyze(bad_seq, height_cm=170.0, exercise="custom_bss", use_3d=True, settings=st, repo=repo)
    reloaded.evaluate_reps(res_bad["reps"])
    assert all(r["dtw_form_error"] > 11.0 for r in res_bad["reps"])
    assert any(r.get("reference_feedback") for r in res_bad["reps"])

    view_bad = process_session(repo, st, bad_seq, "athlete_ref", exercise="custom_bss", is_demo=False)
    loaded_bad = repo.load_session(view_bad["session"]["session_id"])
    assert loaded_bad is not None
    assert any(r.get("reference_feedback") for r in loaded_bad["reps"])
    rep = build_report(loaded_bad, st, repo)
    assert "DTW" in rep["verdict"]
    repo.close()


def test_admin_exercise_from_sessions_endpoint(tmp_path):
    pytest.importorskip("fastapi")
    import asyncio
    import httpx
    from gympt.db import open_repository
    from gympt.synthetic import make_deadlift_sequence
    from gympt.web import create_app

    st = Settings(
        db_url=f"sqlite:///{tmp_path / 'ref_web.db'}",
        cache_dir=tmp_path,
        exercises_dir=tmp_path / "ex",
        auto_train=False,
        admin_token="secret123",
    )
    repo = open_repository(st)
    repo.init_schema()
    seq = make_deadlift_sequence(reps=4, start_lean_deg=55.0, seed=5)
    view = process_session(repo, st, seq, "coach_ref", exercise="deadlift", is_demo=False, store_pose=True)
    sid = view["session"]["session_id"]
    repo.close()

    app = create_app(st)

    async def _run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
                # Khong co Admin token -> 401
                r_unauth = await client.post("/api/exercises/from-sessions", json={
                    "code": "rdl_ref", "name": "RDL Tu Mau", "session_ids": [sid],
                })
                assert r_unauth.status_code == 401

                # Co Admin token -> 200
                r_ok = await client.post(
                    "/api/exercises/from-sessions",
                    headers={"X-Admin-Token": "secret123"},
                    json={"code": "rdl_ref", "name": "RDL Tu Mau", "session_ids": [sid]},
                )
                assert r_ok.status_code == 200
                data = r_ok.json()
                assert data["spec"]["code"] == "rdl_ref"
                assert data["spec"]["reference_template"]["n_reps"] == 4
                assert data["summary"]["active_signals"]

    asyncio.run(_run())


def test_workout_context_persistence_personalized_report_and_admin_history(tmp_path):
    pytest.importorskip("fastapi")
    import asyncio
    import httpx
    from gympt.coach_ai import build_athlete_context, chat_with_pt
    from gympt.db import open_repository
    from gympt.report import build_report, render_html
    from gympt.synthetic import make_squat_sequence
    from gympt.web import create_app

    st = Settings(
        db_url=f"sqlite:///{tmp_path / 'wc.db'}",
        cache_dir=tmp_path,
        exercises_dir=tmp_path / "ex",
        auto_train=False,
        admin_token="adm999",
    )
    repo = open_repository(st)
    repo.init_schema()

    wc = {
        "load_kg": 80.0,
        "rpe": 9.5,
        "rest_sec": 90,
        "session_goal": "strength",
        "sleep_hours": 5.5,
        "energy_level": 2,
        "pain_area": "Lưng dưới",
        "body_weight_kg": 74.2,
        "notes": "Hơi căng lưng ở rep cuối",
    }
    seq = make_squat_sequence(reps=4, depth_deg=92.0, lean_deg=35.0, seed=21)
    view = process_session(
        repo, st, seq, "minh_gym", "Minh Nguyễn", 174.0,
        exercise="squat", is_demo=False, workout_context=wc,
    )
    sid = view["session"]["session_id"]

    # DB persistence + athlete weight sync
    loaded = repo.load_session(sid)
    assert loaded is not None
    assert loaded["session"]["load_kg"] == 80.0
    assert loaded["session"]["rpe"] == 9.5
    assert loaded["session"]["pain_area"] == "Lưng dưới"
    assert loaded["session"]["sleep_hours"] == 5.5
    assert loaded["session"]["workout_context"]["notes"] == "Hơi căng lưng ở rep cuối"
    prof = repo.get_athlete_profile("minh_gym")
    assert prof is not None and prof["weight_kg"] == 74.2

    # Personalized report & HTML follow all fields
    rep = build_report(loaded, st, repo)
    assert rep["session_summary"]["volume_kg"] == 320.0
    titles = " ".join(a["title"] for a in rep["personalized_advice"])
    assert "Lưng dưới" in titles
    assert "RPE 9.5" in titles
    assert "5.5h" in titles
    html_doc = render_html(rep)
    assert "80 kg" in html_doc and "320 kg" in html_doc and "Lưng dưới" in html_doc

    # AI PT context includes full workout check-in info
    ai_ctx = build_athlete_context(repo, "minh_gym")
    assert ai_ctx["latest_session_summary"]["load_kg"] == 80.0
    assert ai_ctx["latest_session_summary"]["pain_area"] == "Lưng dưới"
    chat_res = chat_with_pt(repo, st, "minh_gym", "Nhận xét buổi tập vừa rồi")
    assert "80 kg" in chat_res["reply"] and "Lưng dưới" in chat_res["reply"]
    repo.close()

    # FastAPI endpoints: PATCH context, athlete dashboard, Admin overview & CSV export
    app = create_app(st)

    async def _run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
                r_dash = await client.get("/api/athletes/minh_gym/dashboard")
                assert r_dash.status_code == 200
                dj = r_dash.json()
                assert dj["stats"]["total_sessions"] == 1
                assert dj["stats"]["total_volume_kg"] == 320.0
                assert dj["stats"]["best_load_kg"] == 80.0

                r_patch = await client.patch(f"/api/sessions/{sid}/context", json={
                    "load_kg": 85.0, "rpe": 6.0, "pain_area": "", "notes": "Đã ổn hơn",
                })
                assert r_patch.status_code == 200
                pj = r_patch.json()
                assert pj["session"]["load_kg"] == 85.0
                assert pj["report"]["session_summary"]["volume_kg"] == 340.0

                assert (await client.get("/api/admin/overview")).status_code == 401
                r_adm = await client.get("/api/admin/overview", headers={"X-Admin-Token": "adm999"})
                assert r_adm.status_code == 200
                aj = r_adm.json()
                assert aj["athletes"][0]["username"] == "minh_gym"
                assert aj["sessions"][0]["load_kg"] == 85.0

                r_csv = await client.get("/api/admin/sessions.csv", headers={"X-Admin-Token": "adm999"})
                assert r_csv.status_code == 200
                assert "minh_gym" in r_csv.text and "85.0" in r_csv.text

    asyncio.run(_run())


def test_admin_only_exercise_presets_and_create_and_seed(tmp_path):
    pytest.importorskip("fastapi")
    import asyncio
    import httpx
    from gympt.web import create_app

    st = Settings(
        db_url=f"sqlite:///{tmp_path / 'adm_ex.db'}",
        cache_dir=tmp_path,
        exercises_dir=tmp_path / "ex",
        auto_train=False,
        admin_token="rootpw",
    )
    app = create_app(st)

    async def _run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
                # Non-admin bi chan khoi them/sinh du lieu bai tap
                assert (await client.get("/api/admin/exercise-presets")).status_code == 401
                assert (await client.post("/api/demo", json={"exercise": "squat", "sessions": 1})).status_code == 401
                assert (await client.post("/api/admin/exercises/create-and-seed", json={
                    "spec": {"code": "x", "name": "X"}, "seed_sessions": 1,
                })).status_code == 401

                # Admin lay kho mau & tao bai moi kem DTW + du lieu + nhan HLV
                r_pre = await client.get("/api/admin/exercise-presets", headers={"X-Admin-Token": "rootpw"})
                assert r_pre.status_code == 200
                presets = {p["code"]: p["spec"] for p in r_pre.json()}
                assert "bulgarian_split_squat" in presets and "barbell_row" in presets

                r_create = await client.post(
                    "/api/admin/exercises/create-and-seed",
                    headers={"X-Admin-Token": "rootpw"},
                    json={
                        "spec": presets["barbell_row"],
                        "generate_reference": True,
                        "seed_sessions": 4,
                        "with_labels": True,
                        "auto_train_model": True,
                    },
                )
                assert r_create.status_code == 200
                body = r_create.json()
                assert body["spec"]["code"] == "barbell_row"
                assert body["spec"]["reference_template"] is not None
                assert len(body["seeded_sessions"]) == 4

                # Bai moi va du lieu da co trong he thong cho nguoi dung & admin xem
                exs = (await client.get("/api/exercises")).json()
                assert any(e["code"] == "barbell_row" for e in exs)
                sess = (await client.get("/api/sessions?exercise=barbell_row")).json()
                assert len(sess) == 4 and sess[0]["load_kg"] is not None

    asyncio.run(_run())


def test_user_registration_admin_approval_single_session_and_password_reset(tmp_path):
    pytest.importorskip("fastapi")
    import asyncio
    import httpx
    from gympt.db import open_repository
    from gympt.synthetic import make_squat_sequence
    from gympt.web import create_app

    st = Settings(
        db_url=f"sqlite:///{tmp_path / 'auth.db'}",
        cache_dir=tmp_path,
        exercises_dir=tmp_path / "ex",
        auto_train=False,
        admin_token="admkey",
        require_user_auth=True,
    )
    app = create_app(st)

    async def _run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
                # 1. Dang ky qua email -> trang thai pending
                r_reg = await client.post("/api/auth/register", json={
                    "username": "an_fit",
                    "email": "an@example.com",
                    "password": "secret123",
                    "full_name": "Nguyễn An",
                    "height_cm": 173.0,
                    "weight_kg": 70.0,
                    "age": 24,
                    "sex": "M",
                    "goal": "cut",
                })
                assert r_reg.status_code == 200
                uid = r_reg.json()["user"]["user_id"]
                assert r_reg.json()["user"]["status"] == "pending"

                # 2. Chua duyet -> khong duoc dang nhap (403); API bi khoa khi chua login (401)
                r_pend = await client.post("/api/auth/login", json={"identifier": "an_fit", "password": "secret123"})
                assert r_pend.status_code == 403
                assert (await client.get("/api/athletes/an_fit/dashboard")).status_code == 401

                # 3. Admin xem danh sach & phe duyet
                assert (await client.get("/api/admin/users")).status_code == 401
                u_list = (await client.get("/api/admin/users", headers={"X-Admin-Token": "admkey"})).json()
                assert u_list["summary"]["pending_count"] == 1
                r_app = await client.post(
                    f"/api/admin/users/{uid}/status",
                    headers={"X-Admin-Token": "admkey"},
                    json={"action": "approve", "admin_name": "hlv_truong"},
                )
                assert r_app.status_code == 200 and r_app.json()["user"]["status"] == "approved"

                # 4. Dang nhap thanh cong + khoa 1 nguoi/1 tai khoan (lan 2 bi 409)
                r_in = await client.post("/api/auth/login", json={"identifier": "an@example.com", "password": "secret123"})
                assert r_in.status_code == 200
                tok = r_in.json()["session_token"]
                assert (await client.post("/api/auth/login", json={"identifier": "an_fit", "password": "secret123"})).status_code == 409

                # 5. Isolation: chi xem duoc du lieu cua chinh minh
                assert (await client.get("/api/athletes/an_fit/dashboard", headers={"X-User-Token": tok})).status_code == 200
                assert (await client.get("/api/athletes/other_user/dashboard", headers={"X-User-Token": tok})).status_code == 403

                # 6. Luu buoi tap + log calo/buoc chan va kiem tra Admin theo doi tien trinh
                repo = open_repository(st)
                seq = make_squat_sequence(reps=4, depth_deg=92.0, lean_deg=26.0, seed=31)
                process_session(repo, st, seq, "an_fit", exercise="squat", workout_context={"load_kg": 75.0, "rpe": 8.0})
                repo.close()
                await client.post(
                    "/api/athletes/an_fit/daily-logs",
                    headers={"X-User-Token": tok},
                    json={"steps": 9000, "cardio_minutes": 25, "watch_active_kcal": 410, "calories_in": 1950},
                )
                adm_det = (await client.get(f"/api/admin/users/{uid}", headers={"X-Admin-Token": "admkey"})).json()
                assert len(adm_det["sessions"]) == 1 and adm_det["sessions"][0]["load_kg"] == 75.0
                adm_all = (await client.get("/api/admin/users", headers={"X-Admin-Token": "admkey"})).json()
                assert adm_all["summary"]["online_count"] == 1
                assert adm_all["users"][0]["total_watch_kcal"] == 410.0

                # 7. Dang xuat -> giai phong phien; Forgot + Reset password hoat dong
                assert (await client.post("/api/auth/logout", headers={"X-User-Token": tok})).status_code == 200
                assert (await client.get("/api/auth/me", headers={"X-User-Token": tok})).status_code == 401

                r_fp = await client.post("/api/auth/forgot-password", json={"email": "an@example.com"})
                assert r_fp.status_code == 200
                otp = r_fp.json()["dev_reset_code"]
                r_rp = await client.post("/api/auth/reset-password", json={
                    "email": "an@example.com", "reset_code": otp, "new_password": "newpassword99",
                })
                assert r_rp.status_code == 200
                assert (await client.post("/api/auth/login", json={"identifier": "an_fit", "password": "secret123"})).status_code == 401
                assert (await client.post("/api/auth/login", json={"identifier": "an_fit", "password": "newpassword99"})).status_code == 200

    asyncio.run(_run())




