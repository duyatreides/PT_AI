"""Giao diện dòng lệnh `gympt`."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .config import Settings
from .db import REP_METRICS, open_repository
from .exercises import delete_custom_exercise, get_exercise, load_all_exercises, save_custom_exercise
from .kinematics import AnalysisError, _extract_signals
from .reference import build_reference_spec
from .report import build_report, print_report, write_html
from .service import get_auto_train_status, process_session, reanalyze_all, reanalyze_session, schedule_auto_train, wait_auto_train

log = logging.getLogger("gympt")


def _show(view: dict, out: str | None, st: Settings | None = None, repo=None) -> None:
    rep = build_report(view, st, repo)
    print_report(rep)
    if out:
        write_html(rep, out)
        print(f"Đã lưu báo cáo HTML: {out}")


# ---------------------------------------------------------------- các lệnh
def cmd_init_db(a, st, repo):
    repo.init_schema()
    print(f"Đã khởi tạo / cập nhật lược đồ trên {repo.dialect}.")


def cmd_analyze(a, st, repo):
    from .pose import extract

    try:
        get_exercise(a.exercise, st, repo)
    except KeyError as e:
        sys.exit(str(e))
    seq = extract(
        a.source, a.model or st.pose_model, st.cache_dir,
        use_mask=not a.no_mask, show=a.show, max_seconds=a.max_seconds,
        track_barbell=not a.no_bar_track,
        plate_diameter_mm=a.plate_mm if a.plate_mm is not None else st.plate_diameter_mm,
        use_3d=not a.no_3d,
    )
    try:
        view = process_session(
            repo, st, seq, a.athlete, a.name, a.height,
            source_type="webcam" if str(a.source).isdigit() else "video",
            source_ref=str(a.source), notes=a.notes, exercise=a.exercise,
            save=not a.no_save, use_3d=not a.no_3d,
            auto_train=(not a.no_auto_train and not a.no_save),
        )
    except AnalysisError as e:
        sys.exit(f"Không phân tích được: {e}")
    _show(view, a.out, st, repo)
    if st.auto_train and not a.no_auto_train and not a.no_save:
        wait_auto_train()
        info = (get_auto_train_status().get("by_exercise") or {}).get(a.exercise)
        if info and info.get("status") == "trained":
            print(f"[Auto-train] {info['message']}")


def cmd_reanalyze(a, st, repo):
    try:
        view = reanalyze_session(
            repo, st, a.session, exercise=a.exercise, height_cm=a.height,
            use_3d=(False if a.no_3d else None),
        )
    except (ValueError, AnalysisError, KeyError) as e:
        sys.exit(f"Không phân tích lại được: {e}")
    _show(view, a.out, st, repo)


def cmd_reanalyze_all(a, st, repo):
    res = reanalyze_all(repo, st, exercise_code=a.exercise, use_3d=(False if a.no_3d else None))
    print(f"Đã phân tích lại {len(res['updated'])}/{res['total']} buổi tập có SESSION_POSE BLOB.")
    if res["failed"]:
        for f in res["failed"]:
            print(f"  [LỖI] buổi #{f['session_id']}: {f['error']}")


def cmd_exercises(a, st, repo):
    reg = load_all_exercises(st, repo)
    print(f"{'Mã bài tập':<18} {'Nguồn':<10} {'Tín hiệu tách rep':<24} Tên bài tập")
    for code, spec in reg.items():
        src = "built-in" if spec.is_builtin else "custom"
        seg = f"{spec.segmentation.mode}:{spec.segmentation.signal}"
        print(f"{code:<18} {src:<10} {seg:<24} {spec.name}")


def cmd_exercise_add(a, st, repo):
    p = Path(a.file)
    if not p.exists():
        sys.exit(f"Không tìm thấy file: {a.file}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml  # type: ignore
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    try:
        spec = save_custom_exercise(data, st, repo)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Lỗi đặc tả bài tập: {e}")
    print(f"Đã lưu bài tập '{spec.code}' ({spec.name}).")


def cmd_exercise_delete(a, st, repo):
    try:
        ok = delete_custom_exercise(a.code, st, repo)
    except ValueError as e:
        sys.exit(str(e))
    if not ok:
        sys.exit(f"Không tìm thấy bài tập tự tạo '{a.code}'.")
    print(f"Đã xóa bài tập '{a.code}'.")


def cmd_exercise_from_video(a, st, repo):
    from .pose import extract

    existing = None
    if a.append:
        try:
            existing = get_exercise(a.code, st, repo)
        except KeyError:
            existing = None

    use_3d = False if a.no_3d else st.use_3d
    ctxs = []
    for vpath in a.videos:
        seq = extract(
            vpath,
            a.model or st.pose_model,
            st.cache_dir,
            use_mask=False,
            show=False,
            track_barbell=True,
            use_3d=use_3d,
            track_hands=False,
        )
        ctxs.append(_extract_signals(seq, height_cm=a.height, use_3d=use_3d))

    try:
        spec, summary = build_reference_spec(
            ctxs,
            code=a.code,
            name=a.name,
            description=a.description or "",
            signal_override=a.signal,
            mode_override=a.mode,
            existing_spec=existing,
        )
        saved = save_custom_exercise(spec.to_dict(), st, repo)
    except (AnalysisError, ValueError) as e:
        sys.exit(f"Không học được bài tập từ video mẫu: {e}")

    print(f"Đã học & lưu bài tập '{saved.code}' ({saved.name})!")
    print(f"  Tách rep tự động : {summary['segmentation']['mode']}:{summary['segmentation']['signal']} (ngưỡng min_range={summary['segmentation']['min_range']:.1f})")
    print(f"  Tổng rep mẫu (DTW): {summary['n_reference_reps']} rep")
    print(f"  Khớp hoạt động    : {', '.join(summary['active_signals'])}")


def cmd_demo(a, st, repo):
    from .synthetic import make_demo_sequence, simulated_coach

    try:
        get_exercise(a.exercise, st, repo)
    except KeyError as e:
        sys.exit(str(e))
    rng = np.random.default_rng(a.seed)
    print(f"CẢNH BÁO: dữ liệu mô phỏng [{a.exercise}], chỉ để thử vòng lặp. 'is_demo=1' bị loại khỏi huấn luyện mặc định.")
    for i in range(a.sessions):
        seq = make_demo_sequence(a.exercise, rng)
        view = process_session(
            repo, st, seq, a.athlete, f"Mô phỏng ({a.exercise})", 175.0,
            source_type="synthetic", source_ref=f"demo-{a.exercise}-{i}",
            exercise=a.exercise, is_demo=True,
        )
        if a.with_labels:
            for r in view["reps"]:
                score, flags = simulated_coach(r, rng)
                repo.add_label(r["rep_id"], "simulated-coach", score, flags)
        print(
            f"  buổi #{view['session']['session_id']} [{a.exercise}]: {len(view['reps'])} rep, "
            f"điểm TB {view['session']['avg_score']:.0f}"
        )


def cmd_sessions(a, st, repo):
    rows = repo.list_sessions(a.athlete, a.limit, exercise_code=a.exercise)
    if not rows:
        print("Chưa có buổi tập nào.")
        return
    print(f"{'ID':>5}  {'Người tập':<14}{'Bài tập':<13}{'Thời gian':<20}{'Rep':>4}{'Điểm':>6}{'BLOB':>6}{'Model':>7}")
    for r in rows:
        print(
            f"{r['session_id']:>5}  {r['username']:<14}{r['exercise_code']:<13}"
            f"{str(r['recorded_at'])[:19]:<20}{r['n_reps']:>4}"
            f"{(r['avg_score'] or 0):>6.0f}{('co' if r.get('has_pose') else '-'):>6}"
            f"{str(r['model_id'] or '-'):>7}"
        )


def cmd_report(a, st, repo):
    view = repo.load_session(a.session)
    if not view:
        sys.exit(f"Không có buổi tập #{a.session}")
    _show(view, a.out, st, repo)


def cmd_history(a, st, repo):
    rows = repo.history(a.athlete, exercise_code=a.exercise)
    if not rows:
        sys.exit("Chưa có dữ liệu cho người tập này.")
    print(f"{'Buổi':>5}  {'Bài tập':<13}{'Thời gian':<20}{'Điểm TB':>8}{'Tốc độ TB':>11}{'Giảm tốc':>10}")
    for r in rows:
        sp = r["avg_speed"]
        print(
            f"{r['session_id']:>5}  {r['exercise_code']:<13}{str(r['recorded_at'])[:19]:<20}"
            f"{r['avg_score'] or 0:>8.0f}{(f'{sp:.2f} m/s' if sp else '-'):>11}"
            f"{(r['speed_drop_pct'] or 0):>9.0f}%"
        )


def cmd_label(a, st, repo):
    view = repo.load_session(a.session)
    if not view:
        sys.exit(f"Không có buổi tập #{a.session}")
    spec = get_exercise(view["session"]["exercise_code"], st, repo)
    keys = spec.flag_keys()
    check_map = spec.check_by_key()
    print(f"Gán nhãn buổi #{a.session} [{spec.name}] với tư cách '{a.labeler}'. Gõ q để thoát.\n")
    for r in view["reps"]:
        print(f"--- Rep {r['rep_no']} | điểm máy: {r['final_score']:.0f}")
        for i, k in enumerate(keys, 1):
            c = check_map[k]
            v = r.get(k)
            print(f"  {i}. {c.label:<44} {c.format_value(float(v)) if v is not None else '-':<12} [{r['status'].get(k, '-')}]")
        s = input("Điểm của bạn 0-100 (Enter = bỏ qua rep này): ").strip()
        if s.lower() == "q":
            break
        if not s:
            continue
        try:
            score = float(s)
            assert 0 <= score <= 100
        except (ValueError, AssertionError):
            print("Điểm không hợp lệ, bỏ qua rep.")
            continue
        f = input("Số thứ tự các hạng mục CẦN SỬA (vd 1,3; Enter = không có): ").strip()
        chosen = {int(x) for x in f.replace(" ", "").split(",") if x.isdigit()}
        repo.add_label(r["rep_id"], a.labeler, score, {k: (i in chosen) for i, k in enumerate(keys, 1)})
        print("  đã lưu nhãn.")


def cmd_export_labels(a, st, repo):
    rows = repo.unlabeled_reps(a.labeler) if a.only_unlabeled else None
    if rows is None:
        rows = []
        for s in repo.list_sessions(None, 100000):
            ex = s["exercise_code"]
            for rep_row in repo.load_session(s["session_id"])["reps"]:
                rep_row["exercise_code"] = ex
                rows.append(rep_row)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rep_id", "session_id", "exercise_code", "rep_no", *REP_METRICS, "rule_score", "score", "flags"])
        for r in rows:
            w.writerow([
                r["rep_id"], r["session_id"], r.get("exercise_code", "push_press"), r["rep_no"],
                *[r.get(m) for m in REP_METRICS], r["rule_score"], "", "",
            ])
    print(f"Đã xuất {len(rows)} rep ra {a.out}. Điền cột 'score' (0-100) và 'flags' (cách nhau ';'), rồi chạy `gympt label-import`.")


def cmd_label_import(a, st, repo):
    reg = load_all_exercises(st, repo)
    valid_by_ex = {code: set(spec.flag_keys()) for code, spec in reg.items()}
    all_valid = {k for s in valid_by_ex.values() for k in s}
    n = 0
    with open(a.file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not (row.get("score") or "").strip():
                continue
            score = float(row["score"])
            if not 0 <= score <= 100:
                sys.exit(f"Điểm ngoài khoảng 0-100 ở rep_id={row['rep_id']}")
            ex = (row.get("exercise_code") or "").strip().lower()
            allowed = valid_by_ex.get(ex, all_valid)
            chosen = {x.strip() for x in (row.get("flags") or "").split(";") if x.strip()}
            bad = chosen - allowed
            if bad:
                sys.exit(f"Mã lỗi không hợp lệ {bad} ở rep_id={row['rep_id']}")
            repo.add_label(int(row["rep_id"]), a.labeler, score, {k: k in chosen for k in allowed})
            n += 1
    print(f"Đã nhập {n} nhãn.")


def cmd_train(a, st, repo):
    from .ml import TrainingError, train

    try:
        m = train(repo, st, exercise_code=a.exercise, include_demo=a.include_demo, force=a.force)
    except (TrainingError, KeyError) as e:
        sys.exit(str(e))
    print(f"\nKẾT QUẢ HUẤN LUYỆN [{m['exercise_code']}]")
    print(f"  Dữ liệu       : {m['n_reps']} rep / {m['n_sessions']} buổi, trong đó {m['n_coach_reps']} rep có nhãn HLV")
    print(f"  Kiểm định     : {'có (tách theo buổi tập)' if m['validated'] else 'KHÔNG (quá ít buổi tập)'}")
    if "mae_all" in m:
        print(f"  MAE điểm (tất cả nhãn)      : {m['mae_all']:.2f}")
        print(f"  F1 cờ lỗi (macro)           : {m['f1_flags_macro']:.2f}")
    if "mae_coach" in m:
        print(f"  MAE so với HLV: mô hình {m['mae_coach']:.2f}  vs  bộ luật {m['rule_baseline_mae_coach']:.2f}")
    if "champion_metric" in m:
        print(f"  Mô hình đang chạy (champion): {m['champion_metric']:.2f}")
    print(f"  Hệ số trộn alpha            : {m['alpha']:.2f}"
          + ("  (0 = điểm vẫn do bộ luật quyết định)" if m["alpha"] == 0 else ""))
    print("  Đặc trưng quan trọng nhất   : " + ", ".join(f"{n}={v}" for n, v in m["top_features"][:5]))
    print(f"  Lưu thành model_id={m['model_id']}  ->  {'ĐÃ KÍCH HOẠT' if m['promoted'] else 'chưa kích hoạt'}")


def cmd_models(a, st, repo):
    rows = repo.list_models(exercise_code=a.exercise)
    if not rows:
        print("Chưa có mô hình nào. Chạy `gympt train`.")
        return
    print(f"{'ID':>4} {'Bài tập':<13} {'Ver':>4} {'Active':>7} {'Valid':>6} {'Rep':>6} {'HLV':>5} {'Alpha':>6}  Tạo lúc")
    for r in rows:
        print(
            f"{r['model_id']:>4} {r['exercise_code']:<13} {r['version_no']:>4} "
            f"{'*' if r['is_active'] else '':>7} {'yes' if r['validated'] else 'no':>6} "
            f"{r['n_reps']:>6} {r['n_coach_reps']:>5} {(r['alpha'] or 0):>6.2f}  {str(r['created_at'])[:19]}"
        )


def cmd_activate(a, st, repo):
    repo.set_active_model(a.model_id)
    print(f"Đã kích hoạt model_id={a.model_id}.")


def cmd_stats(a, st, repo):
    print(json.dumps(repo.stats(), indent=2, ensure_ascii=False))


def cmd_serve(a, st, repo):
    import uvicorn
    from .web import create_app

    print(f"Khởi động Gym PT AI Web UI & API tại http://{a.host}:{a.port} (Swagger: /docs)")
    app = create_app(st)
    uvicorn.run(app, host=a.host, port=a.port, log_level="debug" if a.verbose else "info")


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gympt", description="Gym PT AI: phân tích đa bài tập 3D, Web UI, API & ML liên tục")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(fn=fn)
        return sp

    add("init-db", cmd_init_db, "tạo/cập nhật bảng trong CSDL")

    sp = add("analyze", cmd_analyze, "phân tích webcam/video và lưu vào CSDL")
    sp.add_argument("--athlete", required=True, help="tên đăng nhập người tập (vd nguyen)")
    sp.add_argument("--name", help="họ tên hiển thị")
    sp.add_argument("--height", type=float, help="chiều cao cm (lần sau tự lấy từ CSDL)")
    sp.add_argument("--exercise", default="push_press", help="mã bài tập (push_press, squat, deadlift, bench_press...)")
    sp.add_argument("--source", default="0", help="chỉ số webcam hoặc đường dẫn video")
    sp.add_argument("--model", choices=["lite", "full", "heavy"], help="độ nặng mô hình pose")
    sp.add_argument("--show", action="store_true")
    sp.add_argument("--no-mask", action="store_true", help="tắt đo ưỡn lưng bằng mặt nạ phân đoạn")
    sp.add_argument("--no-3d", action="store_true", help="chỉ dùng góc 2D pixel, tắt 3D world landmarks")
    sp.add_argument("--no-bar-track", action="store_true", help="tắt theo dõi đầu thanh tạ, xấp xỉ bằng cổ tay")
    sp.add_argument("--plate-mm", type=float, default=None, help="đường kính đĩa tạ chuẩn (mm, mặc định 450)")
    sp.add_argument("--no-save", action="store_true", help="chỉ phân tích, không ghi CSDL")
    sp.add_argument("--no-auto-train", action="store_true", help="không tự huấn luyện ngầm sau khi lưu set")
    sp.add_argument("--max-seconds", type=float, default=0)
    sp.add_argument("--notes")
    sp.add_argument("--out", help="lưu thêm báo cáo HTML")

    sp = add("reanalyze", cmd_reanalyze, "phân tích lại một buổi tập từ SESSION_POSE BLOB đã lưu")
    sp.add_argument("--session", type=int, required=True)
    sp.add_argument("--exercise", help="đổi sang mã bài tập khác nếu muốn")
    sp.add_argument("--height", type=float, help="cập nhật chiều cao cm khi tính lại")
    sp.add_argument("--no-3d", action="store_true")
    sp.add_argument("--out", help="lưu thêm báo cáo HTML")

    sp = add("reanalyze-all", cmd_reanalyze_all, "phân tích lại hàng loạt các buổi tập có SESSION_POSE BLOB")
    sp.add_argument("--exercise", help="chỉ phân tích lại các buổi của bài tập này")
    sp.add_argument("--no-3d", action="store_true")

    add("exercises", cmd_exercises, "liệt kê các bài tập hỗ trợ (built-in & tự tạo)")
    sp = add("exercise-add", cmd_exercise_add, "thêm hoặc cập nhật bài tập mới từ file JSON/YAML")
    sp.add_argument("file", help="đường dẫn file .json hoặc .yaml")
    sp = add("exercise-from-video", cmd_exercise_from_video, "tự học bài tập mới từ 1 hoặc nhiều video mẫu chuẩn (Hướng 1 DTW)")
    sp.add_argument("videos", nargs="+", help="đường dẫn video mẫu (YouTube tải về hoặc tự quay)")
    sp.add_argument("--code", required=True, help="mã bài tập mới (vd: bulgarian_split_squat)")
    sp.add_argument("--name", required=True, help="tên hiển thị")
    sp.add_argument("--description", default="")
    sp.add_argument("--height", type=float, default=170.0)
    sp.add_argument("--signal", help="ép tín hiệu tách rep (mặc định: tự động)")
    sp.add_argument("--mode", choices=["down_up", "up_down"], help="ép chiều chuyển động (mặc định: tự động)")
    sp.add_argument("--model", choices=["lite", "full", "heavy"])
    sp.add_argument("--no-3d", action="store_true")
    sp.add_argument("--append", action="store_true", help="gộp thêm rep mẫu vào bài tập đã có")
    sp = add("exercise-delete", cmd_exercise_delete, "xóa một bài tập tự tạo")
    sp.add_argument("code", help="mã bài tập cần xóa")

    sp = add("demo", cmd_demo, "sinh buổi tập mô phỏng để thử vòng lặp (không cần camera)")
    sp.add_argument("--athlete", default="demo")
    sp.add_argument("--exercise", default="push_press")
    sp.add_argument("--sessions", type=int, default=12)
    sp.add_argument("--with-labels", action="store_true", help="thêm nhãn của HLV giả lập")
    sp.add_argument("--seed", type=int, default=7)

    sp = add("sessions", cmd_sessions, "liệt kê buổi tập")
    sp.add_argument("--athlete")
    sp.add_argument("--exercise")
    sp.add_argument("--limit", type=int, default=20)

    sp = add("report", cmd_report, "in lại báo cáo của một buổi tập")
    sp.add_argument("--session", type=int, required=True)
    sp.add_argument("--out")

    sp = add("history", cmd_history, "tiến bộ của một người tập theo thời gian")
    sp.add_argument("--athlete", required=True)
    sp.add_argument("--exercise")

    sp = add("label", cmd_label, "HLV gán nhãn (điểm + lỗi) tương tác cho một buổi tập")
    sp.add_argument("--session", type=int, required=True)
    sp.add_argument("--labeler", required=True, help="tên HLV")

    sp = add("export-labels", cmd_export_labels, "xuất CSV để HLV điền nhãn hàng loạt")
    sp.add_argument("--out", default="labels_template.csv")
    sp.add_argument("--only-unlabeled", action="store_true")
    sp.add_argument("--labeler", default="coach")

    sp = add("label-import", cmd_label_import, "nhập nhãn từ CSV đã điền")
    sp.add_argument("file")
    sp.add_argument("--labeler", required=True)

    sp = add("train", cmd_train, "huấn luyện lại mô hình từ toàn bộ dữ liệu trong CSDL")
    sp.add_argument("--exercise", default="push_press")
    sp.add_argument("--include-demo", action="store_true", help="gồm cả dữ liệu mô phỏng (chỉ để thử)")
    sp.add_argument("--force", action="store_true", help="kích hoạt dù chưa kiểm định/chưa vượt champion")

    sp = add("models", cmd_models, "danh sách phiên bản mô hình")
    sp.add_argument("--exercise")
    sp = add("activate", cmd_activate, "kích hoạt / rollback một phiên bản mô hình")
    sp.add_argument("model_id", type=int)
    add("stats", cmd_stats, "thống kê dữ liệu trong CSDL")

    sp = add("serve", cmd_serve, "chạy API Server FastAPI & Giao diện Web")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    settings = Settings.from_env()
    if args.cmd == "serve":
        args.fn(args, settings, None)
        return
    repo = open_repository(settings)
    try:
        if args.cmd != "init-db":
            try:
                repo.stats()
            except Exception:  # noqa: BLE001
                sys.exit("CSDL chưa có bảng. Chạy `gympt init-db` trước.")
        args.fn(args, settings, repo)
    finally:
        repo.close()


if __name__ == "__main__":
    main()
