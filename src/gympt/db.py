"""Lớp truy cập dữ liệu (Repository). Oracle là CSDL chính; SQLite dùng cho dev/test."""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import logging
import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .config import Settings

log = logging.getLogger(__name__)
SQL_DIR = Path(__file__).resolve().parent / "sql"

# Các cột số đo cố định trong bảng REP (cho push_press & chỉ số chung)
REP_METRICS = [
    "torso_dip", "dip_knee", "elbow_lockout", "knee_lockout", "arm_top", "bar_foot",
    "lean_top", "forearm_rack", "lumbar", "lowering", "peak_speed", "avg_speed", "speed_ratio",
]
_RESERVED_REP_KEYS = {"rep_id", "session_id", "rep_no", "t_top", "rule_score", "ml_score",
                      "final_score", "status", "ml_flags", "status_json", "metrics_json"}


def _py(v: Any) -> Any:
    """Chuyển numpy / NaN sang kiểu Python mà driver chấp nhận."""
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _json_load(s: Any) -> Any:
    if s is None or s == "":
        return None
    if isinstance(s, (bytes, bytearray)):
        s = s.decode("utf-8")
    return json.loads(s) if isinstance(s, str) else s


def _extra_metrics(r: dict[str, Any]) -> dict[str, Any]:
    return {
        k: _py(v)
        for k, v in r.items()
        if k not in _RESERVED_REP_KEYS and _py(v) is not None
    }


def _unpack_rep(r: dict[str, Any]) -> dict[str, Any]:
    extra = _json_load(r.pop("metrics_json", None)) or {}
    for k, v in extra.items():
        if r.get(k) is None:
            r[k] = v
    st = _json_load(r.pop("status_json", None)) or {}
    r["status"], r["ml_flags"] = st.get("rule", {}), st.get("ml", {})
    return r


class Repository:
    dialect = ""

    def __init__(self, conn: Any):
        self.conn = conn
        self._depth = 0

    def _prep(self, cur: Any, lobs: dict[str, str]) -> None: ...
    def _insert_id(self, table: str, id_col: str, values: dict, lobs: dict[str, str] | None = None) -> int:
        raise NotImplementedError
    def _ts(self, d: dt.datetime) -> Any:
        return d
    def init_schema(self) -> None:
        raise NotImplementedError

    @contextlib.contextmanager
    def tx(self) -> Iterator[None]:
        self._depth += 1
        try:
            yield
            if self._depth == 1:
                self.conn.commit()
        except Exception:
            if self._depth == 1:
                self.conn.rollback()
            raise
        finally:
            self._depth -= 1

    def _exec(self, sql: str, params: dict | None = None, lobs: dict[str, str] | None = None) -> int:
        cur = self.conn.cursor()
        try:
            self._prep(cur, lobs or {})
            cur.execute(sql, {k: _py(v) for k, v in (params or {}).items()})
            return cur.rowcount
        finally:
            cur.close()

    def _query(self, sql: str, params: dict | None = None) -> list[dict]:
        cur = self.conn.cursor()
        try:
            cur.execute(sql, {k: _py(v) for k, v in (params or {}).items()})
            cols = [d[0].lower() for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        finally:
            cur.close()

    def _upsert(self, table: str, keys: dict, values: dict, lobs: dict[str, str] | None = None) -> None:
        sets = ", ".join(f"{c} = :v_{c}" for c in values)
        where = " AND ".join(f"{c} = :k_{c}" for c in keys)
        params = {f"v_{c}": v for c, v in values.items()} | {f"k_{c}": v for c, v in keys.items()}
        lob_map = {f"v_{c}": t for c, t in (lobs or {}).items()}
        if self._exec(f"UPDATE {table} SET {sets} WHERE {where}", params, lob_map) == 0:
            self._insert_id_noreturn(table, keys | values, lobs)

    def _insert_id_noreturn(self, table: str, values: dict, lobs: dict[str, str] | None = None) -> None:
        cols = list(values)
        sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(':' + c for c in cols)})"
        self._exec(sql, values, lobs)

    def close(self) -> None:
        self.conn.close()

    # ----- athlete & daily log (cardio / steps / calo) -----
    def upsert_athlete(self, username: str, full_name: str | None = None,
                       height_cm: float | None = None, is_demo: bool = False) -> dict:
        username = username.strip().lower()
        rows = self._query(
            "SELECT athlete_id, username, full_name, height_cm, weight_kg, body_fat_pct, age, sex, goal, "
            "target_deficit_kcal, metabolism_factor, is_demo FROM athlete WHERE username = :u",
            {"u": username},
        )
        with self.tx():
            if rows:
                a = rows[0]
                if (full_name and full_name != a["full_name"]) or (height_cm and height_cm != a["height_cm"]):
                    self._exec("UPDATE athlete SET full_name = :n, height_cm = :h WHERE athlete_id = :i",
                               {"n": full_name or a["full_name"], "h": height_cm or a["height_cm"],
                                "i": a["athlete_id"]})
                    a = {**a, "full_name": full_name or a["full_name"], "height_cm": height_cm or a["height_cm"]}
                return a
            aid = self._insert_id("athlete", "athlete_id", {
                "username": username, "full_name": full_name, "height_cm": height_cm,
                "is_demo": 1 if is_demo else 0})
        return {"athlete_id": aid, "username": username, "full_name": full_name,
                "height_cm": height_cm, "weight_kg": None, "body_fat_pct": None, "age": None, "sex": None,
                "goal": "cut", "target_deficit_kcal": 400.0, "metabolism_factor": 1.0,
                "is_demo": 1 if is_demo else 0}

    def list_athletes(self, include_demo: bool = False) -> list[dict]:
        return self._query(
            "SELECT athlete_id, username, full_name, height_cm, weight_kg, body_fat_pct, age, sex, goal, "
            "target_deficit_kcal, metabolism_factor, is_demo FROM athlete "
            "WHERE (:inc = 1 OR is_demo = 0) ORDER BY username",
            {"inc": 1 if include_demo else 0},
        )

    def get_athlete_profile(self, username: str) -> dict | None:
        rows = self._query(
            "SELECT athlete_id, username, full_name, height_cm, weight_kg, body_fat_pct, age, sex, goal, "
            "target_deficit_kcal, metabolism_factor, is_demo FROM athlete WHERE username = :u",
            {"u": username.strip().lower()},
        )
        return rows[0] if rows else None

    def upsert_athlete_profile(self, username: str, profile: dict[str, Any]) -> dict:
        a = self.upsert_athlete(username, profile.get("full_name"), profile.get("height_cm"))
        fields = {
            k: profile[k]
            for k in ("full_name", "height_cm", "weight_kg", "body_fat_pct", "age", "sex",
                      "goal", "target_deficit_kcal", "metabolism_factor")
            if k in profile and profile[k] is not None
        }
        if fields:
            sets = ", ".join(f"{c} = :{c}" for c in fields)
            with self.tx():
                self._exec(f"UPDATE athlete SET {sets} WHERE athlete_id = :aid", fields | {"aid": a["athlete_id"]})
        return self.get_athlete_profile(username) or a

    def upsert_daily_log(self, username: str, log_date: str, data: dict[str, Any]) -> dict:
        a = self.upsert_athlete(username)
        aid = a["athlete_id"]
        vals = {
            "steps": int(data.get("steps") or 0),
            "cardio_minutes": float(data.get("cardio_minutes") or 0.0),
            "cardio_type": str(data.get("cardio_type") or "brisk_walk"),
            "calories_in": data.get("calories_in"),
            "weight_kg": data.get("weight_kg"),
            "watch_active_kcal": data.get("watch_active_kcal"),
            "avg_hr": data.get("avg_hr"),
            "notes": (data.get("notes") or "")[:500] or None,
        }
        with self.tx():
            self._upsert("daily_log", {"athlete_id": aid, "log_date": log_date}, vals)
            if vals["weight_kg"] is not None:
                self._exec("UPDATE athlete SET weight_kg = :w WHERE athlete_id = :aid",
                           {"w": vals["weight_kg"], "aid": aid})
        rows = self._query(
            "SELECT * FROM daily_log WHERE athlete_id = :aid AND log_date = :d",
            {"aid": aid, "d": log_date},
        )
        return rows[0]

    def list_daily_logs(self, username: str, limit: int = 30) -> list[dict]:
        rows = self._query(
            "SELECT d.* FROM daily_log d JOIN athlete a ON a.athlete_id = d.athlete_id "
            "WHERE a.username = :u ORDER BY d.log_date DESC",
            {"u": username.strip().lower()},
        )
        return rows[:limit]

    def sessions_on_date(self, username: str, log_date: str) -> list[dict]:
        rows = self._query(
            "SELECT s.session_id, s.exercise_code, s.recorded_at, s.fps, s.frames, s.avg_score, "
            "(SELECT COUNT(*) FROM rep r WHERE r.session_id = s.session_id) AS n_reps "
            "FROM training_session s JOIN athlete a ON a.athlete_id = s.athlete_id "
            "WHERE a.username = :u ORDER BY s.session_id DESC",
            {"u": username.strip().lower()},
        )
        return [r for r in rows if str(r["recorded_at"])[:10] == log_date]

    # ----- user accounts (đăng ký / duyệt / 1 người 1 tài khoản / reset pass) -----
    def create_user_account(self, username: str, email: str, password_hash: str, profile: dict[str, Any]) -> dict:
        u = username.strip().lower()
        em = email.strip().lower()
        now = self._ts(dt.datetime.now().replace(microsecond=0))
        with self.tx():
            a = self.upsert_athlete_profile(u, {
                "full_name": profile.get("full_name"),
                "height_cm": profile.get("height_cm"),
                "weight_kg": profile.get("weight_kg"),
                "age": profile.get("age"),
                "sex": profile.get("sex"),
                "goal": profile.get("goal") or "cut",
            })
            uid = self._insert_id("user_account", "user_id", {
                "athlete_id": a["athlete_id"],
                "username": u,
                "email": em,
                "password_hash": password_hash,
                "status": "pending",
                "login_count": 0,
                "created_at": now,
            })
        return self.get_user_by_id(uid)  # type: ignore[return-value]

    def _user_base_sql(self) -> str:
        return (
            "SELECT u.*, a.full_name, a.height_cm, a.weight_kg, a.body_fat_pct, a.age, a.sex, a.goal, "
            "a.target_deficit_kcal, a.metabolism_factor "
            "FROM user_account u JOIN athlete a ON a.athlete_id = u.athlete_id "
        )

    def get_user_by_id(self, user_id: int) -> dict | None:
        rows = self._query(self._user_base_sql() + "WHERE u.user_id = :i", {"i": user_id})
        return rows[0] if rows else None

    def get_user_by_username(self, username: str) -> dict | None:
        rows = self._query(self._user_base_sql() + "WHERE u.username = :u", {"u": username.strip().lower()})
        return rows[0] if rows else None

    def get_user_by_email(self, email: str) -> dict | None:
        rows = self._query(self._user_base_sql() + "WHERE u.email = :e", {"e": email.strip().lower()})
        return rows[0] if rows else None

    def get_user_by_token(self, token: str) -> dict | None:
        if not token:
            return None
        rows = self._query(self._user_base_sql() + "WHERE u.active_session_token = :t", {"t": token})
        return rows[0] if rows else None

    def set_user_session_token(self, user_id: int, token: str, when: dt.datetime) -> None:
        ts = self._ts(when)
        with self.tx():
            self._exec(
                "UPDATE user_account SET active_session_token = :t, active_session_at = :ts, "
                "last_login_at = :ts, login_count = COALESCE(login_count, 0) + 1 WHERE user_id = :i",
                {"t": token, "ts": ts, "i": user_id},
            )

    def clear_user_session_token(self, user_id: int) -> None:
        with self.tx():
            self._exec(
                "UPDATE user_account SET active_session_token = NULL, active_session_at = NULL WHERE user_id = :i",
                {"i": user_id},
            )

    def set_user_status(self, user_id: int, status: str, approved_by: str | None = None) -> dict | None:
        now = self._ts(dt.datetime.now().replace(microsecond=0))
        with self.tx():
            if status == "approved":
                self._exec(
                    "UPDATE user_account SET status = :s, approved_by = :ab, approved_at = :aa WHERE user_id = :i",
                    {"s": status, "ab": approved_by or "admin", "aa": now, "i": user_id},
                )
            else:
                self._exec(
                    "UPDATE user_account SET status = :s, active_session_token = NULL, active_session_at = NULL "
                    "WHERE user_id = :i",
                    {"s": status, "i": user_id},
                )
        return self.get_user_by_id(user_id)

    def set_password_reset(self, user_id: int, code_hash: str, expires_at: dt.datetime, plain_code: str | None = None) -> None:
        with self.tx():
            self._exec(
                "UPDATE user_account SET reset_code_hash = :ch, reset_expires_at = :ex, reset_code_plain = :pc "
                "WHERE user_id = :i",
                {"ch": code_hash, "ex": self._ts(expires_at), "pc": plain_code, "i": user_id},
            )

    def update_user_password(self, user_id: int, new_password_hash: str) -> None:
        with self.tx():
            self._exec(
                "UPDATE user_account SET password_hash = :ph, reset_code_hash = NULL, reset_expires_at = NULL, "
                "reset_code_plain = NULL, active_session_token = NULL, active_session_at = NULL WHERE user_id = :i",
                {"ph": new_password_hash, "i": user_id},
            )

    def list_admin_users_full(self) -> dict[str, Any]:
        """Tổng hợp toàn bộ tài khoản đăng ký, trạng thái duyệt, phiên online, buổi tập, calo & tiến độ cho Admin."""
        users = self._query(self._user_base_sql() + "ORDER BY u.user_id DESC")
        sess_all = self.list_sessions(limit=5000)
        logs_all = self._query(
            "SELECT d.*, a.username FROM daily_log d JOIN athlete a ON a.athlete_id = d.athlete_id "
            "ORDER BY d.log_date DESC"
        )
        sess_by_u: dict[str, list[dict]] = {}
        for s in sess_all:
            sess_by_u.setdefault(s["username"], []).append(s)
        logs_by_u: dict[str, list[dict]] = {}
        for l in logs_all:
            logs_by_u.setdefault(l["username"], []).append(l)

        now = dt.datetime.now().replace(microsecond=0)
        out = []
        pending_cnt = approved_cnt = online_cnt = total_sessions_all = 0
        total_watch_kcal_all = 0.0

        for u in users:
            uname = u["username"]
            s_rows = sess_by_u.get(uname, [])
            l_rows = logs_by_u.get(uname, [])
            scores = [float(r["avg_score"]) for r in s_rows if r.get("avg_score") is not None]
            tot_reps = sum(int(r.get("n_reps") or 0) for r in s_rows)
            tot_vol = sum(
                float(r["load_kg"]) * int(r.get("n_reps") or 0)
                for r in s_rows if r.get("load_kg") is not None
            )
            tot_steps = sum(int(l.get("steps") or 0) for l in l_rows)
            tot_cardio = sum(float(l.get("cardio_minutes") or 0.0) for l in l_rows)
            tot_watch_kcal = sum(float(l.get("watch_active_kcal") or 0.0) for l in l_rows)
            latest_log = l_rows[0] if l_rows else None

            tok = u.get("active_session_token")
            online = False
            if tok:
                try:
                    sat = dt.datetime.fromisoformat(str(u.get("active_session_at") or "")[:19])
                    online = (now - sat) < dt.timedelta(hours=24)
                except ValueError:
                    online = True

            reset_active = False
            if u.get("reset_code_plain") and u.get("reset_expires_at"):
                try:
                    exp = dt.datetime.fromisoformat(str(u["reset_expires_at"])[:19])
                    reset_active = now <= exp
                except ValueError:
                    reset_active = False

            st = u.get("status", "pending")
            if st == "pending":
                pending_cnt += 1
            elif st == "approved":
                approved_cnt += 1
            if online:
                online_cnt += 1
            total_sessions_all += len(s_rows)
            total_watch_kcal_all += tot_watch_kcal

            out.append({
                "user_id": u["user_id"],
                "athlete_id": u["athlete_id"],
                "username": uname,
                "email": u["email"],
                "full_name": u.get("full_name"),
                "status": st,
                "is_online": online,
                "login_count": int(u.get("login_count") or 0),
                "last_login_at": str(u["last_login_at"])[:19] if u.get("last_login_at") else None,
                "approved_by": u.get("approved_by"),
                "approved_at": str(u["approved_at"])[:19] if u.get("approved_at") else None,
                "created_at": str(u["created_at"])[:19] if u.get("created_at") else None,
                "height_cm": u.get("height_cm"),
                "weight_kg": u.get("weight_kg"),
                "age": u.get("age"),
                "sex": u.get("sex"),
                "goal": u.get("goal"),
                "total_sessions": len(s_rows),
                "total_reps": tot_reps,
                "total_volume_kg": round(tot_vol, 1),
                "avg_score": round(float(np.mean(scores)), 1) if scores else None,
                "last_session_at": str(s_rows[0]["recorded_at"])[:19] if s_rows else None,
                "total_days_logged": len(l_rows),
                "total_steps": tot_steps,
                "total_cardio_min": round(tot_cardio, 1),
                "total_watch_kcal": round(tot_watch_kcal, 1),
                "latest_calories_in": latest_log.get("calories_in") if latest_log else None,
                "latest_log_date": latest_log.get("log_date") if latest_log else None,
                "reset_code_plain": u.get("reset_code_plain") if reset_active else None,
                "reset_expires_at": str(u["reset_expires_at"])[:19] if reset_active else None,
            })

        return {
            "summary": {
                "total_registered": len(out),
                "pending_count": pending_cnt,
                "approved_count": approved_cnt,
                "online_count": online_cnt,
                "total_sessions_all": total_sessions_all,
                "total_watch_kcal_all": round(total_watch_kcal_all, 1),
            },
            "users": out,
        }

    # ----- custom exercise definitions -----
    def list_custom_exercises(self) -> list[dict[str, Any]]:
        rows = self._query("SELECT spec_json FROM exercise_def ORDER BY exercise_code")
        out = []
        for r in rows:
            spec = _json_load(r["spec_json"])
            if isinstance(spec, dict):
                out.append(spec)
        return out

    def upsert_custom_exercise(self, code: str, name: str, spec: dict[str, Any]) -> None:
        with self.tx():
            self._upsert(
                "exercise_def",
                {"exercise_code": code},
                {"name": name, "spec_json": json.dumps(spec, ensure_ascii=False)},
                {"spec_json": "clob"},
            )

    def delete_custom_exercise(self, code: str) -> bool:
        with self.tx():
            n = self._exec("DELETE FROM exercise_def WHERE exercise_code = :c", {"c": code})
        return n > 0

    # ----- session / rep -----
    def _rep_values(self, sid: int, r: dict[str, Any]) -> dict[str, Any]:
        vals: dict[str, Any] = {
            "session_id": sid,
            "rep_no": r["rep_no"],
            "t_top": r.get("t_top"),
            "rule_score": r.get("rule_score"),
            "ml_score": r.get("ml_score"),
            "final_score": r.get("final_score"),
            "metrics_json": json.dumps(_extra_metrics(r), ensure_ascii=False),
            "status_json": json.dumps({"rule": r.get("status", {}), "ml": r.get("ml_flags", {})}, ensure_ascii=False),
        }
        for m in REP_METRICS:
            vals[m] = r.get(m)
        return vals

    def save_session(self, athlete_id: int, meta: dict, reps: list[dict], pose_blob: bytes | None) -> int:
        with self.tx():
            sid = self._insert_id("training_session", "session_id", {
                "athlete_id": athlete_id,
                "exercise_code": meta["exercise_code"],
                "source_type": meta.get("source_type"),
                "source_ref": (meta.get("source_ref") or "")[:500],
                "recorded_at": self._ts(meta["recorded_at"]),
                "height_cm": meta.get("height_cm"),
                "fps": meta.get("fps"), "frames": meta.get("frames"),
                "detection_rate": meta.get("detection_rate"), "side": meta.get("side"),
                "px_per_cm": meta.get("px_per_cm"), "variant": (meta.get("variant") or "")[:32] or None,
                "med_knee": meta.get("med_knee"), "speed_drop_pct": meta.get("speed_drop_pct"),
                "avg_score": meta.get("avg_score"), "rule_avg_score": meta.get("rule_avg_score"),
                "analyzer_version": meta.get("analyzer_version"), "model_id": meta.get("model_id"),
                "quality_json": json.dumps(meta.get("quality") or {}, ensure_ascii=False),
                "calibration_json": json.dumps(meta.get("calibration") or {}, ensure_ascii=False),
                "load_kg": meta.get("load_kg"),
                "rpe": meta.get("rpe"),
                "rest_sec": meta.get("rest_sec"),
                "session_goal": (meta.get("session_goal") or "")[:32] or None,
                "sleep_hours": meta.get("sleep_hours"),
                "energy_level": meta.get("energy_level"),
                "pain_area": (meta.get("pain_area") or "")[:200] or None,
                "body_weight_kg": meta.get("body_weight_kg"),
                "workout_context_json": json.dumps(meta.get("workout_context") or {}, ensure_ascii=False),
                "notes": (meta.get("notes") or "")[:1000] or None,
            }, {"quality_json": "clob", "calibration_json": "clob", "workout_context_json": "clob"})
            for r in reps:
                vals = self._rep_values(sid, r)
                r["rep_id"] = self._insert_id("rep", "rep_id", vals, {"metrics_json": "clob", "status_json": "clob"})
            if pose_blob:
                self._exec("INSERT INTO session_pose (session_id, pose_blob) VALUES (:sid, :blob)",
                           {"sid": sid, "blob": pose_blob}, {"blob": "blob"})
        return sid

    def update_reanalyzed_session(self, session_id: int, meta: dict, reps: list[dict]) -> None:
        """Cập nhật buổi tập sau khi phân tích lại từ SESSION_POSE BLOB, giữ nguyên nhãn HLV ở các rep khớp rep_no."""
        with self.tx():
            self._exec(
                "UPDATE training_session SET exercise_code = :e, height_cm = :h, fps = :fps, frames = :fr, "
                "detection_rate = :dr, side = :side, px_per_cm = :px, variant = :var, med_knee = :mk, "
                "speed_drop_pct = :sd, avg_score = :avg, rule_avg_score = :ravg, analyzer_version = :av, "
                "model_id = :mid, quality_json = :qj, calibration_json = :cj WHERE session_id = :sid",
                {
                    "e": meta["exercise_code"],
                    "h": meta.get("height_cm"),
                    "fps": meta.get("fps"),
                    "fr": meta.get("frames"),
                    "dr": meta.get("detection_rate"),
                    "side": meta.get("side"),
                    "px": meta.get("px_per_cm"),
                    "var": (meta.get("variant") or "")[:32] or None,
                    "mk": meta.get("med_knee"),
                    "sd": meta.get("speed_drop_pct"),
                    "avg": meta.get("avg_score"),
                    "ravg": meta.get("rule_avg_score"),
                    "av": meta.get("analyzer_version"),
                    "mid": meta.get("model_id"),
                    "qj": json.dumps(meta.get("quality") or {}, ensure_ascii=False),
                    "cj": json.dumps(meta.get("calibration") or {}, ensure_ascii=False),
                    "sid": session_id,
                },
                {"qj": "clob", "cj": "clob"},
            )
            existing = {
                row["rep_no"]: row["rep_id"]
                for row in self._query("SELECT rep_id, rep_no FROM rep WHERE session_id = :sid", {"sid": session_id})
            }
            seen_rep_nos = set()
            for r in reps:
                rn = int(r["rep_no"])
                seen_rep_nos.add(rn)
                vals = self._rep_values(session_id, r)
                if rn in existing:
                    rid = existing[rn]
                    upd = {k: v for k, v in vals.items() if k not in ("session_id", "rep_no")}
                    sets = ", ".join(f"{c} = :v_{c}" for c in upd)
                    params = {f"v_{c}": v for c, v in upd.items()} | {"rid": rid}
                    self._exec(
                        f"UPDATE rep SET {sets} WHERE rep_id = :rid",
                        params,
                        {"v_metrics_json": "clob", "v_status_json": "clob"},
                    )
                    r["rep_id"] = rid
                else:
                    r["rep_id"] = self._insert_id(
                        "rep", "rep_id", vals, {"metrics_json": "clob", "status_json": "clob"}
                    )
            for rn, rid in existing.items():
                if rn not in seen_rep_nos:
                    self._exec("DELETE FROM rep WHERE rep_id = :rid", {"rid": rid})

    def update_session_context(self, session_id: int, ctx: dict[str, Any]) -> bool:
        """Cập nhật thông tin check-in & ghi chú buổi tập trong CSDL."""
        cur = self.load_session(session_id)
        if not cur:
            return False
        old_ctx = dict(cur["session"].get("workout_context") or {})
        merged = {**old_ctx, **{k: v for k, v in ctx.items() if v is not None}}
        notes = ctx.get("notes") if "notes" in ctx else cur["session"].get("notes")
        with self.tx():
            n = self._exec(
                "UPDATE training_session SET load_kg = :lk, rpe = :rp, rest_sec = :rs, "
                "session_goal = :sg, sleep_hours = :sl, energy_level = :en, pain_area = :pa, "
                "body_weight_kg = :bw, workout_context_json = :wc, notes = :nt "
                "WHERE session_id = :sid",
                {
                    "lk": merged.get("load_kg"),
                    "rp": merged.get("rpe"),
                    "rs": merged.get("rest_sec"),
                    "sg": (merged.get("session_goal") or "")[:32] or None,
                    "sl": merged.get("sleep_hours"),
                    "en": merged.get("energy_level"),
                    "pa": (merged.get("pain_area") or "")[:200] or None,
                    "bw": merged.get("body_weight_kg"),
                    "wc": json.dumps(merged, ensure_ascii=False),
                    "nt": (notes or "")[:1000] or None,
                    "sid": session_id,
                },
                {"wc": "clob"},
            )
            if merged.get("body_weight_kg") is not None:
                self._exec(
                    "UPDATE athlete SET weight_kg = :w WHERE athlete_id = :aid",
                    {"w": merged["body_weight_kg"], "aid": cur["session"]["athlete_id"]},
                )
        return n > 0

    def load_session(self, session_id: int) -> dict | None:
        rows = self._query(
            "SELECT s.*, a.username, a.full_name FROM training_session s "
            "JOIN athlete a ON a.athlete_id = s.athlete_id WHERE s.session_id = :i", {"i": session_id})
        if not rows:
            return None
        s = rows[0]
        s["quality"] = _json_load(s.pop("quality_json", None)) or {}
        s["calibration"] = _json_load(s.pop("calibration_json", None)) or {}
        s["workout_context"] = _json_load(s.pop("workout_context_json", None)) or {}
        reps = self._query("SELECT * FROM rep WHERE session_id = :i ORDER BY rep_no", {"i": session_id})
        for r in reps:
            _unpack_rep(r)
        view = {"session": s, "reps": reps, "previous": None}
        prev = self._query(
            "SELECT session_id, avg_score, recorded_at FROM training_session "
            "WHERE athlete_id = :a AND exercise_code = :e AND session_id < :i ORDER BY session_id DESC",
            {"a": s["athlete_id"], "e": s["exercise_code"], "i": session_id})
        if prev:
            view["previous"] = prev[0]
        return view

    def get_pose(self, session_id: int) -> bytes | None:
        rows = self._query("SELECT pose_blob FROM session_pose WHERE session_id = :i", {"i": session_id})
        return bytes(rows[0]["pose_blob"]) if rows else None

    def list_session_ids_with_pose(self, exercise_code: str | None = None) -> list[int]:
        where, params = "", {}
        if exercise_code:
            where, params = "WHERE s.exercise_code = :e", {"e": exercise_code}
        rows = self._query(
            f"SELECT p.session_id FROM session_pose p "
            f"JOIN training_session s ON s.session_id = p.session_id {where} ORDER BY p.session_id",
            params,
        )
        return [int(r["session_id"]) for r in rows]

    def list_sessions(self, username: str | None = None, limit: int = 20,
                      exercise_code: str | None = None, query: str | None = None) -> list[dict]:
        clauses, params = [], {}
        if username:
            clauses.append("a.username = :u")
            params["u"] = username.strip().lower()
        if exercise_code:
            clauses.append("s.exercise_code = :e")
            params["e"] = exercise_code.strip().lower()
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._query(
            "SELECT s.session_id, a.username, a.full_name, s.exercise_code, s.source_type, s.recorded_at, "
            "s.avg_score, s.rule_avg_score, s.speed_drop_pct, s.model_id, s.variant, s.analyzer_version, "
            "s.load_kg, s.rpe, s.rest_sec, s.session_goal, s.sleep_hours, s.energy_level, "
            "s.pain_area, s.body_weight_kg, s.notes, "
            "(SELECT COUNT(*) FROM rep r WHERE r.session_id = s.session_id) AS n_reps, "
            "(SELECT AVG(r.avg_speed) FROM rep r WHERE r.session_id = s.session_id) AS avg_speed, "
            "(SELECT 1 FROM session_pose p WHERE p.session_id = s.session_id) AS has_pose "
            f"FROM training_session s JOIN athlete a ON a.athlete_id = s.athlete_id {where} "
            "ORDER BY s.session_id DESC", params)
        if query:
            ql = query.strip().lower()
            rows = [
                r for r in rows
                if ql in (r.get("username") or "").lower()
                or ql in (r.get("exercise_code") or "").lower()
                or ql in (r.get("notes") or "").lower()
                or ql in (r.get("pain_area") or "").lower()
                or ql in (r.get("session_goal") or "").lower()
            ]
        return rows[:limit]

    def history(self, username: str, exercise_code: str | None = None) -> list[dict]:
        where = "WHERE a.username = :u"
        params: dict[str, Any] = {"u": username.strip().lower()}
        if exercise_code:
            where += " AND s.exercise_code = :e"
            params["e"] = exercise_code.strip().lower()
        return self._query(
            "SELECT s.session_id, s.exercise_code, s.recorded_at, s.avg_score, s.speed_drop_pct, s.variant, "
            "s.load_kg, s.rpe, s.rest_sec, s.session_goal, s.sleep_hours, s.energy_level, "
            "s.pain_area, s.body_weight_kg, s.notes, "
            "(SELECT COUNT(*) FROM rep r WHERE r.session_id = s.session_id) AS n_reps, "
            "(SELECT AVG(r.avg_speed) FROM rep r WHERE r.session_id = s.session_id) AS avg_speed "
            "FROM training_session s JOIN athlete a ON a.athlete_id = s.athlete_id "
            f"{where} ORDER BY s.session_id", params)

    def admin_athletes_overview(self, include_demo: bool = False) -> list[dict]:
        """Tổng hợp thống kê tập luyện & thông số cơ thể của từng học viên cho giao diện Admin."""
        athletes = self.list_athletes(include_demo=include_demo)
        sess_all = self.list_sessions(limit=2000)
        by_user: dict[str, list[dict]] = {}
        for s in sess_all:
            by_user.setdefault(s["username"], []).append(s)
        out = []
        for a in athletes:
            rows = by_user.get(a["username"], [])
            scores = [float(r["avg_score"]) for r in rows if r.get("avg_score") is not None]
            tot_reps = sum(int(r.get("n_reps") or 0) for r in rows)
            tot_vol = sum(
                float(r["load_kg"]) * int(r.get("n_reps") or 0)
                for r in rows if r.get("load_kg") is not None
            )
            pain_cnt = sum(1 for r in rows if r.get("pain_area") and str(r["pain_area"]).lower() not in ("none", "không"))
            out.append({
                **a,
                "total_sessions": len(rows),
                "total_reps": tot_reps,
                "total_volume_kg": round(tot_vol, 1),
                "avg_score": round(float(np.mean(scores)), 1) if scores else None,
                "last_session_at": str(rows[0]["recorded_at"])[:19] if rows else None,
                "pain_flags": pain_cnt,
            })
        return out

    # ----- nhãn của huấn luyện viên -----
    def get_rep_exercise(self, rep_id: int) -> str | None:
        rows = self._query(
            "SELECT s.exercise_code FROM rep r JOIN training_session s ON s.session_id = r.session_id "
            "WHERE r.rep_id = :i",
            {"i": rep_id},
        )
        return str(rows[0]["exercise_code"]) if rows else None

    def add_label(self, rep_id: int, labeler: str, coach_score: float | None, flags: dict[str, bool] | None) -> None:
        with self.tx():
            self._upsert("rep_label", {"rep_id": rep_id, "labeler": labeler},
                         {"coach_score": coach_score,
                          "flags_json": json.dumps(flags) if flags is not None else None},
                         {"flags_json": "clob"})

    def unlabeled_reps(self, labeler: str) -> list[dict]:
        rows = self._query(
            "SELECT r.*, s.athlete_id, s.exercise_code FROM rep r JOIN training_session s ON s.session_id = r.session_id "
            "WHERE NOT EXISTS (SELECT 1 FROM rep_label l WHERE l.rep_id = r.rep_id AND l.labeler = :lb) "
            "ORDER BY r.session_id, r.rep_no", {"lb": labeler})
        return [_unpack_rep(r) for r in rows]

    def training_rows(self, include_demo: bool = False, exercise_code: str = "push_press") -> list[dict]:
        rows = self._query(
            "SELECT r.*, s.athlete_id, s.exercise_code FROM rep r JOIN training_session s ON s.session_id = r.session_id "
            "JOIN athlete a ON a.athlete_id = s.athlete_id "
            "WHERE (:inc = 1 OR a.is_demo = 0) AND s.exercise_code = :ex",
            {"inc": 1 if include_demo else 0, "ex": exercise_code})
        labels: dict[int, list[dict]] = {}
        for lb in self._query("SELECT rep_id, coach_score, flags_json FROM rep_label"):
            labels.setdefault(lb["rep_id"], []).append(lb)
        for r in rows:
            _unpack_rep(r)
            ls = labels.get(r["rep_id"], [])
            scores = [l["coach_score"] for l in ls if l["coach_score"] is not None]
            r["coach_score"] = float(np.mean(scores)) if scores else None
            fl = [_json_load(l["flags_json"]) for l in ls if l["flags_json"]]
            if fl:
                keys = {k for f in fl for k in f}
                r["coach_flags"] = {k: sum(bool(f.get(k)) for f in fl if k in f) * 2 >= sum(1 for f in fl if k in f)
                                    for k in keys}
            else:
                r["coach_flags"] = None
        return rows

    # ----- model registry -----
    def save_model(self, meta: dict, artifact: bytes) -> int:
        ex_code = meta.get("exercise_code", "push_press")
        with self.tx():
            cur = self._query("SELECT COALESCE(MAX(version_no), 0) AS v FROM model_version WHERE model_name = :n",
                              {"n": meta["model_name"]})
            version_no = int(cur[0]["v"]) + 1
            mid = self._insert_id("model_version", "model_id", {
                "model_name": meta["model_name"], "exercise_code": ex_code,
                "version_no": version_no, "algo": meta.get("algo"),
                "n_reps": meta.get("n_reps"), "n_coach_reps": meta.get("n_coach_reps"),
                "n_sessions": meta.get("n_sessions"), "alpha": meta.get("alpha"),
                "validated": 1 if meta.get("validated") else 0,
                "sha256": hashlib.sha256(artifact).hexdigest(),
                "metrics_json": json.dumps(meta.get("metrics", {})),
                "features_json": json.dumps(meta.get("features", [])),
                "artifact": artifact}, {"metrics_json": "clob", "features_json": "clob", "artifact": "blob"})
        return mid

    def set_active_model(self, model_id: int) -> None:
        with self.tx():
            rows = self._query("SELECT exercise_code FROM model_version WHERE model_id = :i", {"i": model_id})
            if not rows:
                raise ValueError(f"Không có model_id={model_id}")
            ex_code = rows[0]["exercise_code"]
            self._exec("UPDATE model_version SET is_active = 0 WHERE is_active = 1 AND exercise_code = :e",
                       {"e": ex_code})
            self._exec("UPDATE model_version SET is_active = 1 WHERE model_id = :i", {"i": model_id})

    def get_active_model(self, exercise_code: str = "push_press") -> dict | None:
        rows = self._query(
            "SELECT * FROM model_version WHERE is_active = 1 AND exercise_code = :e",
            {"e": exercise_code},
        )
        if not rows:
            return None
        m = rows[0]
        m["artifact"] = bytes(m["artifact"])
        m["metrics"] = _json_load(m.pop("metrics_json")) or {}
        return m

    def list_models(self, exercise_code: str | None = None) -> list[dict]:
        where, params = ("WHERE exercise_code = :e", {"e": exercise_code}) if exercise_code else ("", {})
        rows = self._query(
            "SELECT model_id, model_name, exercise_code, version_no, algo, n_reps, n_coach_reps, n_sessions, "
            f"alpha, is_active, validated, created_at, metrics_json FROM model_version {where} "
            "ORDER BY model_id DESC", params)
        for r in rows:
            r["metrics"] = _json_load(r.pop("metrics_json")) or {}
        return rows

    def stats(self) -> dict:
        q = lambda t: int(self._query(f"SELECT COUNT(*) AS n FROM {t}")[0]["n"])
        return {"athletes": q("athlete"), "sessions": q("training_session"), "reps": q("rep"),
                "labels": q("rep_label"), "models": q("model_version"),
                "poses": q("session_pose"),
                "labeled_reps": int(self._query("SELECT COUNT(DISTINCT rep_id) AS n FROM rep_label")[0]["n"])}


class SqliteRepository(Repository):
    dialect = "sqlite"

    def __init__(self, path: str):
        conn = sqlite3.connect(path, check_same_thread=False)
        conn.execute("PRAGMA foreign_keys = ON")
        super().__init__(conn)

    def _ts(self, d: dt.datetime) -> str:
        return d.isoformat(sep=" ", timespec="seconds")

    def _insert_id(self, table, id_col, values, lobs=None) -> int:
        cols = list(values)
        cur = self.conn.cursor()
        try:
            cur.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(':' + c for c in cols)})",
                        {k: _py(v) for k, v in values.items()})
            return int(cur.lastrowid)
        finally:
            cur.close()

    def init_schema(self) -> None:
        script = (SQL_DIR / "sqlite_schema.sql").read_text(encoding="utf-8")
        with self.tx():
            self.conn.executescript(script)
        self._migrate_existing()

    def _migrate_existing(self) -> None:
        alters = [
            "ALTER TABLE athlete ADD COLUMN weight_kg REAL",
            "ALTER TABLE athlete ADD COLUMN body_fat_pct REAL",
            "ALTER TABLE athlete ADD COLUMN age INTEGER",
            "ALTER TABLE athlete ADD COLUMN sex TEXT",
            "ALTER TABLE athlete ADD COLUMN goal TEXT DEFAULT 'cut'",
            "ALTER TABLE athlete ADD COLUMN target_deficit_kcal REAL DEFAULT 400",
            "ALTER TABLE athlete ADD COLUMN metabolism_factor REAL DEFAULT 1.0",
            "ALTER TABLE user_account ADD COLUMN reset_code_plain TEXT",
            "ALTER TABLE daily_log ADD COLUMN watch_active_kcal REAL",
            "ALTER TABLE daily_log ADD COLUMN avg_hr REAL",
            "ALTER TABLE model_version ADD COLUMN exercise_code TEXT DEFAULT 'push_press' NOT NULL",
            "ALTER TABLE training_session ADD COLUMN quality_json TEXT",
            "ALTER TABLE training_session ADD COLUMN calibration_json TEXT",
            "ALTER TABLE training_session ADD COLUMN load_kg REAL",
            "ALTER TABLE training_session ADD COLUMN rpe REAL",
            "ALTER TABLE training_session ADD COLUMN rest_sec INTEGER",
            "ALTER TABLE training_session ADD COLUMN session_goal TEXT",
            "ALTER TABLE training_session ADD COLUMN sleep_hours REAL",
            "ALTER TABLE training_session ADD COLUMN energy_level INTEGER",
            "ALTER TABLE training_session ADD COLUMN pain_area TEXT",
            "ALTER TABLE training_session ADD COLUMN body_weight_kg REAL",
            "ALTER TABLE training_session ADD COLUMN workout_context_json TEXT",
            "ALTER TABLE rep ADD COLUMN metrics_json TEXT",
        ]
        with self.tx():
            for sql in alters:
                try:
                    self.conn.execute(sql)
                except sqlite3.OperationalError:
                    pass


class OracleRepository(Repository):
    dialect = "oracle"

    def __init__(self, user: str, password: str, dsn: str):
        import oracledb
        oracledb.defaults.fetch_lobs = False
        self._odb = oracledb
        super().__init__(oracledb.connect(user=user, password=password, dsn=dsn))

    def _prep(self, cur, lobs):
        if lobs:
            cur.setinputsizes(**{k: (self._odb.DB_TYPE_CLOB if t == "clob" else self._odb.DB_TYPE_BLOB)
                                 for k, t in lobs.items()})

    def _insert_id(self, table, id_col, values, lobs=None) -> int:
        cols = list(values)
        sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(':' + c for c in cols)}) "
               f"RETURNING {id_col} INTO :new_id")
        cur = self.conn.cursor()
        try:
            self._prep(cur, lobs or {})
            out = cur.var(int)
            cur.execute(sql, {k: _py(v) for k, v in values.items()} | {"new_id": out})
            return int(out.getvalue()[0])
        finally:
            cur.close()

    def init_schema(self) -> None:
        text = (SQL_DIR / "oracle_schema.sql").read_text(encoding="utf-8")
        text = "\n".join(l for l in text.splitlines() if not l.strip().startswith("--"))
        for stmt in (s.strip() for s in re.split(r";\s*\n", text + "\n")):
            if not stmt:
                continue
            try:
                self._exec(stmt)
            except self._odb.DatabaseError as e:
                code = getattr(e.args[0], "code", None)
                if code in (955, 1408):
                    continue
                raise
        alters = [
            "ALTER TABLE athlete ADD (weight_kg NUMBER(5,1))",
            "ALTER TABLE athlete ADD (body_fat_pct NUMBER(4,1))",
            "ALTER TABLE athlete ADD (age NUMBER(3))",
            "ALTER TABLE athlete ADD (sex VARCHAR2(8 CHAR))",
            "ALTER TABLE athlete ADD (goal VARCHAR2(16 CHAR) DEFAULT 'cut')",
            "ALTER TABLE athlete ADD (target_deficit_kcal NUMBER DEFAULT 400)",
            "ALTER TABLE athlete ADD (metabolism_factor NUMBER DEFAULT 1.0)",
            "ALTER TABLE user_account ADD (reset_code_plain VARCHAR2(32 CHAR))",
            "ALTER TABLE daily_log ADD (watch_active_kcal NUMBER)",
            "ALTER TABLE daily_log ADD (avg_hr NUMBER)",
            "ALTER TABLE model_version ADD (exercise_code VARCHAR2(32 CHAR) DEFAULT 'push_press' NOT NULL)",
            "ALTER TABLE training_session ADD (quality_json CLOB CHECK (quality_json IS JSON))",
            "ALTER TABLE training_session ADD (calibration_json CLOB CHECK (calibration_json IS JSON))",
            "ALTER TABLE training_session ADD (load_kg NUMBER(6,2))",
            "ALTER TABLE training_session ADD (rpe NUMBER(4,1))",
            "ALTER TABLE training_session ADD (rest_sec NUMBER(5))",
            "ALTER TABLE training_session ADD (session_goal VARCHAR2(32 CHAR))",
            "ALTER TABLE training_session ADD (sleep_hours NUMBER(4,1))",
            "ALTER TABLE training_session ADD (energy_level NUMBER(2))",
            "ALTER TABLE training_session ADD (pain_area VARCHAR2(200 CHAR))",
            "ALTER TABLE training_session ADD (body_weight_kg NUMBER(5,1))",
            "ALTER TABLE training_session ADD (workout_context_json CLOB CHECK (workout_context_json IS JSON))",
            "ALTER TABLE rep ADD (metrics_json CLOB CHECK (metrics_json IS JSON))",
        ]
        for stmt in alters:
            try:
                self._exec(stmt)
            except self._odb.DatabaseError as e:
                code = getattr(e.args[0], "code", None)
                if code == 1430:  # ORA-01430: column being added already exists in table
                    continue
                raise
        self.conn.commit()


def open_repository(settings: Settings) -> Repository:
    if settings.backend == "oracle":
        if not (settings.oracle_user and settings.oracle_password):
            raise RuntimeError("Thiếu ORACLE_USER / ORACLE_PASSWORD trong môi trường hoặc file .env")
        log.info("Kết nối Oracle %s với user %s", settings.oracle_dsn, settings.oracle_user)
        return OracleRepository(settings.oracle_user, settings.oracle_password, settings.oracle_dsn)
    log.warning("Đang dùng SQLite (%s) - chỉ nên dùng để dev/test. Đặt ORACLE_DSN để dùng Oracle.",
                settings.sqlite_path)
    return SqliteRepository(settings.sqlite_path)
