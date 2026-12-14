"""Huấn luyện, đánh giá, đăng ký phiên bản và sử dụng mô hình học máy theo từng bài tập."""
from __future__ import annotations

import hashlib
import io
import logging
import warnings
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from .config import Settings
from .db import Repository
from .exercises import get_exercise
from .features import matrix

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", message="Skipping features without any observed values")
MIN_SESSIONS_FOR_VALIDATION = 5
MIN_COACH_REPS_FOR_BLEND = 30


class TrainingError(RuntimeError):
    pass


@dataclass
class ModelBundle:
    score_model: Pipeline
    flag_model: Pipeline | None
    features: list[str]
    flag_keys: list[str]
    alpha: float
    exercise_code: str = "push_press"
    meta: dict = field(default_factory=dict)

    def predict(self, reps: list[dict]) -> list[dict]:
        X = matrix(reps, self.features)
        scores = np.clip(self.score_model.predict(X), 0, 100)
        probs = self.flag_probs(X) if self.flag_model is not None else {k: np.zeros(len(reps)) for k in self.flag_keys}
        return [
            {"ml_score": float(scores[i]),
             "ml_flags": {k: float(probs[k][i]) for k in self.flag_keys}}
            for i in range(len(reps))
        ]

    def flag_probs(self, X: np.ndarray) -> dict[str, np.ndarray]:
        if self.flag_model is None or not self.flag_keys:
            return {}
        proba = self.flag_model.predict_proba(X)
        classes = self.flag_model[-1].classes_
        # Khi chỉ có 1 nhãn cờ lỗi, RandomForest trả về mảng 2D thay vì list of arrays
        if len(self.flag_keys) == 1 and not isinstance(proba, list):
            proba = [proba]
            classes = [classes]
        out = {}
        for j, k in enumerate(self.flag_keys):
            cl = list(classes[j])
            out[k] = proba[j][:, cl.index(1)] if 1 in cl else np.zeros(len(X))
        return out

    def predict_flags(self, X: np.ndarray, thr: float = 0.5) -> np.ndarray:
        if not self.flag_keys:
            return np.zeros((len(X), 0), dtype=int)
        p = self.flag_probs(X)
        return np.column_stack([(p[k] >= thr).astype(int) for k in self.flag_keys])


def _candidate_score_models(seed: int) -> list[tuple[str, Pipeline]]:
    return [
        ("GradientBoostingRegressor", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("reg", GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                              subsample=0.8, random_state=seed)),
        ])),
        ("HistGradientBoostingRegressor", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("reg", HistGradientBoostingRegressor(max_iter=250, max_depth=4, learning_rate=0.05,
                                                  min_samples_leaf=5, random_state=seed)),
        ])),
        ("ExtraTreesRegressor", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("reg", ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, random_state=seed, n_jobs=-1)),
        ])),
    ]


def _new_flag_model(seed: int) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed,
                                      class_weight="balanced_subsample", n_jobs=-1)),
    ])


def label_priority(rep: dict[str, Any]) -> dict[str, Any]:
    """Chấm độ ưu tiên (Active Learning) để gợi ý HLV chấm những rep giúp AI vượt bộ luật nhanh nhất."""
    reasons: list[str] = []
    score = 0.0
    st = rep.get("status") or {}
    n_bor = sum(1 for v in st.values() if v == "borderline")
    if n_bor:
        score += 18.0 * n_bor
        reasons.append(f"{n_bor} hạng mục ở vùng ranh giới")

    ml_s, rule_s = rep.get("ml_score"), rep.get("rule_score")
    if ml_s is not None and rule_s is not None:
        diff = abs(float(ml_s) - float(rule_s))
        if diff >= 5.0:
            score += diff * 2.2
            reasons.append(f"AI lệch bộ luật {diff:.0f} điểm")

    ml_flags = rep.get("ml_flags") or {}
    uncertain = [k for k, p in ml_flags.items() if 0.30 <= float(p) <= 0.70]
    if uncertain:
        score += 20.0 * min(3, len(uncertain))
        reasons.append(f"AI phân vân {len(uncertain)} lỗi")

    if not reasons:
        reasons.append("Rep chuẩn giúp cân bằng tập huấn luyện")
        score = 5.0
    return {"priority_score": round(score, 1), "reasons": reasons}


def prioritize_unlabeled(reps: list[dict[str, Any]], limit: int = 20) -> list[dict[str, Any]]:
    enriched = []
    for r in reps:
        p = label_priority(r)
        enriched.append({**r, **p})
    enriched.sort(key=lambda x: -x["priority_score"])
    return enriched[:limit]


def build_dataset(rows: list[dict], pseudo_weight: float, feature_names: list[str], flag_keys: list[str]):
    X = matrix(rows, feature_names)
    y = np.array([r["coach_score"] if r["coach_score"] is not None else r["rule_score"] for r in rows], float)
    is_coach = np.array([r["coach_score"] is not None for r in rows])
    w = np.where(is_coach, 1.0, pseudo_weight)
    Y = np.zeros((len(rows), len(flag_keys)), int)
    for i, r in enumerate(rows):
        cf = r.get("coach_flags") or {}
        for j, k in enumerate(flag_keys):
            Y[i, j] = int(cf[k]) if k in cf else int(r["status"].get(k, "ok") != "ok")
    groups = np.array([r["session_id"] for r in rows])
    rule = np.array([r["rule_score"] for r in rows], float)
    return X, y, w, Y, groups, is_coach, rule


def _fit_score_model(X, y, w, seed: int, algo_name: str | None = None) -> tuple[str, Pipeline]:
    cands = dict(_candidate_score_models(seed))
    name = algo_name if algo_name in cands else "GradientBoostingRegressor"
    sm = cands[name]
    sm.fit(X, y, reg__sample_weight=w)
    return name, sm


def _fit(X, y, w, Y, seed, algo_name: str | None = None) -> tuple[str, Pipeline, Pipeline | None]:
    name, sm = _fit_score_model(X, y, w, seed, algo_name=algo_name)
    fm: Pipeline | None = None
    if Y.shape[1] > 0:
        fm = _new_flag_model(seed)
        fm.fit(X, Y, rf__sample_weight=w)
    return name, sm, fm


def serialize(bundle: ModelBundle) -> bytes:
    buf = io.BytesIO()
    joblib.dump(bundle, buf, compress=3)
    return buf.getvalue()


def load_active(repo: Repository, exercise_code: str = "push_press") -> tuple[ModelBundle | None, int | None]:
    """Nạp mô hình đang active cho bài tập từ CSDL. Lỗi -> dùng bộ luật thuần."""
    m = repo.get_active_model(exercise_code)
    if not m:
        return None, None
    try:
        if m.get("sha256") and hashlib.sha256(m["artifact"]).hexdigest() != m["sha256"]:
            raise ValueError("sha256 không khớp, artifact bị thay đổi hoặc hỏng")
        bundle = joblib.load(io.BytesIO(m["artifact"]))
        return bundle, int(m["model_id"])
    except Exception as e:  # noqa: BLE001
        log.warning("Không nạp được mô hình #%s (%s). Dùng bộ luật thuần.", m.get("model_id"), e)
        return None, None


def train(
    repo: Repository,
    settings: Settings,
    exercise_code: str = "push_press",
    include_demo: bool = False,
    force: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    spec = get_exercise(exercise_code, settings, repo)
    feature_names = spec.ml_features()
    flag_keys = spec.flag_keys()
    model_name = f"{spec.code}-quality"

    rows = repo.training_rows(include_demo=include_demo, exercise_code=spec.code)
    if len(rows) < settings.min_train_reps:
        raise TrainingError(
            f"Chưa đủ dữ liệu cho '{spec.code}': có {len(rows)} rep, cần ≥ {settings.min_train_reps} "
            f"(đặt GYMPT_MIN_TRAIN_REPS để đổi)."
        )
    X, y, w, Y, groups, is_coach, rule = build_dataset(rows, settings.pseudo_weight, feature_names, flag_keys)
    n_sessions, n_coach = len(set(groups)), int(is_coach.sum())
    validated = n_sessions >= MIN_SESSIONS_FOR_VALIDATION
    metrics: dict[str, Any] = dict(
        exercise_code=spec.code,
        n_reps=len(rows),
        n_sessions=n_sessions,
        n_coach_reps=n_coach,
        validated=validated,
        pseudo_weight=settings.pseudo_weight,
    )
    champ_metric = None
    mae_coach = base_coach = None

    best_algo = "GradientBoostingRegressor"
    if validated:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(X, y, groups))
        fm_probe: Pipeline | None = None
        if Y.shape[1] > 0:
            fm_probe = _new_flag_model(seed)
            fm_probe.fit(X[tr], Y[tr], rf__sample_weight=w[tr])

        cm = is_coach[te]
        best_metric = 1e9
        best_pred = None
        cand_scores: dict[str, float] = {}
        for cname, cpipe in _candidate_score_models(seed):
            cpipe.fit(X[tr], y[tr], reg__sample_weight=w[tr])
            cpred = np.clip(cpipe.predict(X[te]), 0, 100)
            c_all = float(np.mean(np.abs(cpred - y[te])))
            c_key = float(np.mean(np.abs(cpred[cm] - y[te][cm]))) if cm.any() else c_all
            cand_scores[cname] = round(c_key, 3)
            if c_key < best_metric:
                best_metric = c_key
                best_algo = cname
                best_pred = cpred
                sm_val = cpipe

        assert best_pred is not None
        probe = ModelBundle(sm_val, fm_probe, feature_names, flag_keys, 0.0, exercise_code=spec.code)
        metrics["candidate_maes"] = cand_scores
        metrics["best_regressor"] = best_algo
        metrics["mae_all"] = float(np.mean(np.abs(best_pred - y[te])))
        metrics["f1_flags_macro"] = (
            float(f1_score(Y[te], probe.predict_flags(X[te]), average="macro", zero_division=0))
            if flag_keys else 0.0
        )
        if cm.any():
            mae_coach = float(np.mean(np.abs(best_pred[cm] - y[te][cm])))
            base_coach = float(np.mean(np.abs(rule[te][cm] - y[te][cm])))
            metrics.update(mae_coach=mae_coach, rule_baseline_mae_coach=base_coach)
        key_metric = mae_coach if mae_coach is not None else metrics["mae_all"]
        metrics["selection_metric"] = key_metric

        champ, _ = load_active(repo, spec.code)
        if champ is not None and champ.features == feature_names:
            cp = np.clip(champ.score_model.predict(X[te]), 0, 100)
            champ_metric = (
                float(np.mean(np.abs(cp[cm] - y[te][cm])))
                if (cm.any() and mae_coach is not None)
                else float(np.mean(np.abs(cp - y[te])))
            )
            metrics["champion_metric"] = champ_metric
    else:
        log.warning(
            "Chỉ có %d buổi tập (<%d) cho '%s': chưa đủ để kiểm định tách theo buổi. "
            "Mô hình sẽ được lưu nhưng KHÔNG tự kích hoạt (dùng --force để ép).",
            n_sessions, MIN_SESSIONS_FOR_VALIDATION, spec.code,
        )

    best_algo, sm, fm = _fit(X, y, w, Y, seed, algo_name=best_algo)
    alpha = 0.0
    if (n_coach >= MIN_COACH_REPS_FOR_BLEND and mae_coach is not None and base_coach is not None
            and mae_coach < 0.95 * base_coach):
        alpha = float(min(0.7, n_coach / 150.0))
    metrics["alpha"] = alpha
    names = sm[0].get_feature_names_out(feature_names)
    importances = getattr(sm[-1], "feature_importances_", None)
    if importances is not None:
        imp = sorted(zip(names, importances), key=lambda t: -t[1])[:8]
        metrics["top_features"] = [(str(n), round(float(v), 4)) for n, v in imp]
    else:
        metrics["top_features"] = [(str(n), 0.0) for n in list(names)[:5]]

    bundle = ModelBundle(sm, fm, list(feature_names), list(flag_keys), alpha, exercise_code=spec.code, meta=metrics)
    promote = force or (validated and (champ_metric is None or metrics["selection_metric"] <= 0.98 * champ_metric))
    metrics["promoted"] = bool(promote)
    mid = repo.save_model(
        dict(
            model_name=model_name,
            exercise_code=spec.code,
            algo=f"{best_algo} + RandomForestClassifier",
            n_reps=len(rows),
            n_coach_reps=n_coach,
            n_sessions=n_sessions,
            alpha=alpha,
            validated=validated,
            metrics=metrics,
            features=feature_names,
        ),
        serialize(bundle),
    )
    if promote:
        repo.set_active_model(mid)
    metrics["model_id"] = mid
    return metrics
