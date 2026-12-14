"""Định nghĩa chuẩn cho một bài tập (ExerciseSpec) & bộ máy tách rep / chấm điểm khai báo."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


PENALTY = {"error": 8.0, "borderline": 2.5}


def tri_low(v: float, ok: float, border: float) -> str:
    return "ok" if v <= ok else ("borderline" if v <= border else "error")


def tri_high(v: float, ok: float, border: float) -> str:
    return "ok" if v >= ok else ("borderline" if v >= border else "error")


@dataclass
class CheckSpec:
    """Một hạng mục kiểm tra kỹ thuật trong bài tập."""
    key: str
    label: str
    unit: str = ""
    fmt_pattern: str = "{v:.0f}"
    direction: str = "none"          # low_good | abs_low_good | high_good | none
    ok: float | None = None
    border: float | None = None
    msg: dict[str, str] = field(default_factory=dict)
    fix: str | None = None

    def format_value(self, v: float) -> str:
        val = abs(v) if "abs" in self.fmt_pattern else v
        if "{abs_v" in self.fmt_pattern:
            return self.fmt_pattern.format(abs_v=abs(v), v=v)
        try:
            return self.fmt_pattern.format(v=val)
        except Exception:
            return f"{v:.1f}"

    def evaluate(self, v: float) -> str | None:
        if self.direction == "none" or self.ok is None or self.border is None:
            return None
        if self.direction == "low_good":
            return tri_low(v, self.ok, self.border)
        if self.direction == "abs_low_good":
            return tri_low(abs(v), self.ok, self.border)
        if self.direction == "high_good":
            return tri_high(v, self.ok, self.border)
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "unit": self.unit,
            "fmt_pattern": self.fmt_pattern,
            "direction": self.direction,
            "ok": self.ok,
            "border": self.border,
            "msg": self.msg,
            "fix": self.fix,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CheckSpec":
        return cls(
            key=d["key"],
            label=d["label"],
            unit=d.get("unit", ""),
            fmt_pattern=d.get("fmt_pattern", "{v:.0f}"),
            direction=d.get("direction", "none"),
            ok=d.get("ok"),
            border=d.get("border"),
            msg=dict(d.get("msg") or {}),
            fix=d.get("fix"),
        )


@dataclass
class MetricSpec:
    """Khai báo cách rút trích một số đo của rep từ tín hiệu động học."""
    key: str
    signal: str                      # tên tín hiệu trong SignalBundle hoặc dẫn xuất đặc biệt
    agg: str = "at_peak"             # at_peak | at_valley | at_start | at_end | min | max | mean | abs_at_peak |
                                     # abs_at_valley | delta_valley_start | delta_peak_start | bar_drift_cm |
                                     # bar_vs_foot_peak | bar_vs_foot_valley | concentric_peak_speed |
                                     # concentric_avg_speed | eccentric_time | concentric_time |
                                     # bottom_pause_time | hip_rise_lead_deg | speed_ratio
    baseline_subtract: bool = False  # trừ giá trị baseline trước rep đầu tiên

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "signal": self.signal,
            "agg": self.agg,
            "baseline_subtract": self.baseline_subtract,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MetricSpec":
        return cls(
            key=d["key"],
            signal=d["signal"],
            agg=d.get("agg", "at_peak"),
            baseline_subtract=bool(d.get("baseline_subtract", False)),
        )


@dataclass
class SegmentationSpec:
    """Cấu hình tách rep cho một bài tập."""
    signal: str = "bar_y"
    mode: str = "down_up"            # up_down (push_press, deadlift) | down_up (squat, bench_press)
    min_range: float = 18.0
    min_duration_s: float = 0.45
    enter_frac: float = 0.25         # ngưỡng bắt đầu rep (theo biên độ chuẩn hóa 0..1)
    peak_frac: float = 0.65          # ngưỡng xác nhận đã đạt đỉnh/đáy rep

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "mode": self.mode,
            "min_range": self.min_range,
            "min_duration_s": self.min_duration_s,
            "enter_frac": self.enter_frac,
            "peak_frac": self.peak_frac,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SegmentationSpec":
        return cls(
            signal=d.get("signal", "bar_y"),
            mode=d.get("mode", "down_up"),
            min_range=float(d.get("min_range", 18.0)),
            min_duration_s=float(d.get("min_duration_s", 0.45)),
            enter_frac=float(d.get("enter_frac", 0.25)),
            peak_frac=float(d.get("peak_frac", 0.65)),
        )


@dataclass
class ExerciseSpec:
    """Đặc tả hoàn chỉnh của một bài tập (hỗ trợ cả built-in và bài tập tự tạo bằng JSON/YAML)."""
    code: str
    name: str
    description: str = ""
    camera_guide: str = "Đặt camera ngang 90° hoặc chéo 30-45° thấy toàn thân, ánh sáng đều."
    segmentation: SegmentationSpec = field(default_factory=SegmentationSpec)
    metrics: list[MetricSpec] = field(default_factory=list)
    checks: list[CheckSpec] = field(default_factory=list)
    feature_keys: list[str] = field(default_factory=list)
    variant_metric: str | None = None
    variant_threshold: float | None = None
    variant_labels: tuple[str, str] = ("standard", "variant")
    reference_template: dict[str, Any] | None = None
    custom_analyzer: Callable[..., dict] | None = None
    is_builtin: bool = False

    def flag_keys(self) -> list[str]:
        return [c.key for c in self.checks if c.direction != "none"]

    def check_by_key(self) -> dict[str, CheckSpec]:
        return {c.key: c for c in self.checks}

    def ml_features(self) -> list[str]:
        base = list(self.feature_keys) if self.feature_keys else [m.key for m in self.metrics]
        for extra in (
            "rom_bar_cm", "bar_path_efficiency", "jerk_index", "sticking_point_ratio",
            "height_cm", "femur_torso_ratio", "grip_closure", "wrist_ext_deg", "rep_no",
        ):
            if extra not in base:
                base.append(extra)
        if self.reference_template is not None and "dtw_form_error" not in base:
            base.append("dtw_form_error")
        return base

    def evaluate_reps(self, reps: list[dict]) -> None:
        """Gắn r['status'] và r['rule_score'] (0-100) cho từng rep (có bù trừ tỉ lệ xương đùi/thân)."""
        for r in reps:
            pen, status = 0.0, {}
            ftr = r.get("femur_torso_ratio")
            lean_bonus = min(8.0, max(0.0, (float(ftr) - 0.82) * 20.0)) if ftr is not None else 0.0
            for c in self.checks:
                v = r.get(c.key)
                if v is None:
                    continue
                val = float(v)
                if c.key == "torso_lean" and lean_bonus > 0:
                    val = max(0.0, val - lean_bonus)
                st = c.evaluate(val)
                if st is None:
                    continue
                status[c.key] = st
                pen += PENALTY.get(st, 0.0)
            r["status"] = status
            r["rule_score"] = float(round(max(0.0, 100.0 - pen)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "description": self.description,
            "camera_guide": self.camera_guide,
            "segmentation": self.segmentation.to_dict(),
            "metrics": [m.to_dict() for m in self.metrics],
            "checks": [c.to_dict() for c in self.checks],
            "feature_keys": self.ml_features(),
            "variant_metric": self.variant_metric,
            "variant_threshold": self.variant_threshold,
            "variant_labels": list(self.variant_labels),
            "reference_template": self.reference_template,
            "is_builtin": self.is_builtin,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], is_builtin: bool = False) -> "ExerciseSpec":
        vl = d.get("variant_labels") or ("standard", "variant")
        return cls(
            code=str(d["code"]).strip().lower().replace(" ", "_"),
            name=d["name"],
            description=d.get("description", ""),
            camera_guide=d.get("camera_guide", "Đặt camera ngang 90° hoặc chéo 30-45° thấy toàn thân."),
            segmentation=SegmentationSpec.from_dict(d.get("segmentation") or {}),
            metrics=[MetricSpec.from_dict(m) for m in d.get("metrics") or []],
            checks=[CheckSpec.from_dict(c) for c in d.get("checks") or []],
            feature_keys=list(d.get("feature_keys") or []),
            variant_metric=d.get("variant_metric"),
            variant_threshold=d.get("variant_threshold"),
            variant_labels=(str(vl[0]), str(vl[1])),
            reference_template=d.get("reference_template"),
            is_builtin=is_builtin,
        )
