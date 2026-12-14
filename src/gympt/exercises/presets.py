"""Kho mẫu bài tập Gym có sẵn cho Admin tạo nhanh 1-click & sinh dữ liệu khởi tạo."""
from __future__ import annotations

from typing import Any

from .base import CheckSpec, ExerciseSpec, MetricSpec, SegmentationSpec


def _build_presets() -> dict[str, dict[str, Any]]:
    specs: list[tuple[str, ExerciseSpec]] = [
        (
            "squat",
            ExerciseSpec(
                code="bulgarian_split_squat",
                name="Bulgarian Split Squat",
                description="Squat một chân với chân sau kê ghế, phát triển đùi trước & mông cân bằng hai bên.",
                camera_guide="Đặt camera ngang 90° phía bên chân trụ để thấy rõ góc gối, hông và độ đổ thân.",
                segmentation=SegmentationSpec(signal="knee_angle", mode="down_up", min_range=28.0, min_duration_s=0.6),
                metrics=[
                    MetricSpec("bottom_knee", "knee_angle", "min"),
                    MetricSpec("torso_lean", "torso_lean", "max"),
                    MetricSpec("knee_lockout", "knee_angle", "max"),
                    MetricSpec("bar_drift", "bar_x", "bar_drift_cm"),
                    MetricSpec("peak_speed", "bar_speed", "concentric_peak_speed"),
                    MetricSpec("avg_speed", "bar_speed", "concentric_avg_speed"),
                    MetricSpec("speed_ratio", "peak_speed", "speed_ratio"),
                ],
                checks=[
                    CheckSpec("bottom_knee", "Độ sâu chân trụ (góc gối đáy)", "°", "{v:.0f}°", "low_good", 98, 114,
                              {"ok": "đạt độ sâu chuẩn", "borderline": "hơi nông", "error": "quá nông, cần hạ hông sâu hơn"},
                              "Hạ hông thẳng xuống dưới sao cho đùi chân trước song song sàn (~{v})."),
                    CheckSpec("torso_lean", "Độ đổ thân tối đa", "°", "{v:.0f}°", "low_good", 34, 46,
                              {"ok": "thân ổn định", "borderline": "hơi đổ người", "error": "đổ thân quá mức"},
                              "Giữ ngực mở và gồng core để thân không gập quá {v}."),
                    CheckSpec("bar_drift", "Độ lệch quỹ đạo ngang", "cm", "{v:.1f} cm", "low_good", 8, 13,
                              {"ok": "trục ổn định", "borderline": "hơi chao đảo", "error": "lắc ngang nhiều"},
                              "Siết hông và dồn lực đều lên giữa bàn chân trụ."),
                    CheckSpec("peak_speed", "Tốc độ đỉnh pha đẩy lên", "m/s", "{v:.2f} m/s", "none"),
                ],
            ),
        ),
        (
            "hinge",
            ExerciseSpec(
                code="romanian_deadlift",
                name="Romanian Deadlift (RDL)",
                description="Bản lề hông đẩy mông ra sau, phát triển gân kheo, mông và dựng sống lưng.",
                camera_guide="Đặt camera ngang 90° thấy toàn thân từ đầu gối tới vai và đường đi thanh tạ.",
                segmentation=SegmentationSpec(signal="hip_angle", mode="down_up", min_range=28.0, min_duration_s=0.6),
                metrics=[
                    MetricSpec("hinge_depth", "hip_angle", "min"),
                    MetricSpec("knee_bend", "knee_angle", "min"),
                    MetricSpec("lumbar", "lumbar", "max_delta_from_baseline", baseline_subtract=True),
                    MetricSpec("bar_drift", "bar_x", "bar_drift_cm"),
                    MetricSpec("peak_speed", "bar_speed", "concentric_peak_speed"),
                    MetricSpec("avg_speed", "bar_speed", "concentric_avg_speed"),
                    MetricSpec("speed_ratio", "peak_speed", "speed_ratio"),
                ],
                checks=[
                    CheckSpec("hinge_depth", "Góc gập hông sâu nhất", "°", "{v:.0f}°", "low_good", 95, 115,
                              {"ok": "đạt biên độ gập hông tốt", "borderline": "hơi nông", "error": "chưa đẩy đủ hông ra sau"},
                              "Đẩy hông ra sau nhiều hơn khi hạ tạ tới dưới gối."),
                    CheckSpec("knee_bend", "Giữ gối hơi chùng ổn định", "°", "{v:.0f}°", "high_good", 145, 130,
                              {"ok": "góc gối chuẩn RDL", "borderline": "gối hơi gập nhiều", "error": "gập gối quá sâu thành squat"},
                              "Giữ cẳng chân gần thẳng đứng, chỉ mở nhẹ gối (~155–165°)."),
                    CheckSpec("lumbar", "Độ biến thiên lưng dưới", "°", "{v:.0f}°", "low_good", 7, 13,
                              {"ok": "lưng trung tính ổn định", "borderline": "lưng hơi võng/gù", "error": "lưng dưới biến thiên lớn"},
                              "Khóa lưng xô (lats) và siết core trước khi hạ tạ."),
                    CheckSpec("bar_drift", "Tạ sát chân (độ lệch ngang)", "cm", "{v:.1f} cm", "low_good", 6, 11,
                              {"ok": "tạ bám sát đùi", "borderline": "hơi xa thân", "error": "tạ trôi xa trục chân"},
                              "Kéo thanh tạ trượt sát mặt trước đùi & ống đồng."),
                    CheckSpec("peak_speed", "Tốc độ đỉnh pha kéo lên", "m/s", "{v:.2f} m/s", "none"),
                ],
            ),
        ),
        (
            "row",
            ExerciseSpec(
                code="barbell_row",
                name="Barbell Bent-Over Row",
                description="Gập thân kéo thanh tạ đòn về bụng dưới để phát triển xô & lưng giữa.",
                camera_guide="Đặt camera ngang 90° thấy rõ góc thân, đường khuỷu tay và quỹ đạo tạ.",
                segmentation=SegmentationSpec(signal="elbow_angle", mode="down_up", min_range=30.0, min_duration_s=0.45),
                metrics=[
                    MetricSpec("elbow_peak", "elbow_angle", "min"),
                    MetricSpec("torso_lean", "torso_lean", "max"),
                    MetricSpec("bar_drift", "bar_x", "bar_drift_cm"),
                    MetricSpec("peak_speed", "bar_speed", "concentric_peak_speed"),
                    MetricSpec("avg_speed", "bar_speed", "concentric_avg_speed"),
                    MetricSpec("speed_ratio", "peak_speed", "speed_ratio"),
                ],
                checks=[
                    CheckSpec("elbow_peak", "Độ co khuỷu đỉnh (ép lưng)", "°", "{v:.0f}°", "low_good", 85, 102,
                              {"ok": "kéo hết biên độ", "borderline": "kéo hơi nông", "error": "chưa kéo khuỷu qua lưng"},
                              "Kéo khuỷu tay hướng lên trần để siết chặt bả vai."),
                    CheckSpec("torso_lean", "Độ ổn định góc thân", "°", "{v:.0f}°", "low_good", 62, 74,
                              {"ok": "giữ lưng ổn định", "borderline": "thân hơi ngả", "error": "đung đưa/gập thân quá mức"},
                              "Cố định góc lưng ~45–55°, không dùng đà hông giật tạ."),
                    CheckSpec("peak_speed", "Tốc độ kéo", "m/s", "{v:.2f} m/s", "none"),
                ],
            ),
        ),
        (
            "press",
            ExerciseSpec(
                code="dumbbell_ohp",
                name="Dumbbell Overhead Press",
                description="Đẩy tạ đơn qua đầu phát triển vai trước, vai giữa và ổn định thân.",
                camera_guide="Đặt camera chéo 35–45° hoặc ngang thấy toàn thân từ đầu gối tới tay giơ cao.",
                segmentation=SegmentationSpec(signal="bar_norm", mode="up_down", min_range=0.45, min_duration_s=0.5),
                metrics=[
                    MetricSpec("elbow_lockout", "elbow_angle", "max_near_peak"),
                    MetricSpec("lean_top", "torso_lean", "neg_clamped_at_peak"),
                    MetricSpec("lr_elbow_diff", "lr_elbow_diff", "mean"),
                    MetricSpec("bar_drift", "bar_x", "bar_drift_cm"),
                    MetricSpec("peak_speed", "bar_speed", "concentric_peak_speed"),
                    MetricSpec("avg_speed", "bar_speed", "concentric_avg_speed"),
                    MetricSpec("speed_ratio", "peak_speed", "speed_ratio"),
                ],
                checks=[
                    CheckSpec("elbow_lockout", "Khóa khuỷu tay ở đỉnh", "°", "{v:.0f}°", "high_good", 165, 152,
                              {"ok": "khóa tay thẳng chuẩn", "borderline": "hơi thiếu khóa khuỷu", "error": "chưa đẩy thẳng tay qua đầu"},
                              "Đẩy hết tay lên đỉnh thẳng hàng với tai."),
                    CheckSpec("lean_top", "Độ ngả lưng khi đẩy", "°", "{v:.0f}°", "low_good", 8, 15,
                              {"ok": "core vững", "borderline": "hơi ưỡn lưng", "error": "ngả lưng quá nhiều"},
                              "Siết bụng và mông (ribs down) để không ưỡn thắt lưng."),
                    CheckSpec("lr_elbow_diff", "Cân đối tay trái/phải", "°", "{v:.0f}°", "low_good", 10, 18,
                              {"ok": "hai tay đều", "borderline": "hơi lệch tay", "error": "mất cân đối trái/phải rõ"},
                              "Kiểm soát tốc độ tay yếu để hai bên lên đồng đều."),
                    CheckSpec("peak_speed", "Tốc độ đẩy đỉnh", "m/s", "{v:.2f} m/s", "none"),
                ],
            ),
        ),
        (
            "curl",
            ExerciseSpec(
                code="barbell_curl",
                name="Barbell Bicep Curl",
                description="Cuốn tạ đòn đứng tập bắp tay trước, kiểm soát không vung lưng.",
                camera_guide="Đặt camera ngang 90° thấy rõ khớp vai, khuỷu tay, cổ tay và thân người.",
                segmentation=SegmentationSpec(signal="elbow_angle", mode="down_up", min_range=45.0, min_duration_s=0.5),
                metrics=[
                    MetricSpec("curl_peak", "elbow_angle", "min"),
                    MetricSpec("curl_ext", "elbow_angle", "max"),
                    MetricSpec("torso_swing", "torso_lean", "max_delta_from_baseline", baseline_subtract=True),
                    MetricSpec("peak_speed", "bar_speed", "concentric_peak_speed"),
                    MetricSpec("avg_speed", "bar_speed", "concentric_avg_speed"),
                    MetricSpec("speed_ratio", "peak_speed", "speed_ratio"),
                ],
                checks=[
                    CheckSpec("curl_peak", "Độ co tay trên đỉnh", "°", "{v:.0f}°", "low_good", 65, 82,
                              {"ok": "co đủ biên độ", "borderline": "hơi thiếu đỉnh", "error": "cuốn chưa hết biên độ"},
                              "Siết bắp tay trước ở điểm cao nhất (~45–60°)."),
                    CheckSpec("curl_ext", "Độ duỗi tay ở đáy", "°", "{v:.0f}°", "high_good", 155, 140,
                              {"ok": "duỗi đủ ở đáy", "borderline": "hơi co ở đáy", "error": "cắt biên độ quá nhiều"},
                              "Kiểm soát hạ tạ gần thẳng tay trước khi bắt đầu rep mới."),
                    CheckSpec("torso_swing", "Độ vung thân (ăn gian đà)", "°", "{v:.0f}°", "low_good", 6, 12,
                              {"ok": "thân cố định tốt", "borderline": "hơi dùng đà thân", "error": "vung lưng lấy đà quá mức"},
                              "Khóa khuỷu sát sườn và siết core, nếu vung lưng hãy giảm tạ."),
                    CheckSpec("peak_speed", "Tốc độ cuốn", "m/s", "{v:.2f} m/s", "none"),
                ],
            ),
        ),
    ]
    out: dict[str, dict[str, Any]] = {}
    for pattern, sp in specs:
        d = sp.to_dict()
        d.pop("is_builtin", None)
        out[sp.code] = {"pattern": pattern, "spec": d}
    return out


ADMIN_EXERCISE_PRESETS: dict[str, dict[str, Any]] = _build_presets()
