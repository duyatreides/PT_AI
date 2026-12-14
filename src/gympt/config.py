"""Cấu hình đọc từ biến môi trường / file .env. Không hard-code mật khẩu trong code."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
        repo_env = Path(__file__).resolve().parents[2] / ".env"
        if repo_env.is_file():
            load_dotenv(repo_env, override=False)
    except ImportError:  # python-dotenv là tuỳ chọn
        pass


@dataclass(frozen=True)
class Settings:
    db_url: str = ""                   # ví dụ sqlite:///gympt_dev.db ; để trống => dùng Oracle nếu có ORACLE_DSN
    oracle_user: str = ""
    oracle_password: str = ""
    oracle_dsn: str = ""
    pose_model: str = "heavy"
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".cache" / "gympt")
    exercises_dir: Path = field(default_factory=lambda: Path.home() / ".config" / "gympt" / "exercises")
    min_train_reps: int = 30
    pseudo_weight: float = 0.25
    plate_diameter_mm: float = 450.0   # Đường kính đĩa tạ chuẩn Olympic (450 mm) để hiệu chuẩn tỉ lệ
    use_3d: bool = True                # Ưu tiên tọa độ 3D pose_world_landmarks khi có
    track_barbell: bool = True         # Bật theo dõi đầu thanh tạ thực tế (kết hợp lọc Kalman)
    track_hands: bool = True           # Theo dõi 21 khớp bàn tay (cầm nắm tạ)
    auto_train: bool = True            # Tự động huấn luyện ngầm sau mỗi buổi quay thật / gán nhãn HLV
    gemini_api_key: str = ""           # Hoặc điền GEMINI_API_KEY trong file .env (đã nằm trong .gitignore)
    gemini_model: str = "gemini-2.5-flash"
    admin_token: str = ""              # Nếu đặt GYMPT_ADMIN_TOKEN, trang /admin & API train sẽ yêu cầu token
    require_user_auth: bool = False    # Đặt GYMPT_REQUIRE_USER_AUTH=1 để bắt buộc API người dùng có X-User-Token
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        return cls(
            db_url=os.getenv("GYMPT_DB_URL", cls.db_url),
            oracle_user=os.getenv("ORACLE_USER", cls.oracle_user),
            oracle_password=os.getenv("ORACLE_PASSWORD", cls.oracle_password),
            oracle_dsn=os.getenv("ORACLE_DSN", cls.oracle_dsn),
            pose_model=os.getenv("GYMPT_POSE_MODEL", cls.pose_model),
            cache_dir=Path(os.getenv("GYMPT_CACHE_DIR", str(Path.home() / ".cache" / "gympt"))),
            exercises_dir=Path(os.getenv("GYMPT_EXERCISES_DIR", str(Path.home() / ".config" / "gympt" / "exercises"))),
            min_train_reps=int(os.getenv("GYMPT_MIN_TRAIN_REPS", str(cls.min_train_reps))),
            pseudo_weight=float(os.getenv("GYMPT_PSEUDO_WEIGHT", str(cls.pseudo_weight))),
            plate_diameter_mm=float(os.getenv("GYMPT_PLATE_MM", str(cls.plate_diameter_mm))),
            use_3d=os.getenv("GYMPT_USE_3D", "1") not in ("0", "false", "False"),
            track_barbell=os.getenv("GYMPT_TRACK_BARBELL", "1") not in ("0", "false", "False"),
            track_hands=os.getenv("GYMPT_TRACK_HANDS", "1") not in ("0", "false", "False"),
            auto_train=os.getenv("GYMPT_AUTO_TRAIN", "1") not in ("0", "false", "False"),
            gemini_api_key=os.getenv("GEMINI_API_KEY", cls.gemini_api_key),
            gemini_model=os.getenv("GYMPT_GEMINI_MODEL", cls.gemini_model),
            admin_token=os.getenv("GYMPT_ADMIN_TOKEN", cls.admin_token),
            require_user_auth=os.getenv("GYMPT_REQUIRE_USER_AUTH", "0") in ("1", "true", "True"),
            smtp_host=os.getenv("GYMPT_SMTP_HOST", cls.smtp_host),
            smtp_port=int(os.getenv("GYMPT_SMTP_PORT", str(cls.smtp_port))),
            smtp_user=os.getenv("GYMPT_SMTP_USER", cls.smtp_user),
            smtp_password=os.getenv("GYMPT_SMTP_PASS", cls.smtp_password),
            smtp_from=os.getenv("GYMPT_SMTP_FROM", cls.smtp_from),
        )

    @property
    def backend(self) -> str:
        if self.db_url.startswith("sqlite:///"):
            return "sqlite"
        if self.oracle_dsn:
            return "oracle"
        return "sqlite"

    @property
    def sqlite_path(self) -> str:
        if self.db_url.startswith("sqlite:///"):
            return self.db_url[len("sqlite:///"):]
        return "gympt_dev.db"
