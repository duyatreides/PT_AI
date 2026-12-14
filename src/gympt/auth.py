"""Quản lý tài khoản người dùng: đăng ký qua email, Admin phê duyệt, 1 người/1 tài khoản và reset mật khẩu."""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import logging
import re
import secrets
import smtplib
from email.message import EmailMessage
from typing import Any

from .config import Settings
from .db import Repository

log = logging.getLogger(__name__)

_USERNAME_RE = re.compile(r"^[a-z0-9._-]{3,32}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SESSION_TTL_HOURS = 24
_RESET_TTL_MINUTES = 15


class AuthError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 150_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        alg, salt, hexd = stored_hash.split("$", 2)
        if alg != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 150_000)
        return hmac.compare_digest(dk.hex(), hexd)
    except Exception:  # noqa: BLE001
        return False


def hash_reset_code(code: str) -> str:
    salt = secrets.token_hex(8)
    dk = hashlib.sha256(f"{salt}:{code.strip()}".encode("utf-8")).hexdigest()
    return f"sha256${salt}${dk}"


def verify_reset_code(code: str, stored_hash: str) -> bool:
    try:
        alg, salt, expected = stored_hash.split("$", 2)
        if alg != "sha256":
            return False
        actual = hashlib.sha256(f"{salt}:{code.strip()}".encode("utf-8")).hexdigest()
        return hmac.compare_digest(actual, expected)
    except Exception:  # noqa: BLE001
        return False


def _parse_ts(val: Any) -> dt.datetime | None:
    if val is None or val == "":
        return None
    if isinstance(val, dt.datetime):
        return val
    try:
        return dt.datetime.fromisoformat(str(val).replace("Z", "")[:19])
    except ValueError:
        return None


def _is_session_active(user: dict[str, Any], now: dt.datetime) -> bool:
    tok = user.get("active_session_token")
    if not tok:
        return False
    ts = _parse_ts(user.get("active_session_at"))
    if ts is None:
        return True
    return (now - ts) < dt.timedelta(hours=_SESSION_TTL_HOURS)


def sanitize_user(u: dict[str, Any]) -> dict[str, Any]:
    return {
        "user_id": u["user_id"],
        "athlete_id": u["athlete_id"],
        "username": u["username"],
        "email": u["email"],
        "full_name": u.get("full_name"),
        "status": u["status"],
        "height_cm": u.get("height_cm"),
        "weight_kg": u.get("weight_kg"),
        "age": u.get("age"),
        "sex": u.get("sex"),
        "goal": u.get("goal"),
        "login_count": int(u.get("login_count") or 0),
        "last_login_at": str(u["last_login_at"])[:19] if u.get("last_login_at") else None,
        "approved_by": u.get("approved_by"),
        "approved_at": str(u["approved_at"])[:19] if u.get("approved_at") else None,
        "created_at": str(u["created_at"])[:19] if u.get("created_at") else None,
    }


def send_auth_email(settings: Settings, to_email: str, subject: str, body: str) -> tuple[bool, str]:
    host = (settings.smtp_host or "").strip()
    if not host:
        return False, "Chưa cấu hình SMTP (GYMPT_SMTP_HOST) — thông báo/mã OTP được lưu trong CSDL."
    sender = (settings.smtp_from or settings.smtp_user or "noreply@gympt.local").strip()
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body)
    try:
        if int(settings.smtp_port) == 465:
            with smtplib.SMTP_SSL(host, int(settings.smtp_port), timeout=10) as s:
                if settings.smtp_user and settings.smtp_password:
                    s.login(settings.smtp_user, settings.smtp_password)
                s.send_message(msg)
        else:
            with smtplib.SMTP(host, int(settings.smtp_port), timeout=10) as s:
                s.starttls()
                if settings.smtp_user and settings.smtp_password:
                    s.login(settings.smtp_user, settings.smtp_password)
                s.send_message(msg)
        return True, f"Đã gửi email tới {to_email}"
    except Exception as e:  # noqa: BLE001
        log.warning("Gửi email tới %s thất bại: %s", to_email, e)
        return False, f"Lỗi gửi email SMTP: {e}"


def register_user(
    repo: Repository,
    settings: Settings,
    username: str,
    email: str,
    password: str,
    full_name: str | None = None,
    height_cm: float | None = None,
    weight_kg: float | None = None,
    age: int | None = None,
    sex: str | None = None,
    goal: str = "cut",
) -> dict[str, Any]:
    u = (username or "").strip().lower()
    em = (email or "").strip().lower()
    if not _USERNAME_RE.match(u):
        raise AuthError("Tên đăng nhập phải dài 3-32 ký tự (chữ thường, số, ., _, -).", 400)
    if not _EMAIL_RE.match(em):
        raise AuthError("Địa chỉ email không hợp lệ.", 400)
    if len(password or "") < 6:
        raise AuthError("Mật khẩu phải có ít nhất 6 ký tự.", 400)
    if repo.get_user_by_username(u):
        raise AuthError(f"Tên đăng nhập '{u}' đã được đăng ký.", 409)
    if repo.get_user_by_email(em):
        raise AuthError(f"Email '{em}' đã được sử dụng cho tài khoản khác.", 409)

    pw_hash = hash_password(password)
    created = repo.create_user_account(
        username=u,
        email=em,
        password_hash=pw_hash,
        profile={
            "full_name": (full_name or "").strip() or u,
            "height_cm": height_cm,
            "weight_kg": weight_kg,
            "age": age,
            "sex": sex,
            "goal": goal or "cut",
        },
    )
    email_sent, email_note = send_auth_email(
        settings,
        em,
        "[Gym PT AI] Xác nhận đăng ký tài khoản",
        f"Chào {created.get('full_name') or u},\n\n"
        f"Bạn đã đăng ký tài khoản Gym PT AI (username: {u}).\n"
        "Tài khoản đang ở trạng thái CHỜ ADMIN PHÊ DUYỆT.\n"
        "Bạn có thể đăng nhập ngay sau khi Admin phê duyệt.",
    )
    return {
        "user": sanitize_user(created),
        "email_sent": email_sent,
        "message": (
            "Đăng ký thành công! Tài khoản đang chờ Admin phê duyệt qua email."
            if email_sent else
            f"Đăng ký thành công! Tài khoản đang chờ Admin phê duyệt ({email_note})."
        ),
    }


def login_user(repo: Repository, identifier: str, password: str) -> dict[str, Any]:
    key = (identifier or "").strip().lower()
    if not key or not password:
        raise AuthError("Vui lòng nhập đầy đủ tên đăng nhập/email và mật khẩu.", 400)

    user = repo.get_user_by_email(key) if "@" in key else repo.get_user_by_username(key)
    if not user or not verify_password(password, user["password_hash"]):
        raise AuthError("Sai tên đăng nhập/email hoặc mật khẩu.", 401)

    st = user.get("status", "pending")
    if st == "pending":
        raise AuthError("Tài khoản của bạn đang chờ Admin phê duyệt.", 403)
    if st == "rejected":
        raise AuthError("Yêu cầu đăng ký tài khoản đã bị Admin từ chối.", 403)
    if st == "suspended":
        raise AuthError("Tài khoản đã bị Admin tạm khóa.", 403)

    now = dt.datetime.now().replace(microsecond=0)
    if _is_session_active(user, now):
        raise AuthError(
            "Tài khoản này chỉ được sử dụng bởi 1 người tại một thời điểm và hiện đang hoạt động ở thiết bị/cửa sổ khác. "
            "Vui lòng đăng xuất ở nơi kia hoặc nhờ Admin giải phóng phiên.",
            409,
        )

    token = secrets.token_urlsafe(32)
    repo.set_user_session_token(user["user_id"], token, now)
    updated = repo.get_user_by_id(user["user_id"]) or user
    return {
        "session_token": token,
        "user": sanitize_user(updated),
    }


def get_authenticated_user(repo: Repository, token: str | None) -> dict[str, Any] | None:
    tok = (token or "").strip()
    if not tok:
        return None
    user = repo.get_user_by_token(tok)
    if not user:
        return None
    if user.get("status") != "approved":
        return None
    now = dt.datetime.now().replace(microsecond=0)
    if not _is_session_active(user, now):
        repo.clear_user_session_token(user["user_id"])
        return None
    return user


def logout_user(repo: Repository, token: str | None) -> bool:
    user = repo.get_user_by_token((token or "").strip())
    if not user:
        return False
    repo.clear_user_session_token(user["user_id"])
    return True


def request_password_reset(repo: Repository, settings: Settings, email: str) -> dict[str, Any]:
    em = (email or "").strip().lower()
    if not _EMAIL_RE.match(em):
        raise AuthError("Vui lòng nhập email hợp lệ đã đăng ký.", 400)
    user = repo.get_user_by_email(em)
    if not user:
        raise AuthError("Không tìm thấy tài khoản nào khớp với email này.", 404)

    code = str(secrets.randbelow(900000) + 100000)
    expires = dt.datetime.now().replace(microsecond=0) + dt.timedelta(minutes=_RESET_TTL_MINUTES)
    repo.set_password_reset(user["user_id"], hash_reset_code(code), expires, plain_code=code)

    sent, note = send_auth_email(
        settings,
        em,
        "[Gym PT AI] Mã đặt lại mật khẩu (OTP)",
        f"Chào {user.get('full_name') or user['username']},\n\n"
        f"Mã đặt lại mật khẩu (OTP) của bạn là: {code}\n"
        f"Mã có hiệu lực trong {_RESET_TTL_MINUTES} phút.\n"
        "Nếu bạn không yêu cầu đổi mật khẩu, hãy bỏ qua email này.",
    )
    out: dict[str, Any] = {
        "email": em,
        "email_sent": sent,
        "expires_minutes": _RESET_TTL_MINUTES,
        "message": (
            f"Đã gửi mã OTP 6 số tới {em}. Vui lòng kiểm tra hộp thư."
            if sent else
            f"Đã tạo mã OTP đặt lại mật khẩu ({note}). Liên hệ Admin hoặc dùng mã OTP được cấp để đặt lại mật khẩu."
        ),
    }
    if not sent:
        out["dev_reset_code"] = code
    return out


def confirm_password_reset(repo: Repository, email: str, reset_code: str, new_password: str) -> dict[str, Any]:
    em = (email or "").strip().lower()
    code = (reset_code or "").strip()
    if len(new_password or "") < 6:
        raise AuthError("Mật khẩu mới phải có ít nhất 6 ký tự.", 400)
    user = repo.get_user_by_email(em)
    if not user or not user.get("reset_code_hash"):
        raise AuthError("Không có yêu cầu đặt lại mật khẩu hợp lệ cho email này.", 400)

    exp = _parse_ts(user.get("reset_expires_at"))
    now = dt.datetime.now().replace(microsecond=0)
    if exp is None or now > exp:
        raise AuthError("Mã OTP đặt lại mật khẩu đã hết hạn. Vui lòng yêu cầu lại.", 400)
    if not verify_reset_code(code, user["reset_code_hash"]):
        raise AuthError("Mã OTP đặt lại mật khẩu không chính xác.", 400)

    repo.update_user_password(user["user_id"], hash_password(new_password))
    return {"reset": True, "username": user["username"], "message": "Đổi mật khẩu thành công! Bạn có thể đăng nhập lại."}
