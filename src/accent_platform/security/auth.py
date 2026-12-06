"""Authentication and Role-Based Access Control (RBAC).

Uses bcrypt for salted password hashing and enforces role permissions
across admin, analyst, and standard user roles.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Any

from accent_platform.contracts import User, UserRole

try:
    import bcrypt  # type: ignore
except ImportError:  # pragma: no cover - fallback only for minimal environments
    bcrypt = None

ROLE_PERMISSIONS: dict[UserRole, set[str]] = {
    "admin": {
        "analyze_media",
        "view_own_traces",
        "view_all_traces",
        "manage_users",
        "manage_rubric",
        "upload_samples",
        "manage_memory",
    },
    "analyst": {
        "analyze_media",
        "view_own_traces",
        "manage_memory",
    },
    "user": {
        "analyze_media",
        "view_own_traces",
        "manage_memory",
    },
}


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt (or PBKDF2-SHA256 fallback if bcrypt missing)."""
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    if bcrypt is not None:
        return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8")
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000).hex()
    return f"pbkdf2_sha256${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt or PBKDF2 hash."""
    if stored_hash.startswith("$2") and bcrypt is not None:
        try:
            return bool(bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8")))
        except ValueError:
            return False
    if stored_hash.startswith("pbkdf2_sha256$"):
        parts = stored_hash.split("$")
        if len(parts) != 3:
            return False
        _, salt, expected = parts
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000).hex()
        return hmac.compare_digest(actual, expected)
    return False


def has_permission(user: User | None, permission: str) -> bool:
    """Check whether the authenticated user holds a specific RBAC permission."""
    if user is None:
        return False
    return permission in ROLE_PERMISSIONS.get(user.role, set())


def require_permission(user: User | None, permission: str) -> None:
    """Raise PermissionError if the authenticated user lacks the required RBAC permission."""
    if not has_permission(user, permission):
        role = user.role if user else "anonymous"
        raise PermissionError(f"RBAC denied: role '{role}' lacks '{permission}' permission.")


class AuthService:
    """User registration and credential verification backed by control.db."""

    def __init__(self, store: Any) -> None:
        self.store = store

    def register(self, username: str, password: str, role: UserRole = "user") -> User:
        clean = username.strip().lower()
        if len(clean) < 3 or not clean.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Username must be at least 3 alphanumeric/underscore/hyphen characters.")
        pw_hash = hash_password(password)
        return self.store.create_user(clean, pw_hash, role)

    def authenticate(self, username: str, password: str) -> User | None:
        clean = username.strip().lower()
        row = self.store.get_user_auth_row(clean)
        if not row:
            return None
        if not verify_password(password, row["password_hash"]):
            return None
        return User(id=row["id"], username=row["username"], role=row["role"])
