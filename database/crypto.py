"""
Field-level PII encryption helper using cryptography.fernet.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)

_FERNET_INSTANCE: Fernet | None = None
_LAST_CONFIGURED_KEY: str | None = None


def _get_fernet() -> Fernet:
    """Load MEDIAI_ENCRYPTION_KEY or derive a deterministic local dev fallback key."""
    global _FERNET_INSTANCE, _LAST_CONFIGURED_KEY

    env_key = os.environ.get("MEDIAI_ENCRYPTION_KEY", "").strip()
    if _FERNET_INSTANCE is not None and env_key == _LAST_CONFIGURED_KEY:
        return _FERNET_INSTANCE

    if env_key:
        try:
            _FERNET_INSTANCE = Fernet(env_key.encode("utf-8"))
            _LAST_CONFIGURED_KEY = env_key
            return _FERNET_INSTANCE
        except Exception as exc:
            logger.warning(
                "Invalid MEDIAI_ENCRYPTION_KEY (%s); falling back to local dev key.", exc
            )

    logger.warning(
        "MEDIAI_ENCRYPTION_KEY is not set; using deterministic local development fallback key. "
        "Set MEDIAI_ENCRYPTION_KEY in production."
    )
    digest = hashlib.sha256(b"mediai-local-dev-pii-fernet-key-v1").digest()
    dev_key = base64.urlsafe_b64encode(digest)
    _FERNET_INSTANCE = Fernet(dev_key)
    _LAST_CONFIGURED_KEY = env_key
    return _FERNET_INSTANCE


def is_encrypted(value: Any) -> bool:
    """Return True if value looks like a Fernet token."""
    return isinstance(value, str) and value.startswith("gAAAA")


def encrypt_pii(value: Any) -> str:
    """Encrypt a PII string using Fernet (avoids double-encrypting existing tokens)."""
    text = "" if value is None else str(value)
    if is_encrypted(text):
        return text
    fernet = _get_fernet()
    return fernet.encrypt(text.encode("utf-8")).decode("utf-8")


def decrypt_pii(value: Any) -> str:
    """Decrypt a Fernet-encrypted PII string, safely passing through legacy plaintext rows."""
    if value is None:
        return ""
    text = str(value)
    if not text:
        return ""
    if not is_encrypted(text):
        return text
    fernet = _get_fernet()
    try:
        return fernet.decrypt(text.encode("utf-8")).decode("utf-8")
    except InvalidToken:
        logger.warning("Failed to decrypt PII field (InvalidToken); returning raw fallback.")
        return text
