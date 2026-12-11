"""CineNet Studio offline licensing (Ed25519).

Shared token format (v1) used by BOTH:
- cinenet_license_generator.html (browser JS)
- cinenet_studio.licensing.license_core (Python)

Envelope (JSON object) -> UTF-8 -> base64url(no padding) = activation token string.
Envelope fields (exact):
  alg: "Ed25519"
  tv: 1
  payload: { ...license payload... }
  sig: "<base64url Ed25519 signature over canonical payload bytes>"

Payload fields (exact):
  product: "CINENET_STUDIO"
  license_id: string
  customer_name: string
  customer_email: string
  issued_at: "YYYY-MM-DD"
  expires_at: "YYYY-MM-DD" or "" for lifetime
  lifetime: boolean
  license_type: "lifetime"|"monthly"|"3-month"|"6-month"|"yearly"
  format_version: 1

Canonicalization (deterministic, cross-language):
- JSON object keys sorted lexicographically by Unicode code point.
- No insignificant whitespace, separators "," and ":".
- UTF-8 encoding.
- Strings JSON-escaped.
- Booleans/literals: true/false/null.
- Integers: base-10, no exponent.
- Floats are NOT allowed in payload.

Signature: Ed25519 over canonical(payload) bytes. Signature encoded as base64url (no '=' padding).
"""
from __future__ import annotations

import base64
import hashlib
import json
from datetime import date, datetime, timezone
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

PRODUCT_ID = "CINENET_STUDIO"
FORMAT_VERSION = 1
TOKEN_VERSION = 1
ALGORITHM = "Ed25519"

# Production public key (raw 32-byte Ed25519 public key, base64).
# MUST correspond to the private key imported by cinenet_license_generator.html.
EMBEDDED_PUBLIC_KEY_RAW_B64 = "/oL7AbhgQoBVFX27BzyWV/PMg71N1oEF9m0hKwq+OEw="

REQUIRED_PAYLOAD_FIELDS = {
    "product": str,
    "license_id": str,
    "customer_name": str,
    "customer_email": str,
    "issued_at": str,
    "expires_at": str,
    "lifetime": bool,
    "license_type": str,
    "format_version": int,
}
ALLOWED_LICENSE_TYPES = {"lifetime", "monthly", "3-month", "6-month", "yearly"}


class LicenseError(ValueError):
    """Raised when a token/license is invalid."""


def b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def b64url_decode(text: str) -> bytes:
    if not isinstance(text, str) or not text.strip():
        raise LicenseError("Invalid base64url value.")
    s = text.strip().replace("-", "+").replace("_", "/")
    pad = (-len(s)) % 4
    s += "=" * pad
    try:
        return base64.b64decode(s, validate=True)
    except Exception as exc:
        raise LicenseError("Invalid base64url encoding.") from exc


def _json_escape_string(s: str) -> str:
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\\b":
            out.append("\\b")
        elif ch == "\\f":
            out.append("\\f")
        elif ch == "\\n":
            out.append("\\n")
        elif ch == "\\r":
            out.append("\\r")
        elif ch == "\\t":
            out.append("\\t")
        elif o < 0x20:
            out.append("\\u%04x" % o)
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def canonicalize(value: Any) -> str:
    """Deterministic canonical JSON (shared with HTML generator)."""
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return _json_escape_string(value)
    if isinstance(value, list):
        return "[" + ",".join(canonicalize(v) for v in value) + "]"
    if isinstance(value, dict):
        items = []
        for k in sorted(value.keys()):
            if not isinstance(k, str):
                raise LicenseError("Canonicalization requires string keys.")
            items.append(_json_escape_string(k) + ":" + canonicalize(value[k]))
        return "{" + ",".join(items) + "}"
    raise LicenseError(f"Unsupported type for canonicalization: {type(value).__name__}")


def canonical_payload_bytes(payload: dict) -> bytes:
    return canonicalize(payload).encode("utf-8")


def _parse_iso_date(value: str, field: str) -> date:
    if not isinstance(value, str):
        raise LicenseError(f"{field} must be a string.")
    try:
        d = date.fromisoformat(value)
    except Exception as exc:
        raise LicenseError(f"{field} must be a valid ISO date (YYYY-MM-DD).") from exc
    if d.isoformat() != value:
        raise LicenseError(f"{field} must use normalized YYYY-MM-DD format.")
    return d


def validate_payload(payload: dict, *, today: date | None = None) -> dict:
    if not isinstance(payload, dict):
        raise LicenseError("Payload must be a JSON object.")
    extra = set(payload.keys()) - set(REQUIRED_PAYLOAD_FIELDS.keys())
    missing = set(REQUIRED_PAYLOAD_FIELDS.keys()) - set(payload.keys())
    if missing:
        raise LicenseError(f"Missing payload field(s): {', '.join(sorted(missing))}")
    if extra:
        raise LicenseError(f"Unexpected payload field(s): {', '.join(sorted(extra))}")
    for name, typ in REQUIRED_PAYLOAD_FIELDS.items():
        val = payload[name]
        if name == "format_version" and isinstance(val, bool):
            raise LicenseError("Field 'format_version' has invalid type.")
        if name == "lifetime":
            if not isinstance(val, bool):
                raise LicenseError("Field 'lifetime' has invalid type.")
        elif not isinstance(val, typ):
            raise LicenseError(f"Field '{name}' has invalid type.")

    if payload["product"] != PRODUCT_ID:
        raise LicenseError("Token was issued for a different product.")
    if payload["format_version"] != FORMAT_VERSION:
        raise LicenseError("Unsupported license format version.")
    if payload["license_type"] not in ALLOWED_LICENSE_TYPES:
        raise LicenseError("Invalid license type.")

    license_id = payload["license_id"].strip()
    if len(license_id) < 8 or len(license_id) > 128:
        raise LicenseError("Invalid license ID.")
    for f in ("customer_name", "customer_email"):
        v = payload[f].strip()
        if not v or len(v) > 256:
            raise LicenseError(f"Invalid {f.replace('_', ' ')}.")
    email = payload["customer_email"].strip()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise LicenseError("Invalid customer email.")

    issued = _parse_iso_date(payload["issued_at"], "issued_at")
    today = today or datetime.now(timezone.utc).date()
    if (issued - today).days > 2:
        raise LicenseError("License issue date is invalid.")

    lifetime = payload["lifetime"]
    expires_at = payload["expires_at"]
    if lifetime:
        if payload["license_type"] != "lifetime":
            raise LicenseError("Lifetime flag does not match license type.")
        if expires_at != "":
            raise LicenseError("Lifetime license must not include an expiration date.")
    else:
        if payload["license_type"] == "lifetime":
            raise LicenseError("Non-lifetime license cannot use lifetime type.")
        expiry = _parse_iso_date(expires_at, "expires_at")
        if expiry < issued:
            raise LicenseError("Expiration date is before issue date.")
        if expiry < today:
            raise LicenseError("License has expired.")

    normalized = dict(payload)
    normalized["license_id"] = license_id
    normalized["customer_name"] = payload["customer_name"].strip()
    normalized["customer_email"] = payload["customer_email"].strip()
    return normalized


def load_public_key_raw_b64(raw_b64: str | None = None) -> Ed25519PublicKey:
    raw_b64 = (raw_b64 or EMBEDDED_PUBLIC_KEY_RAW_B64).strip()
    try:
        raw = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise LicenseError("Embedded public key is invalid.") from exc
    if len(raw) != 32:
        raise LicenseError("Embedded public key is invalid.")
    return Ed25519PublicKey.from_public_bytes(raw)


def verify_token(token: str, *, public_key_raw_b64: str | None = None, today: date | None = None) -> dict:
    """Verify token signature + payload. Returns validated payload dict."""
    if not isinstance(token, str) or not token.strip():
        raise LicenseError("Activation token is empty.")
    token = token.strip()
    try:
        envelope_bytes = b64url_decode(token)
        envelope = json.loads(envelope_bytes.decode("utf-8"))
    except LicenseError:
        raise
    except Exception as exc:
        raise LicenseError("Activation token is malformed.") from exc

    if not isinstance(envelope, dict):
        raise LicenseError("Activation token envelope is invalid.")
    expected_env_keys = {"alg", "payload", "sig", "tv"}
    if set(envelope.keys()) != expected_env_keys:
        raise LicenseError("Activation token envelope has invalid fields.")
    if envelope.get("alg") != ALGORITHM:
        raise LicenseError("Unsupported signature algorithm.")
    if envelope.get("tv") != TOKEN_VERSION:
        raise LicenseError("Unsupported token version.")
    sig_text = envelope.get("sig")
    if not isinstance(sig_text, str) or not sig_text:
        raise LicenseError("Token signature is invalid.")

    payload = envelope.get("payload")
    if not isinstance(payload, dict):
        raise LicenseError("Token payload is invalid.")

    validated = validate_payload(payload, today=today)
    pub = load_public_key_raw_b64(public_key_raw_b64)
    sig = b64url_decode(sig_text)
    if len(sig) != 64:
        raise LicenseError("Token signature length is invalid.")
    try:
        pub.verify(sig, canonical_payload_bytes(validated))
    except InvalidSignature as exc:
        raise LicenseError("Activation token signature is invalid.") from exc
    except Exception as exc:
        raise LicenseError("Activation token signature is invalid.") from exc
    return validated


def token_fingerprint(token: str) -> str:
    return hashlib.sha256(token.strip().encode("utf-8")).hexdigest()


def make_license_record(token: str, payload: dict) -> dict:
    return {
        "product": PRODUCT_ID,
        "token_fingerprint": token_fingerprint(token),
        "payload": payload,
        "activated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "license_file_version": 1,
    }
