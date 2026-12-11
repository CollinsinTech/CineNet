from __future__ import annotations

import base64
import json
import os
from datetime import date, datetime
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


# Public verification key. The private signing key must NEVER be included here.
PUBLIC_KEY_PEM = b"""-----BEGIN PUBLIC KEY-----
MCowBQYDK2VwAyEA/oL7AbhgQoBVFX27BzyWV/PMg71N1oEF9m0hKwq+OEw=
-----END PUBLIC KEY-----"""

PRODUCT_ID = "CINENET_STUDIO"
LICENSE_VERSION = 1


class LicenseError(Exception):
    """Raised when a CineNet license is invalid or expired."""


def _license_directory() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    directory = base / "CineNetStudio"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _license_path() -> Path:
    return _license_directory() / "license.json"


def _decode_base64url(value: str) -> bytes:
    try:
        padded = value + "=" * (-len(value) % 4)
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except Exception as exc:
        raise LicenseError("The activation token contains invalid encoding.") from exc


def verify_token(token: str) -> dict:
    token = str(token).strip()
    parts = token.split(".")

    if len(parts) != 3 or parts[0] != "CNET1":
        raise LicenseError("Invalid CineNet activation token format.")

    payload_bytes = _decode_base64url(parts[1])
    signature = _decode_base64url(parts[2])

    try:
        public_key = serialization.load_pem_public_key(PUBLIC_KEY_PEM)
        if not isinstance(public_key, Ed25519PublicKey):
            raise LicenseError("The embedded verification key is invalid.")

        # Verify the original payload bytes, not re-serialized JSON.
        public_key.verify(signature, payload_bytes)
    except LicenseError:
        raise
    except Exception as exc:
        raise LicenseError(
            "Invalid activation token. It may be altered or signed by an untrusted key."
        ) from exc

    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except Exception as exc:
        raise LicenseError("The activation token contains invalid license data.") from exc

    if not isinstance(payload, dict):
        raise LicenseError("Invalid license payload.")

    if payload.get("product_id") != PRODUCT_ID:
        raise LicenseError("This license was not issued for CineNet Studio.")

    if payload.get("license_version") != LICENSE_VERSION:
        raise LicenseError("This license version is not supported.")

    required = ("license_id", "customer_name", "customer_email", "issued_at")
    for field in required:
        if not isinstance(payload.get(field), str) or not payload[field].strip():
            raise LicenseError(f"License is missing required information: {field}.")

    try:
        issued = date.fromisoformat(payload["issued_at"])
    except ValueError as exc:
        raise LicenseError("Invalid license issue date.") from exc

    if issued > date.today():
        raise LicenseError("This license has an invalid future issue date.")

    lifetime = payload.get("is_lifetime")
    license_type = payload.get("license_type")

    if not isinstance(lifetime, bool):
        raise LicenseError("Invalid license duration.")

    if lifetime and license_type != "LIFETIME":
        raise LicenseError("License duration information does not match.")

    if not lifetime and license_type != "TIME_LIMITED":
        raise LicenseError("License duration information does not match.")

    expires_at = payload.get("expires_at")

    if lifetime:
        if expires_at is not None:
            raise LicenseError("Lifetime license has inconsistent expiry information.")
    else:
        if not isinstance(expires_at, str):
            raise LicenseError("License expiry date is missing.")
        try:
            expiry = date.fromisoformat(expires_at)
        except ValueError as exc:
            raise LicenseError("Invalid license expiry date.") from exc

        if expiry < issued:
            raise LicenseError("License expiry date is invalid.")

        if date.today() > expiry:
            raise LicenseError(f"License expired on {expires_at}.")

    return payload


def save_license_record(token: str, payload: dict) -> None:
    # Verify again before storing.
    verified = verify_token(token)

    record = {
        "token": token.strip(),
        "payload": verified,
        "activated_at": datetime.now().astimezone().isoformat(),
    }

    path = _license_path()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(record, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def license_status() -> dict:
    try:
        path = _license_path()

        if not path.exists():
            return {
                "licensed": False,
                "status": "Not activated",
            }

        record = json.loads(path.read_text(encoding="utf-8"))
        token = record.get("token", "")
        payload = verify_token(token)

        return {
            "licensed": True,
            "status": "Active",
            "customer_name": payload.get("customer_name", ""),
            "customer_email": payload.get("customer_email", ""),
            "license_id": payload.get("license_id", ""),
            "license_type": payload.get("license_type", ""),
            "lifetime": payload.get("is_lifetime", False),
            "expires_at": payload.get("expires_at"),
            "activated_at": record.get("activated_at", ""),
        }

    except Exception as exc:
        return {
            "licensed": False,
            "status": "Invalid or expired",
            "error": str(exc),
        }


def delete_stored_license() -> None:
    path = _license_path()
    if path.exists():
        path.unlink()
