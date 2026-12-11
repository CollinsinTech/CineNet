from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .license_core import LicenseError, make_license_record, validate_payload, token_fingerprint

APP_DIR_NAME = "CineNet Studio"
LICENSE_FILE_NAME = "license.json"


def get_license_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        base = Path(appdata)
    else:
        base = Path.home() / "AppData" / "Roaming"
    return base / APP_DIR_NAME


def get_license_path() -> Path:
    return get_license_dir() / LICENSE_FILE_NAME


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except Exception:
        pass


def _dpapi_protect(data: bytes) -> bytes | None:
    """Protect bytes with Windows DPAPI (CurrentUser). Returns None if unavailable."""
    try:
        import ctypes
        from ctypes import wintypes

        class DATA_BLOB(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]

        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32
        in_buf = ctypes.create_string_buffer(data, len(data))
        in_blob = DATA_BLOB(len(data), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_byte)))
        out_blob = DATA_BLOB()
        if not crypt32.CryptProtectData(ctypes.byref(in_blob), "CineNetStudioLicense", None, None, None, 0, ctypes.byref(out_blob)):
            return None
        try:
            return ctypes.string_at(out_blob.pbData, out_blob.cbData)
        finally:
            kernel32.LocalFree(out_blob.pbData)
    except Exception:
        return None


def _dpapi_unprotect(data: bytes) -> bytes | None:
    try:
        import ctypes
        from ctypes import wintypes

        class DATA_BLOB(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]

        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32
        in_buf = ctypes.create_string_buffer(data, len(data))
        in_blob = DATA_BLOB(len(data), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_byte)))
        out_blob = DATA_BLOB()
        if not crypt32.CryptUnprotectData(ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob)):
            return None
        try:
            return ctypes.string_at(out_blob.pbData, out_blob.cbData)
        finally:
            kernel32.LocalFree(out_blob.pbData)
    except Exception:
        return None


def save_license_record(token: str, payload: dict) -> Path:
    """Save verified license locally. Stores payload record; protects token hash marker with DPAPI when available."""
    record = make_license_record(token, payload)
    # Store minimal activation proof (payload + fingerprint). The raw token is not stored.
    # Also store a DPAPI-protected fingerprint blob on Windows for local tamper resistance.
    protected = _dpapi_protect(record["token_fingerprint"].encode("utf-8"))
    if protected:
        import base64
        record["dpapi_fingerprint"] = base64.b64encode(protected).decode("ascii")
    _atomic_write_json(get_license_path(), record)
    return get_license_path()


def load_stored_license() -> dict | None:
    path = get_license_path()
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(record, dict) or record.get("product") != "CINENET_STUDIO":
        return None
    payload = record.get("payload")
    if not isinstance(payload, dict):
        return None
    # If DPAPI blob exists, verify it matches fingerprint (Windows local binding/tamper signal).
    dpapi = record.get("dpapi_fingerprint")
    fp = record.get("token_fingerprint")
    if dpapi and isinstance(fp, str):
        try:
            import base64
            unprotected = _dpapi_unprotect(base64.b64decode(dpapi, validate=True))
            if unprotected is None or unprotected.decode("utf-8") != fp:
                return None
        except Exception:
            return None
    try:
        validated = validate_payload(payload)
    except Exception:
        return None
    return {
        "status": "active",
        "payload": validated,
        "activated_at": record.get("activated_at"),
        "license_path": str(path),
        "token_fingerprint": fp,
    }


def delete_stored_license() -> bool:
    path = get_license_path()
    if path.exists():
        path.unlink()
        return True
    return False


def license_status() -> dict:
    info = load_stored_license()
    if info:
        payload = info["payload"]
        return {
            "licensed": True,
            "status": "Active",
            "customer_name": payload.get("customer_name", ""),
            "customer_email": payload.get("customer_email", ""),
            "license_id": payload.get("license_id", ""),
            "license_type": payload.get("license_type", ""),
            "issued_at": payload.get("issued_at", ""),
            "expires_at": payload.get("expires_at", ""),
            "lifetime": payload.get("lifetime", False),
            "activated_at": info.get("activated_at", ""),
            "license_path": info.get("license_path", ""),
        }
    return {
        "licensed": False,
        "status": "Not activated",
        "customer_name": "",
        "customer_email": "",
        "license_id": "",
        "license_type": "",
        "issued_at": "",
        "expires_at": "",
        "lifetime": False,
        "activated_at": "",
        "license_path": str(get_license_path()),
    }
