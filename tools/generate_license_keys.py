#!/usr/bin/env python3
"""Generate an Ed25519 key pair for CineNet Studio offline licensing.

Usage:
  python tools/generate_license_keys.py --out-dir tools/keys

This creates:
  - cinenet_ed25519_private.key  (PKCS8 PEM, UNENCRYPTED)  KEEP SECRET
  - cinenet_ed25519_public.pem   (SubjectPublicKeyInfo PEM)
  - cinenet_ed25519_public.json  (metadata + raw public key base64)

SECURITY NOTES:
- The private key signs licenses. Anyone with it can generate valid licenses.
- Store the private key on encrypted/offline storage. Back it up securely.
- NEVER copy the private key into the CineNet Studio app or repository.
- The public key is safe to embed in the desktop app.
- This script refuses to overwrite existing key files unless --force is passed.
"""
from __future__ import annotations

import argparse
import base64
import json
from datetime import datetime, timezone
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="tools/keys", help="Output directory for key files")
    ap.add_argument("--name", default="cinenet_ed25519", help="Base filename")
    ap.add_argument("--force", action="store_true", help="Overwrite existing files (DANGEROUS)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    priv_path = out / f"{args.name}_private.key"
    pub_path = out / f"{args.name}_public.pem"
    pub_json = out / f"{args.name}_public.json"

    existing = [p for p in (priv_path, pub_path, pub_json) if p.exists()]
    if existing and not args.force:
        print("ERROR: Refusing to overwrite existing key files:")
        for p in existing:
            print(f"  - {p}")
        print("Use --force only if you intentionally want to rotate keys.")
        return 2

    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()

    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = pub.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    raw_pub = pub.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    raw_pub_b64 = base64.b64encode(raw_pub).decode("ascii")

    priv_path.write_bytes(priv_pem)
    pub_path.write_bytes(pub_pem)
    pub_json.write_text(json.dumps({
        "algorithm": "Ed25519",
        "product": "CINENET_STUDIO",
        "name": args.name,
        "public_key_pem": pub_pem.decode("utf-8"),
        "public_key_raw_base64": raw_pub_b64,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "notes": "Embed public_key_raw_base64 in cinenet_studio/licensing/license_core.py as EMBEDDED_PUBLIC_KEY_RAW_B64. Import private key PEM into cinenet_license_generator.html."
    }, indent=2), encoding="utf-8")

    print("Ed25519 key pair generated.")
    print(f"Private key (SECRET): {priv_path}")
    print(f"Public key PEM:       {pub_path}")
    print(f"Public key JSON:      {pub_json}")
    print("")
    print("Public key raw (base64) for embedding in CineNet Studio:")
    print(raw_pub_b64)
    print("")
    print("IMPORTANT: Back up the private key securely and do NOT commit it to source control.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
