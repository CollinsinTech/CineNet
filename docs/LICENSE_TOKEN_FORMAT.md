# CineNet Studio Offline License Token Format (v1)

This document defines the exact offline activation token format shared by:

- `cinenet_license_generator.html` (owner-side token generator)
- `cinenet_studio/licensing/license_core.py` (desktop verifier)

The two implementations MUST remain byte-for-byte compatible for payload canonicalization and signature verification.

## Security model

- Algorithm: **Ed25519** (EdDSA)
- Private key: used only by the owner-side HTML generator (imported locally, never embedded)
- Public key: embedded in CineNet Studio desktop app (`EMBEDDED_PUBLIC_KEY_RAW_B64`)
- Verification: fully offline, no network/server/database
- The raw activation token is **not stored** after activation; the app stores a verified local license record and revalidates it on startup.

## Payload schema (exact)

The signed payload is a JSON object with these exact keys:

| Field | Type | Required | Notes |
|---|---|---:|---|
| `product` | string | yes | Must be `"CINENET_STUDIO"` |
| `license_id` | string | yes | Unique license ID (generator uses cryptographically secure random bytes) |
| `customer_name` | string | yes | Customer full name/company |
| `customer_email` | string | yes | Customer email |
| `issued_at` | string | yes | ISO date `YYYY-MM-DD` |
| `expires_at` | string | yes | ISO date `YYYY-MM-DD`, or empty string `""` for lifetime |
| `lifetime` | boolean | yes | `true` only for lifetime licenses |
| `license_type` | string | yes | `lifetime`, `monthly`, `3-month`, `6-month`, `yearly` |
| `format_version` | integer | yes | Must be `1` |

No extra fields are allowed. Missing fields are rejected.

### Semantic rules

- `product` must equal `CINENET_STUDIO`.
- `format_version` must equal `1`.
- `license_type` must be one of the allowed values.
- `lifetime=true` => `license_type="lifetime"` and `expires_at=""`.
- `lifetime=false` => `expires_at` is a valid `YYYY-MM-DD` on/after `issued_at`.
- Expired licenses are rejected.
- Issue date more than 2 days in the future is rejected (small clock-skew tolerance).

## Canonicalization (exact)

The signature is computed over the **canonical JSON bytes** of the payload.

Canonicalization rules (shared):
- UTF-8 encoding.
- JSON object keys sorted lexicographically (Unicode code-point order; payload keys are ASCII so JS/Python match exactly).
- No insignificant whitespace.
- Separators are `,` and `:`.
- Strings are JSON-escaped.
- Booleans are `true` / `false`.
- Integers are base-10 with no exponent.
- Floating-point numbers are not allowed.

## Signature

- Algorithm: Ed25519
- Signed message: `canonical_payload_bytes` (UTF-8 bytes of canonical payload JSON)
- Signature encoding: base64url, no `=` padding

## Token envelope

The activation token is a base64url(no padding) encoding of UTF-8 JSON envelope.

Envelope fields (exact):

| Field | Type | Value |
|---|---|---|
| `alg` | string | `"Ed25519"` |
| `tv` | integer | `1` |
| `payload` | object | payload object above |
| `sig` | string | base64url(no padding) Ed25519 signature |

Envelope canonicalization is also deterministic (same canonical JSON rules) before base64url encoding.

## Verification procedure (desktop)

1. Base64url-decode token to UTF-8 JSON.
2. Parse envelope object; require exact keys `{alg,payload,sig,tv}`.
3. Validate `alg == "Ed25519"` and `tv == 1`.
4. Validate payload schema/types/semantic rules.
5. Canonicalize payload and verify Ed25519 signature using embedded public key.
6. Accept only if signature and all checks pass.

## Key management

- Generate keys with `python tools/generate_license_keys.py --out-dir tools/keys`.
- Back up the private key securely (encrypted/offline). Do not commit it.
- Embed the generated `public_key_raw_base64` into `cinenet_studio/licensing/license_core.py` as `EMBEDDED_PUBLIC_KEY_RAW_B64`.
- Import the matching private key PEM into `cinenet_license_generator.html`.
- Never regenerate/replace production keys accidentally; the generator script refuses overwrite unless `--force` is used.

## Test vectors

See `tests/licensing/token_vectors.json` for shared vectors used by compatibility tests.
