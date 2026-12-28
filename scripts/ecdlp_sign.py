#!/usr/bin/env python3
"""ECDSA-SHA256 signer for ecdlp.live ecdlp-80 submissions.

The secret x recovered by Pollard's rho doubles as the ECDSA private
key. The canonical message is

    ecdlp.live|v1|<curve_id>|<round>|<handle>

signed with RFC 6979 deterministic nonces (HMAC-SHA256), encoded as
IEEE P1363 fixed-width r||s (10 bytes each for ecdlp-80), with low-s
canonicalization. No third-party dependencies.

Usage:
    ecdlp_sign.py --x <hex> --round <int> --handle unixpickle
    ecdlp_sign.py --x <hex> --round <int> --handle unixpickle \
        --verify https://ecdlp.live
    ecdlp_sign.py --x <hex> --round <int> --handle unixpickle \
        --submit https://ecdlp.live --compute-ms 12648300 \
        --public-key-hex 03eb2c7cf71938a6391c73
"""

import argparse
import hashlib
import hmac
import json
import sys
import urllib.request

P = 2**80 - 65                            # 0xffffffffffffffffffbf
A = -3
B = 5
N = 0xFFFFFFFFFE820EF79BAB               # group order, prime (20 hex digits)
GX = 7
GY = 0x1112B53010172EDF2664
COORD_BYTES = 10                         # ceil(bitlen(N) / 8)
CURVE_ID = "ecdlp-80"


def _add(p, q):
    if p is None:
        return q
    if q is None:
        return p
    x1, y1 = p
    x2, y2 = q
    if x1 == x2 and (y1 + y2) % P == 0:
        return None
    if p == q:
        m = (3 * x1 * x1 + A) * pow(2 * y1, -1, P) % P
    else:
        m = (y2 - y1) * pow(x2 - x1, -1, P) % P
    x3 = (m * m - x1 - x2) % P
    return (x3, (m * (x1 - x3) - y1) % P)


def scalar_mul(k, point=(GX, GY)):
    result = None
    addend = point
    while k:
        if k & 1:
            result = _add(result, addend)
        addend = _add(addend, addend)
        k >>= 1
    return result


def _int2octets(x):
    return x.to_bytes(COORD_BYTES, "big")


def _bits2int(h):
    # Leftmost bitlen(N) bits of the hash (digest_bits > bitlen(N)).
    return int.from_bytes(h, "big") >> (len(h) * 8 - N.bit_length())


def _rfc6979_candidates(priv, h):
    bx = _int2octets(priv) + _int2octets(_bits2int(h) % N)
    v = b"\x01" * 32
    k = b"\x00" * 32
    k = hmac.new(k, v + b"\x00" + bx, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    k = hmac.new(k, v + b"\x01" + bx, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    while True:
        v = hmac.new(k, v, hashlib.sha256).digest()
        candidate = _bits2int(v)
        if 1 <= candidate < N:
            yield candidate
        k = hmac.new(k, v + b"\x00", hashlib.sha256).digest()
        v = hmac.new(k, v, hashlib.sha256).digest()


def sign(priv, message):
    """Return P1363 r||s bytes for ECDSA-SHA256 over `message`."""
    h = hashlib.sha256(message).digest()
    z = _bits2int(h)
    for nonce in _rfc6979_candidates(priv, h):
        r_point = scalar_mul(nonce)
        r = r_point[0] % N
        if r == 0:
            continue
        s = pow(nonce, -1, N) * (z + r * priv) % N
        if s == 0:
            continue
        if s > N // 2:  # low-s canonicalization
            s = N - s
        return _int2octets(r) + _int2octets(s)
    raise AssertionError("unreachable")


def verify(pub, sig, message):
    """Verify a P1363 signature against an affine public point."""
    if len(sig) != 2 * COORD_BYTES:
        return False
    r = int.from_bytes(sig[:COORD_BYTES], "big")
    s = int.from_bytes(sig[COORD_BYTES:], "big")
    if not (1 <= r < N and 1 <= s < N):
        return False
    z = _bits2int(hashlib.sha256(message).digest())
    w = pow(s, -1, N)
    point = _add(scalar_mul(z * w % N), scalar_mul(r * w % N, pub))
    return point is not None and point[0] % N == r


def canonical_message(curve_id, round_, handle, binding=None):
    parts = ["ecdlp.live", "v1", curve_id, str(round_), handle]
    if binding:
        parts.append(binding)
    return "|".join(parts).encode()


def _post(base_url, path, payload):
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "User-Agent": "metal-rho-ecdlp-sign/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(body)
        except json.JSONDecodeError:
            return e.code, {"raw": body}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True, help="secret x, hex (with or without 0x)")
    ap.add_argument("--round", required=True, type=int)
    ap.add_argument("--handle", default="unixpickle")
    ap.add_argument("--curve-id", default=CURVE_ID)
    ap.add_argument("--binding", default=None)
    ap.add_argument("--verify", metavar="BASE_URL",
                    help="POST to {BASE_URL}/api/verify after signing")
    ap.add_argument("--submit", metavar="BASE_URL",
                    help="POST to {BASE_URL}/api/submissions after signing")
    ap.add_argument("--compute-ms", type=int, default=None)
    ap.add_argument("--public-key-hex", default=None,
                    help="compressed public key hex, for submission payload")
    args = ap.parse_args()

    priv = int(args.x, 16)
    assert 1 <= priv < N, "x out of range"
    message = canonical_message(args.curve_id, args.round, args.handle, args.binding)
    sig = sign(priv, message)
    print(sig.hex())

    # Local sanity: x*G must verify the signature.
    if not verify(scalar_mul(priv), sig, message):
        print("local verification FAILED", file=sys.stderr)
        return 1
    print("local verification: PASS", file=sys.stderr)

    payload = {
        "curve_id": args.curve_id,
        "round": args.round,
        "handle": args.handle,
        "signature_hex": sig.hex(),
    }
    if args.binding:
        payload["binding"] = args.binding
    if args.public_key_hex:
        payload["public_key_hex"] = args.public_key_hex

    if args.verify:
        status, body = _post(args.verify, "/api/verify", payload)
        print(f"POST /api/verify -> {status}: {json.dumps(body)}", file=sys.stderr)
    if args.submit:
        if args.compute_ms is not None:
            payload["compute_ms"] = args.compute_ms
        status, body = _post(args.submit, "/api/submissions", payload)
        print(f"POST /api/submissions -> {status}: {json.dumps(body)}", file=sys.stderr)
        # 201/202 = accepted; 409 duplicate_handle expected when re-testing
        # a round unixpickle already submitted.
        if status not in (201, 202, 409):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
