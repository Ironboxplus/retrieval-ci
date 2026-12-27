"""Print the cluster node id of an OpenList identity.key.

The fork (OP/internal/cluster) keeps a node's identity as the 32-byte ed25519
seed in <data>/cluster/identity.key (identity.go: loadOrCreateIdentity,
identityFromSeed). The node id is
    base32(sha256(ed25519_public_key)[:16])   (crypto.go: nodeIDFromPub)
with the standard base32 alphabet, upper case, no padding: 26 characters.

Usage: python derive_node_id.py PATH_TO_identity.key
       python derive_node_id.py --b64 "$CLUSTER_IDENTITY_B64"   (value from the env var, not argv, is safer)
       python derive_node_id.py --env CLUSTER_IDENTITY_B64

Only the node id is printed; the seed never is. The ed25519 public key is derived
here with RFC 8032 arithmetic (standard library only); --selftest checks it
against RFC 8032 test vector 1.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
import sys

P = 2**255 - 19
D = -121665 * pow(121666, P - 2, P) % P
I = pow(2, (P - 1) // 4, P)


def _inv(x: int) -> int:
    return pow(x, P - 2, P)


def _add(p: tuple[int, int], q: tuple[int, int]) -> tuple[int, int]:
    x1, y1 = p
    x2, y2 = q
    t = D * x1 * x2 * y1 * y2 % P
    return (x1 * y2 + x2 * y1) * _inv(1 + t) % P, (y1 * y2 + x1 * x2) * _inv(1 - t) % P


def _mul(p: tuple[int, int], n: int) -> tuple[int, int]:
    r = (0, 1)
    while n:
        if n & 1:
            r = _add(r, p)
        p = _add(p, p)
        n >>= 1
    return r


def _base() -> tuple[int, int]:
    y = 4 * _inv(5) % P
    x2 = (y * y - 1) * _inv(D * y * y + 1) % P
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P:
        x = x * I % P
    if x % 2:
        x = P - x
    return x, y


def public_key(seed: bytes) -> bytes:
    if len(seed) != 32:
        raise ValueError(f"an ed25519 seed is 32 bytes, got {len(seed)}")
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    x, y = _mul(_base(), a)
    return (y | (x & 1) << 255).to_bytes(32, "little")


def node_id(seed: bytes) -> str:
    digest = hashlib.sha256(public_key(seed)).digest()[:16]
    return base64.b32encode(digest).decode().rstrip("=")


def selftest() -> None:
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    want = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    got = public_key(seed).hex()
    if got != want:
        raise SystemExit(f"selftest failed: {got} != {want}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", help="identity.key (32 raw bytes)")
    ap.add_argument("--b64", help="the seed, base64")
    ap.add_argument("--env", help="name of an environment variable holding the seed, base64")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    selftest()
    if args.selftest and not (args.path or args.b64 or args.env):
        print("selftest ok")
        return 0
    if args.path:
        seed = open(args.path, "rb").read()
    elif args.b64:
        seed = base64.b64decode(args.b64)
    elif args.env:
        seed = base64.b64decode(os.environ[args.env])
    else:
        ap.error("give a path, --b64 or --env")
    try:
        print(node_id(seed))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
