"""The OpenList server's TCP connections to the outside, as the kernel sees them.

The Cfs stats count the bytes a store PUT reads from its source, not the bytes
the drive took: a PUT whose connection crawls looks the same as one that moves.
`ss -tin` gives, per connection, what the peer acknowledged (bytes_acked), the
round trip, the kernel's delivery-rate estimate, retransmissions and what is
queued, so a minute-to-minute sample shows whether bytes leave the runner and
how fast. Loopback (the API, the downloaders' proxy) is left out.
"""
from __future__ import annotations

import json
import re
import subprocess
import time

_NUM = r"([0-9.]+)"
_FIELDS = {
    "bytes_sent": re.compile(r"\bbytes_sent:(\d+)"),
    "bytes_acked": re.compile(r"\bbytes_acked:(\d+)"),
    "bytes_retrans": re.compile(r"\bbytes_retrans:(\d+)"),
    "notsent": re.compile(r"\bnotsent:(\d+)"),
    "rtt_ms": re.compile(r"\brtt:" + _NUM + "/"),
    "cwnd": re.compile(r"\bcwnd:(\d+)"),
    "retrans_total": re.compile(r"\bretrans:\d+/(\d+)"),
    "lastsnd_ms": re.compile(r"\blastsnd:(\d+)"),
    "lastack_ms": re.compile(r"\blastack:(\d+)"),
}
_RATE = re.compile(r"\bdelivery_rate ([0-9.]+)([KMG]?)bps")
_SCALE = {"": 1, "K": 1e3, "M": 1e6, "G": 1e9}


def sample(pid: int) -> list[dict]:
    """One row per established non-loopback connection of ``pid``."""
    try:
        out = subprocess.run(["ss", "-tinpH", "state", "established"], capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows, cur = [], None
    for line in out.splitlines():
        if not line.startswith((" ", "\t")):
            cur = None
            parts = line.split()
            # Recv-Q Send-Q Local Peer users:(...)
            if len(parts) < 4 or f"pid={pid}," not in line:
                continue
            peer = parts[3]
            if peer.startswith(("127.", "[::1]", "[::ffff:127.")):
                continue
            cur = {"local": parts[2], "peer": peer, "send_q": int(parts[1])}
            rows.append(cur)
        elif cur is not None:
            m = re.match(r"\s*(cubic|bbr\w*|reno|htcp|vegas|westwood)(?=\s)", line)
            if m:
                cur["cc"] = m.group(1)
            for key, rx in _FIELDS.items():
                m = rx.search(line)
                if m:
                    cur[key] = float(m.group(1)) if key == "rtt_ms" else int(m.group(1))
            m = _RATE.search(line)
            if m:
                cur["delivery_bps"] = float(m.group(1)) * _SCALE[m.group(2)]
    return rows


def acked(pid: int) -> dict[tuple[str, str], int]:
    """bytes_acked per (local, peer) connection of ``pid``."""
    return {(r["local"], r["peer"]): r.get("bytes_acked", 0) for r in sample(pid)}


class Sockets:
    """Samples kept for the artifact, and a one-line digest of the change since
    the previous sample for the live status."""

    def __init__(self, pid: int, log_path):
        self.pid, self.log_path = pid, log_path
        self.prev: dict[tuple[str, str], int] = {}
        self.prev_t = 0.0

    def digest(self) -> str:
        now, rows = time.time(), sample(self.pid)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%H:%M:%SZ", time.gmtime(now)), "conns": rows}) + "\n")
        acked = {(r["local"], r["peer"]): r.get("bytes_acked", 0) for r in rows}
        dt = now - self.prev_t if self.prev_t else 0
        moved = sum(max(0, a - self.prev.get(p, 0)) for p, a in acked.items())
        self.prev, self.prev_t = acked, now
        busy = [r for r in rows if r.get("send_q", 0) or r.get("notsent", 0)]
        rtts = sorted(r["rtt_ms"] for r in rows if "rtt_ms" in r)
        retrans = sum(r.get("bytes_retrans", 0) for r in rows)
        sent = sum(r.get("bytes_sent", 0) for r in rows)
        rate = f"{moved / 1e6 / (dt / 60):.0f} MB/min acked" if dt else "first sample"
        rtt = f"rtt {rtts[len(rtts) // 2]:.0f}ms" if rtts else "rtt -"
        loss = f"retx {100 * retrans / sent:.1f}%" if sent else "retx -"
        ccs = "/".join(sorted({r["cc"] for r in rows if "cc" in r})) or "?"
        return f"{ccs} {len(rows)} conn ({len(busy)} sending) {rate}, {rtt}, {loss}"
