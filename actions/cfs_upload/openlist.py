"""Driving one OpenList node from a script: start it, log in, create storages,
PUT files, drain a Cfs volume. Shared by the cfs smoke test (run.py) and the
tier1-to-115 job (actions/tier1/run.py). Standard library only.

The admin password is passed in (OPENLIST_ADMIN_PASSWORD, masked by the
workflow); nothing here prints it, the cluster key or the identity seed.
"""
from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import http.client
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.parse
from pathlib import Path

HOST, PORT = "127.0.0.1", 5244
DEFAULT_SEEDS = ["https://trans.zoterosync.top", "https://op.rnarket.com"]


class ApiError(RuntimeError):
    pass


class Api:
    def __init__(self, password: str):
        self.password = password
        self.token = ""

    def call(self, method: str, path: str, body=None, headers=None, raw=False, timeout=900):
        conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
        h = {"Authorization": self.token} if self.token else {}
        h.update(headers or {})
        data = None
        if body is not None and not hasattr(body, "read"):
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        elif body is not None:
            data = body
        try:
            conn.request(method, path, body=data, headers=h)
            resp = conn.getresponse()
            payload = resp.read()
        finally:
            conn.close()
        if raw:
            return resp.status, payload
        try:
            doc = json.loads(payload)
        except ValueError:
            raise ApiError(f"{method} {path}: HTTP {resp.status}, not JSON: {payload[:200]!r}")
        if doc.get("code") != 200:
            raise ApiError(f"{method} {path}: code {doc.get('code')} {doc.get('message')}")
        return doc.get("data")

    def login(self):
        data = self.call("POST", "/api/auth/login", {"username": "admin", "password": self.password})
        self.token = data["token"]

    def storages(self) -> dict[str, dict]:
        data = self.call("GET", "/api/admin/storage/list?page=1&per_page=100")
        return {s["mount_path"]: s for s in (data.get("content") or [])}

    def create_storage(self, mount: str, driver: str, addition: dict, init_may_fail: bool = False):
        """init_may_fail: the storage is kept even when its Init fails (a 115 Open
        storage with placeholder tokens does, until the cluster hands it a pair);
        the create call then answers 500 but the row exists.

        A data directory kept between runs (a long-lived host rather than a fresh
        runner) already holds the storage: the same driver at the same mount is
        reused as it is, so a 115 pair the cluster handed over is not reset to
        placeholders. Returns the existing row then, None when the storage was created."""
        existing = self.storages().get(mount)
        if existing:
            if existing.get("driver") != driver:
                raise ApiError(f"create {driver} {mount}: the mount holds a {existing.get('driver')} storage")
            print(f"{driver} {mount} exists (status {existing.get('status')!r}), reusing it", flush=True)
            return existing
        body = {"mount_path": mount, "order": 0, "driver": driver, "cache_expiration": 30,
                "remark": "", "addition": json.dumps(addition)}
        try:
            self.call("POST", "/api/admin/storage/create", body)
            return None  # created now: nothing to compare
        except ApiError as exc:
            st = self.storages().get(mount, {})
            if init_may_fail and st:
                print(f"{driver} {mount} created, status {st.get('status')!r} (waiting for credentials)", flush=True)
                return None
            raise ApiError(f"create {driver} {mount}: {exc}; storage status: {st.get('status')!r}")

    def cluster_status(self) -> dict:
        return self.call("GET", "/api/admin/cluster/status")

    def wait_group_member(self, mount: str, timeout: float) -> str:
        """Waits until the node has a link and has received a sync group that lists
        this node's `mount`. Returns the node id. Creating the storage earlier would
        let its placeholder refresh_token be tried against 115 before the group
        keeps this node from refreshing."""
        deadline, last = time.time() + timeout, ""
        while time.time() < deadline:
            st = self.cluster_status()
            member = any(m.get("self") and m.get("mount_path") == mount
                         for g in (st.get("groups") or []) for m in (g.get("members") or []))
            conns = (st.get("stats") or {}).get("connections", 0)
            last = f"active={st.get('active')} connections={conns} groups={len(st.get('groups') or [])}"
            if member and conns > 0:
                return st.get("node_id", "")
            time.sleep(2)
        raise ApiError(f"this node is not a member of a sync group with mount {mount} after {timeout:.0f}s ({last})")

    def wait_work(self, mount: str, timeout: float):
        deadline, st = time.time() + timeout, {}
        while time.time() < deadline:
            st = self.storages().get(mount, {})
            if st.get("status") == "work":
                return
            time.sleep(2)
        raise ApiError(f"storage {mount} not working after {timeout:.0f}s: status {st.get('status')!r}")

    def list_tree(self, path: str, refresh: bool = True) -> list[tuple[str, int]]:
        """Every file under `path` as (absolute path, size)."""
        out = []
        data = self.call("POST", "/api/fs/list", {"path": path, "page": 1, "per_page": 0, "refresh": refresh})
        for e in data.get("content") or []:
            child = path.rstrip("/") + "/" + e["name"]
            if e["is_dir"]:
                out += self.list_tree(child, refresh)
            else:
                out.append((child, e["size"]))
        return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def binary_version(binary: Path) -> str:
    r = subprocess.run([str(binary), "version"], capture_output=True, text=True, timeout=60)
    lines = [ln.strip() for ln in (r.stdout + r.stderr).splitlines() if ln.strip()]
    keep = [ln for ln in lines if ln.split(":")[0] in ("Built At", "Go Version", "Commit ID", "Version", "WebVersion")]
    if r.returncode != 0 or not keep:
        raise ApiError(f"`{binary} version` failed (exit {r.returncode}): {' | '.join(lines)[:300]}")
    return "; ".join(keep)


def write_private(path: Path, data: bytes):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.chmod(path, 0o600)


def write_cluster_files(data: Path, seeds: list[str], label: str, identity_file: str = ""):
    """<data>/cluster/config.json and identity.key, before the server starts.
    The key and the seed come from CLUSTER_PSK / CLUSTER_IDENTITY_B64 (or a file)
    and are never printed. apply_remote must be written out: only a missing
    config.json defaults it to true."""
    psk = os.environ.get("CLUSTER_PSK", "")
    if not psk:
        raise ApiError("--cluster-config needs the CLUSTER_PSK environment variable")
    if identity_file:
        seed = Path(identity_file).read_bytes()
    else:
        b64 = os.environ.get("CLUSTER_IDENTITY_B64", "")
        if not b64:
            raise ApiError("a cluster identity is needed: CLUSTER_IDENTITY_B64 or --identity-key-file")
        try:
            seed = base64.b64decode(b64, validate=True)
        except ValueError:
            raise ApiError("CLUSTER_IDENTITY_B64 is not valid base64")
    if len(seed) != 32:
        raise ApiError(f"the cluster identity must be 32 raw bytes (an ed25519 seed), got {len(seed)}")
    cluster = data / "cluster"
    config = {"enabled": True, "key": psk, "label": label, "addr": "", "seeds": seeds or DEFAULT_SEEDS,
              "apply_remote": True, "announce_interval_sec": 15}
    write_private(cluster / "identity.key", seed)
    write_private(cluster / "config.json", json.dumps(config, indent=2).encode())


def secrets_of(password: str) -> tuple[str, ...]:
    return (password, os.environ.get("CLUSTER_PSK", ""), os.environ.get("CLUSTER_IDENTITY_B64", ""))


def redact(text: str, *secrets: str) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text


def server_log_tail(path: Path, *secrets: str, n: int = 60) -> str:
    try:
        lines = path.read_text(errors="replace").splitlines()[-n:]
    except OSError:
        return "(no log)"
    return redact("\n".join(lines), *secrets)


# "[115] api 60s: total=..." is the 115 driver's call counter and rate-limit wait.
LOG_EXCERPT_PATTERNS = ("[115] api", "[115_open]", "[cluster]", "cfs:", "[cfs]", "WARN", "ERRO")


def server_log_excerpt(path: Path, patterns: tuple[str, ...], *secrets: str, limit: int = 400) -> str:
    """Lines of the server log that contain one of `patterns`, last `limit` of them."""
    try:
        lines = [ln for ln in path.read_text(errors="replace").splitlines() if any(p in ln for p in patterns)]
    except OSError:
        return "(no log)"
    return redact("\n".join(lines[-limit:]), *secrets)


def start_server(binary: Path, data: Path, stats_file: Path, log_path: Path) -> subprocess.Popen:
    # GOTRACEBACK=all: a SIGQUIT (see dump_goroutines) prints every goroutine.
    env = dict(os.environ, CFS_STATS_FILE=str(stats_file), GOTRACEBACK="all")
    # --log-std: the log goes to stdout (our log file) instead of <data>/log.
    return subprocess.Popen([str(binary), "server", "--data", str(data), "--log-std"], env=env,
                            stdout=open(log_path, "wb"), stderr=subprocess.STDOUT)


def wait_ready(api: Api, srv: subprocess.Popen, timeout: float = 120):
    deadline = time.time() + timeout
    while True:
        if srv.poll() is not None:
            raise ApiError(f"server exited early with {srv.returncode}")
        try:
            st, _ = api.call("GET", "/ping", raw=True, timeout=5)
            if st == 200:
                return
        except OSError:
            pass
        if time.time() > deadline:
            raise ApiError(f"server did not answer /ping in {timeout:.0f}s")
        time.sleep(1)


def dump_goroutines(srv: subprocess.Popen, log_path: Path, dest: Path, *secrets: str, wait: float = 20) -> int:
    """SIGQUIT the server (Go prints every goroutine's stack and exits) and copy the
    dump from its log to ``dest``. Returns the number of goroutines in it."""
    start = log_path.stat().st_size
    srv.send_signal(signal.SIGQUIT)
    try:
        srv.wait(wait)
    except subprocess.TimeoutExpired:
        pass
    with open(log_path, "rb") as f:
        f.seek(start)
        text = f.read().decode("utf-8", "replace")
    i = text.find("SIGQUIT")
    dump = redact(text[i:] if i >= 0 else text, *secrets)
    dest.write_text(dump, encoding="utf-8")
    return dump.count("goroutine ")


def stop_server(srv: subprocess.Popen | None, timeout: float = 120):
    if srv is not None and srv.poll() is None:
        srv.send_signal(signal.SIGTERM)
        try:
            srv.wait(timeout)
        except subprocess.TimeoutExpired:
            srv.kill()


def setup_backend(api: Api, kind: str, mount: str, *, backend_dir: str = "", wait: float = 300,
                  cluster: bool = False, cluster_wait: float = 120) -> str:
    """Creates the storage the Cfs volume lives on and waits until it works.
    Returns the cluster node id ("" without a cluster)."""
    node = ""
    if kind == "local":
        if not backend_dir:
            raise ApiError("a local backend needs a directory")
        Path(backend_dir).mkdir(parents=True, exist_ok=True)
        # Storages made through the API get no driver defaults: without
        # show_hidden the volume's dot folders (packs, log) are not listed.
        api.create_storage(mount, "Local", {"root_folder_path": backend_dir, "show_hidden": True})
    elif kind == "115":
        if cluster:
            node = api.wait_group_member(mount, cluster_wait)
            print(f"cluster: node {node} linked, sync group lists {mount}", flush=True)
        # Placeholder tokens: the cluster replaces them with the group's pair.
        api.create_storage(mount, "115 Open", {
            "root_folder_id": "0", "access_token": "pending", "refresh_token": "pending",
            "limit_rate": 1, "page_size": 200, "remove_way": "trash"}, init_may_fail=True)
    else:
        raise ApiError(f"unknown backend {kind!r}")
    api.wait_work(mount, wait)
    print("backend storage works", flush=True)
    return node


def create_cfs(api: Api, mount: str, remote_path: str, state_dir: str, *, threshold: str = "64MiB",
               transfers: int = 4, lease_ttl: str = "5m", stage_max: str = "", wait: float = 180):
    addition = {"root_folder_path": "/", "remote_path": remote_path, "state_dir": state_dir,
                "threshold": threshold, "transfers": transfers, "meta_inflight": 1,
                "ack": "staged", "pack_max_bytes": "128MiB", "lease_ttl": lease_ttl}
    if stage_max:
        addition["stage_max_bytes"] = stage_max
    existing = api.create_storage(mount, "Cfs", addition)
    if existing:  # reused: it must be the volume and settings this run asks for
        have = json.loads(existing.get("addition") or "{}")
        differ = {k: (have.get(k), v) for k, v in addition.items() if str(have.get(k)) != str(v)}
        if differ:
            raise ApiError(f"Cfs {mount} exists with other settings (have, want): {differ}")
        if existing.get("status") != "work":
            # Loaded at start-up from the kept data directory before the cluster handed the 115 storage a
            # working pair (the stored access token had expired): a Cfs storage does not retry its backend by
            # itself. The backend works now (setup_backend waited for it); updating the row re-initialises it.
            print(f"Cfs {mount} reused with status {existing.get('status')!r}: re-initialising it", flush=True)
            api.call("POST", "/api/admin/storage/update", existing)
    api.wait_work(mount, wait)
    print(f"cfs storage {mount} works", flush=True)


# tache task states (github.com/OpenListTeam/tache state.go): 2 succeeded, 4 canceled, 7 failed (no retry left).
TASK_SUCCEEDED, TASK_ENDED = 2, (2, 4, 7)
SOURCE_MOUNT_PREFIX = "/runner-src"


def put_file(api: Api, mount: str, rel: str, src: Path, timeout: float = 3600) -> float:
    """Writes the local file `src` to `mount`/`rel` through a copy task, not PUT /api/fs/put.

    A PUT body can be read only once, so the Cfs driver first caches the whole file in the server's temp dir
    and refuses unless the file plus 1 GiB stays free there (drivers/cfs/driver.go seekableSource and
    checkTempSpace). On cfscan (25 GB disk, about 1 GB free) that failed every arXiv run from 2026-11-17, and
    the cache is not bounded by the volume's stage_max_bytes at all. A copy task from a Local storage hands Cfs
    a stream it reads by range from the file itself (a SeekableStream), so nothing is written to the temp dir.
    A copy keeps the source name, so the Local storage is rooted at a private directory holding one symlink
    named as the target (the Local driver opens and stats through it); both live for this one copy."""
    start = time.time()
    name = Path(rel).name
    holder = Path(tempfile.mkdtemp(prefix="runner-src-"))
    (holder / name).symlink_to(src.resolve())
    source = f"{SOURCE_MOUNT_PREFIX}/{holder.name}"
    try:
        created = api.call("POST", "/api/admin/storage/create", {
            "mount_path": source, "order": 0, "driver": "Local", "cache_expiration": 0, "remark": "",
            "addition": json.dumps({"root_folder_path": str(holder), "show_hidden": True})})
    except BaseException:
        shutil.rmtree(holder, ignore_errors=True)
        raise
    try:
        parent = Path(rel).parent.as_posix()
        dst_dir = mount if parent == "." else f"{mount}/{parent}"
        data = api.call("POST", "/api/fs/copy", {"src_dir": source, "dst_dir": dst_dir, "names": [name],
                                                 "overwrite": True})
        tasks = (data or {}).get("tasks") or []
        if len(tasks) != 1:
            raise ApiError(f"put {rel}: copy started {len(tasks)} task(s): {data}")
        tid, deadline, info = tasks[0]["id"], time.time() + timeout, tasks[0]
        while info.get("state") not in TASK_ENDED:
            if time.time() > deadline:
                raise ApiError(f"put {rel}: copy task {tid} not done after {timeout:.0f}s: {info.get('status')}")
            time.sleep(0.2 if time.time() - start < 5 else 2)
            info = api.call("POST", f"/api/task/copy/info?tid={urllib.parse.quote(tid)}")
        if info.get("state") != TASK_SUCCEEDED:
            raise ApiError(f"put {rel}: copy task {tid} state {info.get('state')}: {info.get('error')}")
        api.call("POST", f"/api/task/copy/delete?tid={urllib.parse.quote(tid)}")
    finally:
        try:
            api.call("POST", f"/api/admin/storage/delete?id={created['id']}")
        finally:
            shutil.rmtree(holder, ignore_errors=True)
    return time.time() - start


def put_files(api: Api, mount: str, files: dict[str, Path], concurrency: int) -> float:
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        futs = [pool.submit(put_file, api, mount, rel, p) for rel, p in files.items()]
        for fu in concurrent.futures.as_completed(futs):
            fu.result()
    return time.time() - start


def maintain(api: Api, mount: str, timeout: float = 3600) -> tuple[dict, float]:
    """Cfs "maintain": flushes every staged file and the log, writes a checkpoint
    and hands the writer lease back. Blocks until done."""
    start = time.time()
    res = api.call("POST", "/api/fs/other", {"path": mount, "method": "maintain"}, timeout=timeout)
    return res, time.time() - start


def read_stats(stats_file: Path) -> dict:
    return json.loads(stats_file.read_text())


def list_files(api: Api, mount: str) -> dict[str, int]:
    """Files of a storage as {path relative to the mount: size}."""
    prefix = mount.rstrip("/") + "/"
    return {p[len(prefix):]: s for p, s in api.list_tree(mount, refresh=False)}


def read_file(api: Api, mount: str, rel: str) -> bytes:
    """Reads through WebDAV (Basic auth); falls back to the raw URL of /api/fs/get."""
    quoted = urllib.parse.quote(f"{mount}/{rel}")
    basic = base64.b64encode(f"admin:{api.password}".encode()).decode()
    status, payload = api.call("GET", "/dav" + quoted, headers={"Authorization": "Basic " + basic}, raw=True)
    if status == 200:
        return payload
    dav_status = status
    info = api.call("POST", "/api/fs/get", {"path": f"{mount}/{rel}"})
    url = info["raw_url"]
    if url.startswith("http"):
        url = urllib.parse.urlparse(url)._replace(scheme="", netloc="").geturl()
    status, payload = api.call("GET", url, raw=True)
    if status != 200:
        raise ApiError(f"read {rel}: dav HTTP {dav_status}, raw_url HTTP {status}")
    return payload
