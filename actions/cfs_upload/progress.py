"""Live progress of a long job as a commit status on the commit it runs.

GitHub shows a job's log only once the job is over, so a status (context
"<job>/progress", description up to 140 characters, linked to the run) is how
its speed is seen while it runs: `gh api repos/<repo>/commits/<sha>/statuses`,
or the status icon beside the commit. Needs GITHUB_TOKEN with statuses: write;
without it nothing is posted. A failed post is ignored: progress is not worth
failing the job for.
"""
from __future__ import annotations

import collections
import json
import os
import time
import urllib.request


class Progress:
    def __init__(self, context: str, window_s: float = 300):
        self.context, self.window_s = context, window_s
        self.token = os.environ.get("GITHUB_TOKEN", "")
        self.repo = os.environ.get("GITHUB_REPOSITORY", "")
        self.sha = os.environ.get("GITHUB_SHA", "")
        server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
        self.url = f"{server}/{self.repo}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
        self.samples: collections.deque = collections.deque()
        self.started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def rate(self, done: int, nbytes: int) -> tuple[float, float]:
        """Items and MB per minute over the last window."""
        now = time.time()
        self.samples.append((now, done, nbytes))
        while len(self.samples) > 2 and now - self.samples[0][0] > self.window_s:
            self.samples.popleft()
        t0, d0, b0 = self.samples[0]
        dt = max(now - t0, 1e-9) / 60
        return (done - d0) / dt, (nbytes - b0) / 1e6 / dt

    def update(self, done: int, nbytes: int, extra: str = "") -> str:
        per_min, mb_min = self.rate(done, nbytes)
        text = f"{done} up ({nbytes/1e9:.2f} GB), {per_min:.0f}/min {mb_min:.0f} MB/min; {extra}"
        self.post("pending", text)
        return text

    def stop_requested(self) -> bool:
        """Whether someone set the status "<context>/stop" on this commit (any state):
        `gh api repos/<repo>/statuses/<sha> -f state=failure -f context=<job>/stop`.
        A stop that way drains and commits what the job holds; a cancel can't.
        Only a stop set after this job started counts: a rerun of the commit runs."""
        if not (self.token and self.repo and self.sha):
            return False
        stop = self.context.rsplit("/", 1)[0] + "/stop"
        req = urllib.request.Request(
            f"https://api.github.com/repos/{self.repo}/commits/{self.sha}/statuses?per_page=100",
            headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return any(s.get("context") == stop and s.get("created_at", "") >= self.started
                           for s in json.load(r))
        except (OSError, ValueError):
            return False

    def finish(self, ok: bool, text: str):
        self.post("success" if ok else "failure", text)

    def post(self, state: str, text: str):
        if not (self.token and self.repo and self.sha):
            return
        body = json.dumps({"state": state, "context": self.context, "description": text[:140],
                           "target_url": self.url}).encode()
        req = urllib.request.Request(
            f"https://api.github.com/repos/{self.repo}/statuses/{self.sha}", data=body, method="POST",
            headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json"})
        try:
            urllib.request.urlopen(req, timeout=10).close()
        except OSError:
            pass
