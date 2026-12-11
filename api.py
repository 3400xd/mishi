from __future__ import annotations

import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

import httpx
import orjson

from config import BotConfig


class RateLimitedAPI:
    """Fast persistent HTTP/1.1 client with strict <= 3 req/sec sliding-window limiter."""

    def __init__(self, cfg: BotConfig):
        self.cfg = cfg
        self._req_times: deque[float] = deque()
        self.client = httpx.Client(
            base_url=cfg.base_url,
            headers={
                "X-Auth-Token": cfg.token,
                "Connection": "keep-alive",
                "Accept": "application/json",
            },
            timeout=httpx.Timeout(connect=3.0, read=5.0, write=3.0, pool=3.0),
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
        )
        self.last_rtt_ms: float = 0.0

    def close(self) -> None:
        self.client.close()

    def _wait_rate_limit(self) -> None:
        now = time.monotonic()
        # Keep timestamps in last 1.02s window; max 3 requests per second
        while self._req_times and now - self._req_times[0] >= 1.02:
            self._req_times.popleft()
        if len(self._req_times) >= 3:
            sleep_for = 1.025 - (now - self._req_times[0])
            if sleep_for > 0:
                time.sleep(sleep_for)
            now = time.monotonic()
            while self._req_times and now - self._req_times[0] >= 1.02:
                self._req_times.popleft()
        # Also keep gentle spacing when possible
        if self._req_times:
            gap = now - self._req_times[-1]
            if gap < 0.08:
                time.sleep(0.08 - gap)
        self._req_times.append(time.monotonic())

    def get_arena(self) -> tuple[int, dict[str, Any]]:
        self._wait_rate_limit()
        t0 = time.monotonic()
        resp = self.client.get("/api/arena")
        self.last_rtt_ms = (time.monotonic() - t0) * 1000.0
        try:
            data = orjson.loads(resp.content)
        except Exception:
            data = {"raw": resp.text}
        return resp.status_code, data

    def post_move(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        self._wait_rate_limit()
        t0 = time.monotonic()
        body = orjson.dumps(payload)
        resp = self.client.post(
            "/api/move",
            content=body,
            headers={"Content-Type": "application/json"},
        )
        self.last_rtt_ms = (time.monotonic() - t0) * 1000.0
        try:
            data = orjson.loads(resp.content)
        except Exception:
            data = {"raw": resp.text}
        return resp.status_code, data

    def get_rounds(self) -> tuple[int, dict[str, Any]]:
        self._wait_rate_limit()
        t0 = time.monotonic()
        resp = self.client.get("/api/rounds")
        self.last_rtt_ms = (time.monotonic() - t0) * 1000.0
        try:
            data = orjson.loads(resp.content)
        except Exception:
            data = {"raw": resp.text}
        return resp.status_code, data

    def get_logs(self) -> tuple[int, list[dict[str, Any]]]:
        self._wait_rate_limit()
        t0 = time.monotonic()
        resp = self.client.get("/api/logs")
        self.last_rtt_ms = (time.monotonic() - t0) * 1000.0
        try:
            data = orjson.loads(resp.content)
        except Exception:
            data = []
        return resp.status_code, data if isinstance(data, list) else []

    @staticmethod
    def parse_iso_utc(s: str) -> float:
        # Handles Go nanosecond RFC3339 like 2026-12-11T16:06:40.304718357Z
        s = s.rstrip("Z")
        if "." in s:
            head, frac = s.split(".", 1)
            frac = (frac[:6]).ljust(6, "0")
            s = f"{head}.{frac}"
        dt = datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
        return dt.timestamp()
