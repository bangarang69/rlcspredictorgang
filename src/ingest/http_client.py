"""HTTP client with disk caching, rate limiting and retry/backoff.

Every successful JSON response is saved under data/raw/, so a re-run reads from disk
instead of calling the API again. Pass refresh=True to force a new download.
"""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import requests

from src.common import get_logger

log = get_logger("http")


class RateLimited(Exception):
    """The API kept answering 429 Too Many Requests: stop calling it for this run."""


class RateLimiter:
    """Enforces a minimum gap between calls and an optional cap per rolling hour."""

    def __init__(self, min_interval: float, hourly_limit: int | None = None, on_call=None):
        """on_call: called once per request sent (e.g. to count usage for the page's quota bars)."""
        self.min_interval = min_interval
        self.on_call = on_call
        self.hourly_limit = hourly_limit
        self.last_call = 0.0
        self.calls_last_hour: deque = deque()

    def wait(self):
        # Wall-clock time, not time.monotonic(): on macOS the monotonic clock stops while the
        # computer sleeps, which stalled a long pull overnight.
        now = time.time()
        if self.hourly_limit:
            while self.calls_last_hour and now - self.calls_last_hour[0] > 3600:
                self.calls_last_hour.popleft()
            if len(self.calls_last_hour) >= self.hourly_limit:
                resume_at = self.calls_last_hour[0] + 3601
                log.info("Hourly limit of %s reached, waiting %.0f min", self.hourly_limit, (resume_at - now) / 60)
                while time.time() < resume_at:   # short naps, so a sleep/wake cycle can't stall us
                    time.sleep(min(60, max(0.0, resume_at - time.time())))
        gap = time.time() - self.last_call
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap)
        self.last_call = time.time()
        self.calls_last_hour.append(self.last_call)
        if self.on_call:
            self.on_call()


class CachedClient:
    def __init__(self, base_url: str, headers: dict, max_retries: int = 5, backoff_base: float = 2.0,
                 abort_on_rate_limit: bool = False):
        """abort_on_rate_limit: raise RateLimited when every attempt at a request was refused with 429,
        instead of returning None and moving on to the next request (which would be refused too)."""
        self.base_url = base_url.rstrip("/")
        self.abort_on_rate_limit = abort_on_rate_limit
        self.session = requests.Session()
        self.session.headers.update(headers)
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.stats = {"fetched": 0, "cached": 0, "failed": 0}

    def get_json(self, path_or_url: str, params: dict | None, cache_file: Path, limiter: RateLimiter,
                 refresh: bool = False, method: str = "GET") -> dict | None:
        """Return JSON from cache_file if present (and not refresh), else fetch, cache and return it."""
        if cache_file.exists() and not refresh:
            self.stats["cached"] += 1
            return json.loads(cache_file.read_text(encoding="utf-8"))

        url = path_or_url if path_or_url.startswith("http") else self.base_url + path_or_url
        only_429 = True
        for attempt in range(1, self.max_retries + 1):
            limiter.wait()
            try:
                if method == "POST":
                    response = self.session.post(url, data=params, timeout=60)
                else:
                    response = self.session.get(url, params=params, timeout=60)
            except requests.RequestException as exc:
                log.warning("Network error on %s (attempt %s): %s", url, attempt, exc)
                only_429 = False
                time.sleep(self.backoff_base ** attempt)
                continue
            if response.status_code == 200:
                data = response.json()
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(data), encoding="utf-8")
                self.stats["fetched"] += 1
                return data
            if response.status_code == 429 or response.status_code >= 500:
                only_429 = only_429 and response.status_code == 429
                wait = self.backoff_base ** attempt * (10 if response.status_code == 429 else 1)
                retry_after = response.headers.get("Retry-After", "")
                if response.status_code == 429 and retry_after.isdigit():
                    wait = max(wait, min(int(retry_after), 600))     # the server says how long; cap at 10 min
                log.warning("HTTP %s on %s, retrying in %.0fs", response.status_code, url, wait)
                time.sleep(wait)
                continue
            log.error("HTTP %s on %s %s: %s", response.status_code, url, params or "", response.text[:300])
            only_429 = False
            break
        self.stats["failed"] += 1
        if only_429 and self.abort_on_rate_limit:
            raise RateLimited(f"{url} refused {self.max_retries} attempts with HTTP 429")
        return None
