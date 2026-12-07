"""Automatic post-match replay viewer shutdown lifecycle for AgentWars.

Without modifying `client/`, `client/runner.py` waits indefinitely on
`stop_event.wait()` after printing `[viewer] View match replay at ...` when
`lobby_done` completes. This module observes that post-match banner and
schedules an idempotent shutdown signal after `REPLAY_TIMEOUT_SEC` (default
120s), ensuring the viewer closes and releases its port automatically.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
from collections.abc import Callable
from typing import Any, TextIO

DEFAULT_REPLAY_TIMEOUT_SEC = 120.0
REPLAY_BANNER_PREFIX = "[viewer] View match replay at "


def get_replay_timeout_sec(default: float = DEFAULT_REPLAY_TIMEOUT_SEC) -> float:
    """Read `REPLAY_TIMEOUT_SEC` from the environment (0 disables auto-shutdown)."""
    raw = os.getenv("REPLAY_TIMEOUT_SEC")
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return max(0.0, value)


class _LineWatchingStream:
    """Non-intrusive stdout wrapper that triggers a callback on banner match."""

    def __init__(
        self,
        wrapped: TextIO,
        trigger_prefix: str,
        on_match: Callable[[], None],
    ) -> None:
        self._wrapped = wrapped
        self._trigger_prefix = trigger_prefix
        self._on_match = on_match
        self._buf = ""
        self._lock = threading.Lock()

    def write(self, text: str) -> int:
        written = self._wrapped.write(text)
        if not text:
            return written
        matched = False
        with self._lock:
            self._buf += text
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                if line.startswith(self._trigger_prefix):
                    matched = True
        if matched:
            self._on_match()
        return written

    def flush(self) -> None:
        self._wrapped.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class ReplayLifecycleManager:
    """Manages idempotent post-match replay timeout and process cleanup."""

    def __init__(
        self,
        *,
        timeout_sec: float | None = None,
        on_timeout: Callable[[], None] | None = None,
    ) -> None:
        self.timeout_sec = (
            get_replay_timeout_sec() if timeout_sec is None else max(0.0, timeout_sec)
        )
        self._on_timeout = on_timeout if on_timeout is not None else self._send_sigint
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._triggered = False
        self._cleaned_up = False
        self._orig_stdout: TextIO | None = None

    @staticmethod
    def _send_sigint() -> None:
        os.kill(os.getpid(), signal.SIGINT)

    def schedule_shutdown(self) -> None:
        """Start the post-match replay countdown (idempotent, once per session)."""
        with self._lock:
            if self._cleaned_up or self._timer is not None or self.timeout_sec <= 0.0:
                return
            timer = threading.Timer(self.timeout_sec, self._fire_timeout)
            timer.daemon = True
            timer.name = "agentwars-replay-timeout"
            self._timer = timer
            timer.start()

    def _fire_timeout(self) -> None:
        with self._lock:
            if self._cleaned_up or self._triggered:
                return
            self._triggered = True
        try:
            self._on_timeout()
        except OSError:
            pass

    def cleanup(self) -> None:
        """Cancel any pending timer and restore stdout (safe to call repeatedly)."""
        with self._lock:
            self._cleaned_up = True
            timer = self._timer
            self._timer = None
            orig_stdout = self._orig_stdout
            self._orig_stdout = None

        if timer is not None:
            timer.cancel()
        if orig_stdout is not None and sys.stdout is not orig_stdout:
            sys.stdout = orig_stdout

    def run_with_lifecycle(self, fn: Callable[[], Any]) -> Any:
        """Run `fn()` while watching for the replay banner and guaranteeing cleanup."""
        with self._lock:
            self._cleaned_up = False
            self._triggered = False
            self._orig_stdout = sys.stdout

        sys.stdout = _LineWatchingStream(  # type: ignore[assignment]
            self._orig_stdout,
            REPLAY_BANNER_PREFIX,
            self.schedule_shutdown,
        )
        try:
            return fn()
        finally:
            self.cleanup()
