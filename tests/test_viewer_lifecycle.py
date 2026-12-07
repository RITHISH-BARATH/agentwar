"""Tests for automatic post-match replay viewer lifecycle and port cleanup."""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import sys
import time
import unittest
import urllib.request

from client.viewer import LocalViewer
from viewer_lifecycle import (
    DEFAULT_REPLAY_TIMEOUT_SEC,
    REPLAY_BANNER_PREFIX,
    ReplayLifecycleManager,
    get_replay_timeout_sec,
)


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


class TestViewerLifecycle(unittest.TestCase):
    def test_default_and_env_timeout_config(self) -> None:
        orig = os.environ.get("REPLAY_TIMEOUT_SEC")
        try:
            os.environ.pop("REPLAY_TIMEOUT_SEC", None)
            self.assertEqual(get_replay_timeout_sec(), DEFAULT_REPLAY_TIMEOUT_SEC)

            os.environ["REPLAY_TIMEOUT_SEC"] = "45"
            self.assertEqual(get_replay_timeout_sec(), 45.0)

            os.environ["REPLAY_TIMEOUT_SEC"] = "invalid"
            self.assertEqual(get_replay_timeout_sec(), DEFAULT_REPLAY_TIMEOUT_SEC)
        finally:
            if orig is None:
                os.environ.pop("REPLAY_TIMEOUT_SEC", None)
            else:
                os.environ["REPLAY_TIMEOUT_SEC"] = orig

    def test_match_completion_replay_period_and_port_release(self) -> None:
        viewer = LocalViewer(port=3120)
        port = viewer.start()
        self.assertIsNotNone(port)
        assert port is not None

        async def fake_runner_loop() -> None:
            loop = asyncio.get_running_loop()
            stop_event = asyncio.Event()
            loop.add_signal_handler(signal.SIGINT, stop_event.set)
            try:
                print(f"{REPLAY_BANNER_PREFIX}http://127.0.0.1:{port}/ (press Ctrl+C to exit)")
                # Viewer must be reachable during the replay period.
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=2) as resp:
                    self.assertEqual(resp.status, 200)
                await stop_event.wait()
            finally:
                loop.remove_signal_handler(signal.SIGINT)
                viewer.stop()

        t0 = time.monotonic()
        mgr = ReplayLifecycleManager(timeout_sec=0.25)
        mgr.run_with_lifecycle(lambda: asyncio.run(fake_runner_loop()))
        elapsed = time.monotonic() - t0

        # Did not terminate before the viewing period (~0.25s).
        self.assertGreaterEqual(elapsed, 0.20)
        # Port is released after automatic shutdown.
        self.assertTrue(_port_is_free(port))

    def test_unexpected_agent_exit_and_idempotent_cleanup(self) -> None:
        orig_stdout = sys.stdout
        mgr = ReplayLifecycleManager(timeout_sec=10.0)

        with self.assertRaises(RuntimeError):
            def failing_run() -> None:
                print(f"{REPLAY_BANNER_PREFIX}http://127.0.0.1:3125/")
                raise RuntimeError("simulated crash")

            mgr.run_with_lifecycle(failing_run)

        self.assertIs(sys.stdout, orig_stdout)
        # Cleanup must be idempotent.
        mgr.cleanup()
        mgr.cleanup()

    def test_keyboard_interruption_cleans_up_stdout_and_timer(self) -> None:
        orig_stdout = sys.stdout
        mgr = ReplayLifecycleManager(timeout_sec=10.0)

        def interrupted_run() -> None:
            print(f"{REPLAY_BANNER_PREFIX}http://127.0.0.1:3126/")
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            mgr.run_with_lifecycle(interrupted_run)

        self.assertIs(sys.stdout, orig_stdout)
        self.assertIsNone(mgr._timer)

    def test_repeated_match_sessions_reuse_port_cleanly(self) -> None:
        for _ in range(2):
            viewer = LocalViewer(port=3130)
            port = viewer.start()
            self.assertEqual(port, 3130)

            async def session() -> None:
                loop = asyncio.get_running_loop()
                stop_event = asyncio.Event()
                loop.add_signal_handler(signal.SIGINT, stop_event.set)
                try:
                    print(f"{REPLAY_BANNER_PREFIX}http://127.0.0.1:{port}/")
                    await stop_event.wait()
                finally:
                    loop.remove_signal_handler(signal.SIGINT)
                    viewer.stop()

            ReplayLifecycleManager(timeout_sec=0.1).run_with_lifecycle(
                lambda: asyncio.run(session())
            )
            self.assertTrue(_port_is_free(3130))


if __name__ == "__main__":
    unittest.main()
