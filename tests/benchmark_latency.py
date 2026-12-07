"""Offline agent-only latency and memory benchmark for play.py callbacks.

Measures ONLY `setup_match`, `on_turn`, and `on_match_end` on synthetic
TurnState snapshots (no mock game engine or network overhead).

Usage:
    .venv/bin/python -m tests.benchmark_latency --turns 200
"""

from __future__ import annotations

import argparse
import time
import tracemalloc

import play
from client import BoardState, EndInfo, PlacedBomb, StartInfo, TurnState


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * pct))
    return sorted_vals[idx]


def run_benchmark(num_turns: int) -> None:
    t_state = {
        "matches": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "total_turns": 0,
        "history": [],
    }
    start = StartInfo(
        match_id="bench-001",
        resume_token="bench-resume",
        you="A",
        size=9,
        pos=(0, 0),
        opp_start=(8, 8),
        obstacles=[(2, 2), (2, 6), (6, 2), (6, 6)],
        turn_timeout_ms=3000,
        max_strikes=3,
    )
    board = BoardState.from_start(
        size=start.size,
        you=start.you,
        pos=start.pos,
        opp_start=start.opp_start,
        obstacles=start.obstacles,
    )

    tracemalloc.start()
    c0 = time.process_time_ns()
    m_state = play.setup_match(start, t_state)
    setup_ms = (time.process_time_ns() - c0) / 1_000_000.0

    turn_wall_ms: list[float] = []
    turn_cpu_ms: list[float] = []

    for i in range(1, num_turns + 1):
        pos = (i % 9, (i * 2) % 9)
        opp = ((8 - i) % 9, (8 - i * 2) % 9)
        trails = [(r, c) for r in range(max(0, pos[0] - 1), min(9, pos[0] + 1)) for c in range(max(0, pos[1] - 1), min(9, pos[1] + 1)) if (r, c) != pos][:3]
        placed = PlacedBomb(pos=(4, 4), pt=max(1, i - 1), cd=2) if i % 10 == 0 else None
        board.update_from_turn(
            t=i,
            pos=pos,
            opp=opp if abs(opp[0] - pos[0]) <= 2 and abs(opp[1] - pos[1]) <= 2 else None,
            trails=trails,
            pickup=(i % 7 == 0),
            has_bomb=(i % 5 == 0),
            placed=placed,
            strikes=0,
        )
        state = TurnState(
            t=i,
            pos=pos,
            opp=board.opp,
            trails=trails,
            pickup=board.pickup,
            has_bomb=board.has_bomb,
            placed=placed,
            strikes=0,
            deadline_ms=3000,
            board=board,
        )

        w0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        _ = play.on_turn(state, m_state, t_state)
        turn_cpu_ms.append((time.process_time_ns() - c0) / 1_000_000.0)
        turn_wall_ms.append((time.perf_counter_ns() - w0) / 1_000_000.0)

    c0 = time.process_time_ns()
    play.on_match_end(EndInfo(winner="A", reason="BENCH", t=num_turns, you="A"), m_state, t_state)
    end_ms = (time.process_time_ns() - c0) / 1_000_000.0

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    turn_wall_ms.sort()
    turn_cpu_ms.sort()

    print(f"Benchmark ({num_turns} synthetic turns)")
    print(f"  setup_match CPU : {setup_ms:.4f} ms")
    print(f"  on_match_end CPU: {end_ms:.4f} ms")
    print(
        f"  on_turn Wall    : avg={sum(turn_wall_ms)/len(turn_wall_ms):.4f} ms | "
        f"p95={_percentile(turn_wall_ms, 0.95):.4f} ms | max={turn_wall_ms[-1]:.4f} ms"
    )
    print(
        f"  on_turn CPU     : avg={sum(turn_cpu_ms)/len(turn_cpu_ms):.4f} ms | "
        f"p95={_percentile(turn_cpu_ms, 0.95):.4f} ms | max={turn_cpu_ms[-1]:.4f} ms"
    )
    print(f"  Peak Traced Mem : {peak_bytes / 1024.0:.2f} KB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--turns", type=int, default=200)
    args = parser.parse_args()
    run_benchmark(max(1, args.turns))
