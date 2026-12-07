"""Benchmark Phase 2 strategy vs Phase 1 random baseline on tactical scenarios and latency.

Usage:
    .venv/bin/python -m tests.benchmark_phase2
"""

from __future__ import annotations

import random
import time
import tracemalloc

import play
from client import BoardState, StartInfo, TurnState
from strategy import StrategyWeights, WorldModel, choose_best_move


def _make_state(
    pos: tuple[int, int],
    opp: tuple[int, int] | None,
    obstacles: list[tuple[int, int]],
    trails: list[tuple[int, int]],
    t: int = 3,
) -> tuple[StartInfo, TurnState, WorldModel]:
    start = StartInfo(
        match_id="bench-p2",
        resume_token="r",
        you="A",
        size=9,
        pos=pos,
        opp_start=opp or (8, 8),
        obstacles=obstacles,
        turn_timeout_ms=3000,
        max_strikes=3,
    )
    board = BoardState.from_start(
        size=9, you="A", pos=pos, opp_start=start.opp_start, obstacles=obstacles
    )
    board.update_from_turn(
        t=t,
        pos=pos,
        opp=opp,
        trails=trails,
        pickup=False,
        has_bomb=False,
        placed=None,
        strikes=0,
    )
    state = TurnState(
        t=t,
        pos=pos,
        opp=opp,
        trails=trails,
        pickup=False,
        has_bomb=False,
        placed=None,
        strikes=0,
        deadline_ms=3000,
        board=board,
    )
    world = WorldModel.from_start(start)
    world.update_from_turn(state)
    return start, state, world


def run_tactical_comparison(trials: int = 200) -> None:
    """Compare Phase 2 vs Phase 1 random on survival/pocket-avoidance scenarios."""
    scenarios = [
        # (name, pos, opp, obstacles, trails, bad_dests)
        (
            "Avoid 0-exit corner trap",
            (1, 1),
            (8, 8),
            [(0, 1), (1, 0)],
            [(2, 2)],
            {(0, 0)},
        ),
        (
            "Avoid 4-cell walled pocket",
            (1, 2),
            (7, 7),
            [(0, 2), (2, 0), (2, 1), (2, 2)],
            [],
            {(0, 0), (0, 1), (1, 0), (1, 1)},
        ),
        (
            "Escape trail corridor",
            (4, 4),
            (4, 6),
            [(3, 3), (3, 4), (3, 5), (5, 3), (5, 4)],
            [(4, 3), (5, 5)],
            {(4, 5)},  # adjacent to opp (4,6) with fewer exits
        ),
    ]

    rng = random.Random(42)
    p1_safe = 0
    p2_safe = 0
    total = len(scenarios) * trials

    for _, pos, opp, obstacles, trails, bad_dests in scenarios:
        _, state, world = _make_state(pos, opp, obstacles, trails)
        legal = play.safe_legal_moves(state)

        for _ in range(trials):
            # Phase 1 random choice
            d1 = rng.choice(legal)
            if state.board.simulate_move(d1) not in bad_dests:
                p1_safe += 1

            # Phase 2 choice
            d2, _ = choose_best_move(world, StrategyWeights())
            if d2 is not None and world.simulate_move(d2) not in bad_dests:
                p2_safe += 1

    print(f"Tactical Survival Comparison ({total} decisions across {len(scenarios)} scenarios)")
    print(f"  Phase 1 (Random) safe-choice rate : {100.0 * p1_safe / total:.1f}% ({p1_safe}/{total})")
    print(f"  Phase 2 (World+Territory) rate    : {100.0 * p2_safe / total:.1f}% ({p2_safe}/{total})")


def run_latency_benchmark(num_turns: int = 200) -> None:
    t_state = {
        "matches": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "total_turns": 0,
        "history": [],
    }
    start = StartInfo(
        match_id="bench-p2-lat",
        resume_token="r",
        you="A",
        size=9,
        pos=(0, 0),
        opp_start=(8, 8),
        obstacles=[(2, 2), (2, 6), (6, 2), (6, 6)],
        turn_timeout_ms=3000,
        max_strikes=3,
    )
    board = BoardState.from_start(
        size=9, you="A", pos=(0, 0), opp_start=(8, 8), obstacles=start.obstacles
    )
    m_state = play.setup_match(start, t_state)

    tracemalloc.start()
    wall_ms: list[float] = []
    cpu_ms: list[float] = []

    for i in range(1, num_turns + 1):
        pos = (i % 9, (i * 2) % 9)
        if pos in start.obstacles:
            pos = (4, 4)
        opp = ((8 - i) % 9, (8 - i * 2) % 9)
        board.update_from_turn(
            t=i,
            pos=pos,
            opp=opp if abs(opp[0] - pos[0]) <= 2 and abs(opp[1] - pos[1]) <= 2 else None,
            trails=[(0, 0), (1, 1)],
            pickup=False,
            has_bomb=False,
            placed=None,
            strikes=0,
        )
        state = TurnState(
            t=i,
            pos=pos,
            opp=board.opp,
            trails=[(0, 0), (1, 1)],
            pickup=False,
            has_bomb=False,
            placed=None,
            strikes=0,
            deadline_ms=3000,
            board=board,
        )
        w0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        _ = play.on_turn(state, m_state, t_state)
        cpu_ms.append((time.process_time_ns() - c0) / 1_000_000.0)
        wall_ms.append((time.perf_counter_ns() - w0) / 1_000_000.0)

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    wall_ms.sort()
    cpu_ms.sort()
    p95_w = wall_ms[min(len(wall_ms) - 1, int(len(wall_ms) * 0.95))]
    p95_c = cpu_ms[min(len(cpu_ms) - 1, int(len(cpu_ms) * 0.95))]

    print(f"\nPhase 2 Latency ({num_turns} turns)")
    print(f"  on_turn Wall: avg={sum(wall_ms)/len(wall_ms):.4f} ms | p95={p95_w:.4f} ms | max={wall_ms[-1]:.4f} ms")
    print(f"  on_turn CPU : avg={sum(cpu_ms)/len(cpu_ms):.4f} ms | p95={p95_c:.4f} ms | max={cpu_ms[-1]:.4f} ms")
    print(f"  Peak Traced Mem: {peak / 1024.0:.2f} KB")


if __name__ == "__main__":
    run_tactical_comparison()
    run_latency_benchmark()
