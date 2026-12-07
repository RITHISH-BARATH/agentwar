"""Benchmark Phase 1 vs Phase 2 vs Phase 3 on tactical scenarios and latency.

Usage:
    .venv/bin/python -m tests.benchmark_phase3
"""

from __future__ import annotations

import random
import time
import tracemalloc

import play
from client import BoardState, StartInfo, TurnState
from strategy import StrategyWeights, WorldModel, choose_best_move, choose_search_move


def _make_state(
    pos: tuple[int, int],
    opp: tuple[int, int] | None,
    obstacles: list[tuple[int, int]],
    trails: list[tuple[int, int]],
    t: int = 3,
) -> tuple[StartInfo, TurnState, WorldModel]:
    start = StartInfo(
        match_id="bench-p3",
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


def run_comparison(trials: int = 200) -> None:
    scenarios = [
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
            "Avoid close-quarters opp trap",
            (4, 4),
            (4, 6),
            [(3, 3), (3, 4), (3, 5), (5, 4)],
            [(4, 3), (5, 5)],
            {(4, 5)},
        ),
    ]

    rng = random.Random(42)
    p1_ok = 0
    p2_ok = 0
    p3_ok = 0
    total = len(scenarios) * trials

    for _, pos, opp, obstacles, trails, bad_dests in scenarios:
        _, state, world = _make_state(pos, opp, obstacles, trails)
        legal = play.safe_legal_moves(state)

        for _ in range(trials):
            d1 = rng.choice(legal)
            if state.board.simulate_move(d1) not in bad_dests:
                p1_ok += 1

        d2, _ = choose_best_move(world, StrategyWeights())
        if d2 is not None and world.simulate_move(d2) not in bad_dests:
            p2_ok += trials

        d3 = choose_search_move(world, weights=StrategyWeights(), max_depth=3, time_budget_ms=150.0).direction
        if d3 is not None and world.simulate_move(d3) not in bad_dests:
            p3_ok += trials

    print(f"Tactical Comparison ({total} decisions across {len(scenarios)} scenarios)")
    print(f"  Phase 1 (Random)          : {100.0 * p1_ok / total:.1f}% ({p1_ok}/{total})")
    print(f"  Phase 2 (1-ply Territory) : {100.0 * p2_ok / total:.1f}% ({p2_ok}/{total})")
    print(f"  Phase 3 (Search + Opp)    : {100.0 * p3_ok / total:.1f}% ({p3_ok}/{total})")


def run_latency(num_turns: int = 100) -> None:
    t_state = {"matches": 0, "wins": 0, "draws": 0, "losses": 0, "total_turns": 0, "history": []}
    start = StartInfo(
        match_id="bench-p3-lat",
        resume_token="r",
        you="A",
        size=9,
        pos=(0, 0),
        opp_start=(8, 8),
        obstacles=[(2, 2), (2, 6), (6, 2), (6, 6)],
        turn_timeout_ms=3000,
        max_strikes=3,
    )
    board = BoardState.from_start(size=9, you="A", pos=(0, 0), opp_start=(8, 8), obstacles=start.obstacles)
    m_state = play.setup_match(start, t_state)

    tracemalloc.start()
    wall_ms: list[float] = []
    cpu_ms: list[float] = []

    for i in range(1, num_turns + 1):
        pos = (i % 9, (i * 2) % 9)
        if pos in start.obstacles:
            pos = (4, 4)
        opp = ((8 - i) % 9, (8 - i * 2) % 9)
        vis_opp = opp if abs(opp[0] - pos[0]) <= 2 and abs(opp[1] - pos[1]) <= 2 else None
        board.update_from_turn(
            t=i, pos=pos, opp=vis_opp, trails=[(0, 0), (1, 1)], pickup=False, has_bomb=False, placed=None, strikes=0
        )
        state = TurnState(
            t=i, pos=pos, opp=vis_opp, trails=[(0, 0), (1, 1)], pickup=False, has_bomb=False, placed=None, strikes=0, deadline_ms=3000, board=board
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

    print(f"\nPhase 3 Latency ({num_turns} turns, max_depth=3, budget<=200ms)")
    print(f"  on_turn Wall: avg={sum(wall_ms)/len(wall_ms):.2f} ms | p95={p95_w:.2f} ms | max={wall_ms[-1]:.2f} ms")
    print(f"  on_turn CPU : avg={sum(cpu_ms)/len(cpu_ms):.2f} ms | p95={p95_c:.2f} ms | max={cpu_ms[-1]:.2f} ms")
    print(f"  Peak Traced Mem: {peak / 1024.0:.2f} KB")


if __name__ == "__main__":
    run_comparison()
    run_latency()
