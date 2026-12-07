"""Benchmark Phase 4 vs Phase 3 on bomb-tactical scenarios and turn latency.

Usage:
    .venv/bin/python -m tests.benchmark_phase4
"""

from __future__ import annotations

import time
import tracemalloc

import play
from client import BoardState, PlacedBomb, StartInfo, TurnState
from strategy import WorldModel, choose_search_move, evaluate_bomb_options
from strategy.bombs import blast_zone


def _make_state(
    *,
    pos: tuple[int, int],
    opp: tuple[int, int] | None,
    obstacles: list[tuple[int, int]],
    trails: list[tuple[int, int]],
    has_bomb: bool = False,
    placed: PlacedBomb | None = None,
    t: int = 5,
) -> tuple[StartInfo, TurnState, WorldModel]:
    start = StartInfo(
        match_id="bench-p4",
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
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
    )
    state = TurnState(
        t=t,
        pos=pos,
        opp=opp,
        trails=trails,
        pickup=False,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
        deadline_ms=3000,
        board=board,
    )
    world = WorldModel.from_start(start)
    world.update_from_turn(state)
    return start, state, world


def run_comparison() -> None:
    # 1. Imminent blast escape: Phase 3 without bomb danger could stay in (4,5) blast;
    #    Phase 4 exits the 3x3 blast zone.
    _, state1, world1 = _make_state(
        pos=(4, 5),
        opp=(8, 8),
        obstacles=[],
        trails=[],
        placed=PlacedBomb(pos=(4, 4), pt=4, cd=None),
        t=5,
    )
    res1 = choose_search_move(world1, max_depth=3, time_budget_ms=150.0)
    escaped = res1.direction is not None and world1.simulate_move(res1.direction) not in blast_zone((4, 4))

    # 2. Offensive trap bomb: Phase 3 only moves; Phase 4 places bomb to trap opp.
    start2, state2, _ = _make_state(
        pos=(1, 1),
        opp=(0, 0),
        obstacles=[(1, 0), (0, 2)],
        trails=[(0, 1)],
        has_bomb=True,
        t=6,
    )
    m_state2 = play.setup_match(start2, {"matches": 0, "wins": 0, "draws": 0, "losses": 0, "total_turns": 0, "history": []})
    act2 = play.on_turn(state2, m_state2, {})

    # 3. Defensive pocket-escape bomb
    start3, state3, _ = _make_state(
        pos=(2, 2),
        opp=(8, 8),
        obstacles=[],
        trails=[(3, 1), (3, 2), (3, 3), (2, 3), (1, 3), (0, 3), (3, 0)],
        has_bomb=True,
        t=8,
    )
    m_state3 = play.setup_match(start3, {"matches": 0, "wins": 0, "draws": 0, "losses": 0, "total_turns": 0, "history": []})
    act3 = play.on_turn(state3, m_state3, {})

    print("Phase 4 Bomb-Tactical Checks")
    print(f"  1. Imminent blast escape : {'PASS' if escaped else 'FAIL'} (move={res1.direction})")
    print(f"  2. Offensive trap bomb   : {'PASS' if act2.kind == 'BOMB' else 'FAIL'} (action={act2})")
    print(f"  3. Defensive escape bomb : {'PASS' if act3.kind == 'BOMB' else 'FAIL'} (action={act3})")


def run_latency(num_turns: int = 100) -> None:
    t_state = {"matches": 0, "wins": 0, "draws": 0, "losses": 0, "total_turns": 0, "history": []}
    start = StartInfo(
        match_id="bench-p4-lat",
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
        has_bomb = (i % 4 == 0)
        board.update_from_turn(
            t=i, pos=pos, opp=vis_opp, trails=[(0, 0), (1, 1)], pickup=(i % 7 == 0), has_bomb=has_bomb, placed=None, strikes=0
        )
        state = TurnState(
            t=i, pos=pos, opp=vis_opp, trails=[(0, 0), (1, 1)], pickup=(i % 7 == 0), has_bomb=has_bomb, placed=None, strikes=0, deadline_ms=3000, board=board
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

    print(f"\nPhase 4 Latency ({num_turns} turns, with bomb evaluation)")
    print(f"  on_turn Wall: avg={sum(wall_ms)/len(wall_ms):.2f} ms | p95={p95_w:.2f} ms | max={wall_ms[-1]:.2f} ms")
    print(f"  on_turn CPU : avg={sum(cpu_ms)/len(cpu_ms):.2f} ms | p95={p95_c:.2f} ms | max={cpu_ms[-1]:.2f} ms")
    print(f"  Peak Traced Mem: {peak / 1024.0:.2f} KB")


if __name__ == "__main__":
    run_comparison()
    run_latency()
