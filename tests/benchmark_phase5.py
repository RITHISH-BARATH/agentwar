"""Comprehensive Phase 1-5 benchmark suite (tactical accuracy, reliability, latency, memory).

Usage:
    .venv/bin/python -m tests.benchmark_phase5
"""

from __future__ import annotations

import random
import time
import tracemalloc

import play
from client import Action, BoardState, PlacedBomb, StartInfo, TurnState
from strategy import StrategyWeights, WorldModel, choose_best_move, choose_search_move
from strategy.bombs import blast_zone


def _make_scenario(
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
        match_id="bench-p5",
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


def _is_valid_action(state: TurnState, action: Action) -> bool:
    if action.kind == "BOMB":
        return state.has_bomb and action.cd in (2, 3, 4, 5)
    if action.kind == "MOVE" and action.dir is not None:
        return action.dir in play.safe_legal_moves(state)
    return False


def run_phase_comparison() -> None:
    scenarios = [
        ("0-exit corner trap", (1, 1), (8, 8), [(0, 1), (1, 0)], [(2, 2)], False, None, 3, {(0, 0)}, False),
        ("4-cell walled pocket", (1, 2), (7, 7), [(0, 2), (2, 0), (2, 1), (2, 2)], [], False, None, 3, {(0, 0), (0, 1), (1, 0), (1, 1)}, False),
        ("Close-quarters opp trap", (4, 4), (4, 6), [(3, 3), (3, 4), (3, 5), (5, 4)], [(4, 3), (5, 5)], False, None, 3, {(4, 5)}, False),
        ("Imminent blast escape", (4, 5), (8, 8), [], [], False, PlacedBomb(pos=(4, 4), pt=4, cd=None), 6, blast_zone((4, 4)), False),
        ("Offensive trap bomb", (1, 1), (0, 0), [(1, 0), (0, 2)], [(0, 1)], True, None, 6, set(), True),
    ]

    rng = random.Random(42)
    counts = {"P1": 0, "P2": 0, "P3": 0, "P4/P5": 0}
    invalid = {"P1": 0, "P2": 0, "P3": 0, "P4/P5": 0}
    trials = 100
    total = len(scenarios) * trials

    for _, pos, opp, obs, trl, has_bomb, placed, t, bad_dests, want_bomb in scenarios:
        start, state, world = _make_scenario(
            pos=pos, opp=opp, obstacles=obs, trails=trl, has_bomb=has_bomb, placed=placed, t=t
        )
        legal = play.safe_legal_moves(state)
        m_state = play.setup_match(start, {"matches": 0, "wins": 0, "draws": 0, "losses": 0, "total_turns": 0, "history": []})

        # P1 Random
        for _ in range(trials):
            d1 = rng.choice(legal)
            a1 = play.move(d1)
            if not _is_valid_action(state, a1):
                invalid["P1"] += 1
            if not want_bomb and state.board.simulate_move(d1) not in bad_dests:
                counts["P1"] += 1

        # P2 1-ply Territory
        d2, _ = choose_best_move(world, StrategyWeights())
        a2 = play.move(d2) if d2 else play.move("N")
        if not _is_valid_action(state, a2):
            invalid["P2"] += trials
        if not want_bomb and d2 and world.simulate_move(d2) not in bad_dests:
            counts["P2"] += trials

        # P3 Search (without bomb placement)
        d3 = choose_search_move(world, weights=StrategyWeights(), max_depth=3, time_budget_ms=150.0).direction
        a3 = play.move(d3) if d3 else play.move("N")
        if not _is_valid_action(state, a3):
            invalid["P3"] += trials
        if not want_bomb and d3 and world.simulate_move(d3) not in bad_dests:
            counts["P3"] += trials

        # P4/P5 Full Optimized Agent (play.on_turn)
        a5 = play.on_turn(state, m_state, {})
        if not _is_valid_action(state, a5):
            invalid["P4/P5"] += trials
        if want_bomb:
            if a5.kind == "BOMB":
                counts["P4/P5"] += trials
        else:
            if a5.kind == "MOVE" and a5.dir and world.simulate_move(a5.dir) not in bad_dests:
                counts["P4/P5"] += trials

    print(f"Phase 1-5 Tactical Suite ({total} decisions across {len(scenarios)} scenarios)")
    for label in ("P1", "P2", "P3", "P4/P5"):
        pct = 100.0 * counts[label] / total
        print(f"  {label:<6}: {pct:5.1f}% ({counts[label]}/{total}) | invalid_actions={invalid[label]}")


def run_final_latency(num_turns: int = 200) -> None:
    t_state = {"matches": 0, "wins": 0, "draws": 0, "losses": 0, "total_turns": 0, "history": []}
    start = StartInfo(
        match_id="bench-p5-lat",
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
    timeouts = 0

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
        el_c = (time.process_time_ns() - c0) / 1_000_000.0
        el_w = (time.perf_counter_ns() - w0) / 1_000_000.0
        cpu_ms.append(el_c)
        wall_ms.append(el_w)
        if el_w >= 3000.0:
            timeouts += 1

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    wall_ms.sort()
    cpu_ms.sort()
    p95_w = wall_ms[min(len(wall_ms) - 1, int(len(wall_ms) * 0.95))]
    p95_c = cpu_ms[min(len(cpu_ms) - 1, int(len(cpu_ms) * 0.95))]

    print(f"\nPhase 5 Final Runtime ({num_turns} turns, budget<=200ms)")
    print(f"  on_turn Wall: avg={sum(wall_ms)/len(wall_ms):.2f} ms | p95={p95_w:.2f} ms | max={wall_ms[-1]:.2f} ms | timeouts={timeouts}")
    print(f"  on_turn CPU : avg={sum(cpu_ms)/len(cpu_ms):.2f} ms | p95={p95_c:.2f} ms | max={cpu_ms[-1]:.2f} ms")
    print(f"  Peak Traced Mem: {peak / 1024.0:.2f} KB")


if __name__ == "__main__":
    run_phase_comparison()
    run_final_latency()
