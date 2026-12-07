"""Versioned, controlled strategy experimentation and regression gate."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from client import BoardState, StartInfo, TurnState
from strategy import StrategyWeights, WorldModel, choose_search_move


def default_experiments_path() -> Path:
    return Path(__file__).resolve().parent.parent / "experiments" / "history.json"


@dataclass(frozen=True, slots=True)
class ExperimentRecord:
    """Persistent record of a single controlled strategy experiment."""

    experiment_id: str
    timestamp: str
    hypothesis: str
    component: str
    baseline_version: str
    candidate_params: dict[str, Any]
    seeds: list[int]
    scenarios_per_seed: int
    baseline_score_rate: float
    candidate_score_rate: float
    baseline_invalid: int
    candidate_invalid: int
    status: str  # "ACCEPTED" | "REJECTED"
    reason: str


def load_experiments(path: Path | None = None) -> list[dict[str, Any]]:
    target = path if path is not None else default_experiments_path()
    if not target.exists():
        return []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_experiment(record: ExperimentRecord, path: Path | None = None) -> Path:
    target = path if path is not None else default_experiments_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = load_experiments(target)
    existing.append(asdict(record))
    target.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return target


def _generate_seed_scenarios(seed: int) -> list[tuple[WorldModel, set[tuple[int, int]]]]:
    """Generate deterministic multi-start-position tactical scenarios for a seed."""
    rng = random.Random(seed)
    scenarios: list[tuple[WorldModel, set[tuple[int, int]]]] = []

    # 1. Varied starting positions on 9x9 with random symmetric obstacles (avoiding pockets).
    starts = [((4, 3), (4, 5)), ((3, 4), (5, 4)), ((1, 2), (7, 6))]
    for pos, opp in starts:
        obs: list[tuple[int, int]] = []
        for _ in range(4):
            r, c = rng.randint(0, 8), rng.randint(0, 8)
            if (r, c) not in {pos, opp, (4, 4)}:
                obs.append((r, c))
        start = StartInfo(
            match_id=f"exp-{seed}",
            resume_token="",
            you="A",
            size=9,
            pos=pos,
            opp_start=opp,
            obstacles=obs,
            turn_timeout_ms=3000,
            max_strikes=3,
        )
        board = BoardState.from_start(size=9, you="A", pos=pos, opp_start=opp, obstacles=obs)
        board.update_from_turn(
            t=2, pos=pos, opp=opp, trails=[], pickup=False, has_bomb=False, placed=None, strikes=0
        )
        state = TurnState(
            t=2, pos=pos, opp=opp, trails=[], pickup=False, has_bomb=False, placed=None, strikes=0, deadline_ms=3000, board=board
        )
        world = WorldModel.from_start(start)
        world.update_from_turn(state)
        scenarios.append((world, set()))

    # 2. Corner trap scenario
    s_trap = StartInfo(
        match_id=f"exp-trap-{seed}",
        resume_token="",
        you="A",
        size=9,
        pos=(1, 1),
        opp_start=(8, 8),
        obstacles=[(0, 1), (1, 0)],
        turn_timeout_ms=3000,
        max_strikes=3,
    )
    b_trap = BoardState.from_start(size=9, you="A", pos=(1, 1), opp_start=(8, 8), obstacles=s_trap.obstacles)
    b_trap.update_from_turn(t=3, pos=(1, 1), opp=None, trails=[(2, 2)], pickup=False, has_bomb=False, placed=None, strikes=0)
    st_trap = TurnState(t=3, pos=(1, 1), opp=None, trails=[(2, 2)], pickup=False, has_bomb=False, placed=None, strikes=0, deadline_ms=3000, board=b_trap)
    w_trap = WorldModel.from_start(s_trap)
    w_trap.update_from_turn(st_trap)
    scenarios.append((w_trap, {(0, 0)}))

    return scenarios


def run_controlled_experiment(
    *,
    experiment_id: str,
    hypothesis: str,
    component: str,
    baseline_version: str,
    baseline_weights: StrategyWeights,
    candidate_weights: StrategyWeights,
    candidate_params: dict[str, Any],
    seeds: list[int] | None = None,
    record_path: Path | None = None,
) -> ExperimentRecord:
    """Compare baseline vs candidate weights on identical multi-seed scenarios."""
    seed_list = seeds if seeds is not None else [11, 23, 37]
    base_ok = 0
    cand_ok = 0
    base_inv = 0
    cand_inv = 0
    total = 0

    for seed in seed_list:
        for world, bad_dests in _generate_seed_scenarios(seed):
            total += 1
            res_b = choose_search_move(world, weights=baseline_weights, max_depth=3, time_budget_ms=100.0)
            res_c = choose_search_move(world, weights=candidate_weights, max_depth=3, time_budget_ms=100.0)

            if res_b.direction is None or world.simulate_move(res_b.direction) is None:
                base_inv += 1
            elif world.simulate_move(res_b.direction) not in bad_dests:
                base_ok += 1

            if res_c.direction is None or world.simulate_move(res_c.direction) is None:
                cand_inv += 1
            elif world.simulate_move(res_c.direction) not in bad_dests:
                cand_ok += 1

    base_rate = round(100.0 * base_ok / max(1, total), 2)
    cand_rate = round(100.0 * cand_ok / max(1, total), 2)

    if cand_inv > 0:
        status = "REJECTED"
        reason = f"Candidate produced {cand_inv} invalid action(s)"
    elif cand_rate < base_rate:
        status = "REJECTED"
        reason = f"Regression: {cand_rate:.2f}% < baseline {base_rate:.2f}%"
    else:
        status = "ACCEPTED"
        reason = f"Non-regressing/improved: {cand_rate:.2f}% vs baseline {base_rate:.2f}%"

    rec = ExperimentRecord(
        experiment_id=experiment_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        hypothesis=hypothesis,
        component=component,
        baseline_version=baseline_version,
        candidate_params=candidate_params,
        seeds=seed_list,
        scenarios_per_seed=total // max(1, len(seed_list)),
        baseline_score_rate=base_rate,
        candidate_score_rate=cand_rate,
        baseline_invalid=base_inv,
        candidate_invalid=cand_inv,
        status=status,
        reason=reason,
    )
    save_experiment(rec, path=record_path)
    return rec
