"""Historical match regression evaluator for controlled strategy testing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from client import BoardState, PlacedBomb, StartInfo, TurnState
from strategy import StrategyWeights, WorldModel, choose_search_move


@dataclass(frozen=True, slots=True)
class HistoricalEvalResult:
    """Comparison of a candidate `StrategyWeights` against recorded historical decisions."""

    matches_evaluated: int
    turns_evaluated: int
    decisions_changed: int
    avg_score_delta: float
    invalid_decisions: int


def evaluate_historical_matches(
    records: list[dict[str, Any]],
    *,
    candidate_weights: StrategyWeights,
    baseline_weights: StrategyWeights | None = None,
    max_depth: int = 3,
) -> HistoricalEvalResult:
    """Re-run `choose_search_move` on saved historical turn states without modifying live code."""
    base_w = baseline_weights if baseline_weights is not None else StrategyWeights()
    matches_evaluated = 0
    turns_evaluated = 0
    decisions_changed = 0
    score_deltas: list[float] = []
    invalid_decisions = 0

    for rec in records:
        turns = rec.get("turns") or []
        if not turns:
            continue
        matches_evaluated += 1
        start = StartInfo(
            match_id=str(rec.get("match_id", "")),
            resume_token="",
            you=rec.get("you", "A"),
            size=int(rec.get("size", 9)),
            pos=tuple(rec["pos_start"]),  # type: ignore[arg-type]
            opp_start=tuple(rec["opp_start"]),  # type: ignore[arg-type]
            obstacles=[tuple(c) for c in rec.get("obstacles", [])],  # type: ignore[misc]
            turn_timeout_ms=int(rec.get("turn_timeout_ms", 3000)),
            max_strikes=int(rec.get("max_strikes", 3)),
        )
        board = BoardState.from_start(
            size=start.size,
            you=start.you,
            pos=start.pos,
            opp_start=start.opp_start,
            obstacles=start.obstacles,
        )
        world = WorldModel.from_start(start)

        for t_rec in turns:
            placed_raw = t_rec.get("placed")
            placed = (
                PlacedBomb(
                    pos=tuple(placed_raw["pos"]),  # type: ignore[arg-type]
                    pt=int(placed_raw["pt"]),
                    cd=placed_raw.get("cd"),
                )
                if placed_raw is not None
                else None
            )
            pos = tuple(t_rec["pos"])  # type: ignore[arg-type]
            opp = tuple(t_rec["opp"]) if t_rec.get("opp") is not None else None  # type: ignore[arg-type]
            vis_trails = [tuple(c) for c in t_rec.get("visible_trails", [])]  # type: ignore[misc]

            board.update_from_turn(
                t=int(t_rec["t"]),
                pos=pos,
                opp=opp,
                trails=vis_trails,
                pickup=bool(t_rec.get("pickup", False)),
                has_bomb=bool(t_rec.get("has_bomb", False)),
                placed=placed,
                strikes=int(t_rec.get("strikes", 0)),
            )
            state = TurnState(
                t=int(t_rec["t"]),
                pos=pos,
                opp=opp,
                trails=vis_trails,
                pickup=bool(t_rec.get("pickup", False)),
                has_bomb=bool(t_rec.get("has_bomb", False)),
                placed=placed,
                strikes=int(t_rec.get("strikes", 0)),
                deadline_ms=start.turn_timeout_ms,
                board=board,
            )
            world.update_from_turn(state)

            res_base = choose_search_move(world, weights=base_w, max_depth=max_depth, time_budget_ms=100.0)
            res_cand = choose_search_move(world, weights=candidate_weights, max_depth=max_depth, time_budget_ms=100.0)
            turns_evaluated += 1
            if res_cand.direction is None and world.legal_moves():
                invalid_decisions += 1
            if res_cand.direction != res_base.direction:
                decisions_changed += 1
            score_deltas.append(res_cand.score - res_base.score)

    avg_delta = (sum(score_deltas) / len(score_deltas)) if score_deltas else 0.0
    return HistoricalEvalResult(
        matches_evaluated=matches_evaluated,
        turns_evaluated=turns_evaluated,
        decisions_changed=decisions_changed,
        avg_score_delta=round(avg_delta, 3),
        invalid_decisions=invalid_decisions,
    )
