"""Fog-of-war-respecting post-match analyzer and 9-category mistake classifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from client import DIR_DELTAS, BoardState, PlacedBomb, StartInfo, TurnState
from strategy import StrategyWeights, WorldModel
from strategy.evaluation import choose_best_move
from strategy.territory import compute_base_reachable

MISTAKE_CATEGORIES: tuple[str, ...] = (
    "Tactical mistakes",
    "Strategic mistakes",
    "Poor territory management",
    "Unnecessary risk-taking",
    "Excessive caution",
    "Bomb misuse",
    "Incorrect opponent prediction",
    "Endgame mistakes",
    "Search or evaluation weaknesses",
)


@dataclass(slots=True)
class MatchAnalysis:
    """Structured diagnostic summary for a single completed match."""

    match_id: str
    strategy_version: str
    outcome: str
    reason: str
    turns_survived: int
    avg_latency_ms: float
    max_latency_ms: float
    fallback_count: int
    error_count: int
    bombs_placed: int
    held_bomb_at_end: bool
    pickup_available_turns: int
    both_no_moves_draw: bool
    draw_classification: str
    opp_prediction_hits: int
    opp_prediction_total: int
    earliest_mistake_turn: int | None
    key_turns: list[dict[str, Any]] = field(default_factory=list)
    mistake_categories: dict[str, int] = field(default_factory=dict)
    mistake_patterns: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _count_open_board_cells(final_board: dict[str, Any] | None) -> int | None:
    if not isinstance(final_board, dict):
        return None
    size = int(final_board.get("size", 9))
    obstacles = {tuple(c) for c in final_board.get("obstacles", [])}
    trails = {tuple(c) for c in final_board.get("trails", [])}
    pos_a = tuple(final_board["posA"]) if final_board.get("posA") else None
    pos_b = tuple(final_board["posB"]) if final_board.get("posB") else None
    occupied = obstacles | trails
    if pos_a is not None:
        occupied.add(pos_a)
    if pos_b is not None:
        occupied.add(pos_b)
    return max(0, size * size - len(occupied))


def _can_reconstruct_world(record: dict[str, Any]) -> bool:
    return (
        isinstance(record.get("pos_start"), list)
        and len(record["pos_start"]) == 2
        and isinstance(record.get("opp_start"), list)
        and len(record["opp_start"]) == 2
    )


def analyze_match(record: dict[str, Any]) -> MatchAnalysis:
    """Analyze a completed match dictionary, strictly respecting fog-of-war at each turn."""
    end = record.get("end") or {}
    turns: list[dict[str, Any]] = record.get("turns") or []
    match_id = str(record.get("match_id", ""))
    strategy_version = str(record.get("strategy_version", "legacy"))
    outcome = str(end.get("outcome", "UNKNOWN"))
    reason = str(end.get("reason", ""))
    turns_survived = int(end.get("turns_survived", len(turns)))
    timeout_ms = int(record.get("turn_timeout_ms", 3000))

    latencies = [float(t.get("latency_ms", 0.0)) for t in turns]
    avg_latency_ms = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
    max_latency_ms = round(max(latencies), 3) if latencies else 0.0
    fallback_count = sum(1 for t in turns if t.get("fallback_used"))
    error_count = sum(1 for t in turns if t.get("error"))
    bombs_placed = sum(1 for t in turns if (t.get("action") or {}).get("kind") == "BOMB")
    held_bomb_at_end = bool(turns and turns[-1].get("has_bomb"))
    pickup_available_turns = sum(1 for t in turns if t.get("pickup"))

    key_turns: list[dict[str, Any]] = []
    patterns: list[str] = []
    categories: dict[str, int] = {}
    recommendations: list[str] = []

    def add_cat(cat: str) -> None:
        categories[cat] = categories.get(cat, 0) + 1

    # Fog-of-war WorldModel reconstruction (only when start positions are present).
    board: BoardState | None = None
    world: WorldModel | None = None
    if _can_reconstruct_world(record):
        start = StartInfo(
            match_id=match_id,
            resume_token="",
            you=record.get("you", "A"),
            size=int(record.get("size", 9)),
            pos=tuple(record["pos_start"]),  # type: ignore[arg-type]
            opp_start=tuple(record["opp_start"]),  # type: ignore[arg-type]
            obstacles=[tuple(c) for c in record.get("obstacles", [])],  # type: ignore[misc]
            turn_timeout_ms=timeout_ms,
            max_strikes=int(record.get("max_strikes", 3)),
        )
        board = BoardState.from_start(
            size=start.size,
            you=start.you,
            pos=start.pos,
            opp_start=start.opp_start,
            obstacles=start.obstacles,
        )
        world = WorldModel.from_start(start)

    prev_area: int | None = None
    prev_opp_was_hidden = False
    prev_opp_belief: set[tuple[int, int]] = set()
    opp_pred_hits = 0
    opp_pred_total = 0
    earliest_mistake_turn: int | None = None
    weights = StrategyWeights()

    def mark_earliest(t_num: int) -> None:
        nonlocal earliest_mistake_turn
        if earliest_mistake_turn is None or t_num < earliest_mistake_turn:
            earliest_mistake_turn = t_num

    for turn in turns:
        t_num = int(turn.get("t", 0))
        legal = turn.get("legal_moves") or []
        area = turn.get("reachable_area")
        lat = float(turn.get("latency_ms", 0.0))
        action = turn.get("action") or {}

        if board is not None and world is not None and isinstance(turn.get("pos"), list):
            pos = tuple(turn["pos"])  # type: ignore[arg-type]
            opp = tuple(turn["opp"]) if turn.get("opp") is not None else None  # type: ignore[arg-type]
            vis_trails = [tuple(c) for c in turn.get("visible_trails", [])]  # type: ignore[misc]
            placed_raw = turn.get("placed")
            placed = (
                PlacedBomb(
                    pos=tuple(placed_raw["pos"]),  # type: ignore[arg-type]
                    pt=int(placed_raw["pt"]),
                    cd=placed_raw.get("cd"),
                )
                if placed_raw is not None
                else None
            )

            # Check opponent prediction accuracy against 1-step expansion of previous belief.
            if opp is not None and prev_opp_was_hidden and prev_opp_belief:
                opp_pred_total += 1
                expected_at_t = set(prev_opp_belief)
                for pr, pc in prev_opp_belief:
                    for dr, dc in DIR_DELTAS.values():
                        expected_at_t.add((pr + dr, pc + dc))
                if opp in expected_at_t:
                    opp_pred_hits += 1
                else:
                    add_cat("Incorrect opponent prediction")
                    key_turns.append(
                        {
                            "t": t_num,
                            "issue": "opp_prediction_miss",
                            "detail": f"opp={list(opp)} outside 1-step belief of size {len(expected_at_t)}",
                        }
                    )

            board.update_from_turn(
                t=t_num,
                pos=pos,
                opp=opp,
                trails=vis_trails,
                pickup=bool(turn.get("pickup", False)),
                has_bomb=bool(turn.get("has_bomb", False)),
                placed=placed,
                strikes=int(turn.get("strikes", 0)),
            )
            state = TurnState(
                t=t_num,
                pos=pos,
                opp=opp,
                trails=vis_trails,
                pickup=bool(turn.get("pickup", False)),
                has_bomb=bool(turn.get("has_bomb", False)),
                placed=placed,
                strikes=int(turn.get("strikes", 0)),
                deadline_ms=timeout_ms,
                board=board,
            )
            world.update_from_turn(state)
            if area is None:
                area = compute_base_reachable(world)

            # Fog-of-war counterfactual check on MOVE actions.
            if action.get("kind") == "MOVE" and action.get("dir"):
                best_dir, scored = choose_best_move(world, weights=weights)
                chosen_entry = next((s for s in scored if s.direction == action["dir"]), None)
                best_entry = scored[0] if scored else None
                if chosen_entry is not None and best_entry is not None and best_dir != action["dir"]:
                    reach_gap = best_entry.metrics.reachable_count - chosen_entry.metrics.reachable_count
                    if reach_gap >= 6:
                        add_cat("Poor territory management")
                        mark_earliest(t_num)
                        key_turns.append(
                            {
                                "t": t_num,
                                "issue": "suboptimal_territory_split",
                                "detail": (
                                    f"chose {action['dir']} (reach={chosen_entry.metrics.reachable_count}) "
                                    f"vs {best_dir} (reach={best_entry.metrics.reachable_count})"
                                ),
                            }
                        )
                        if "suboptimal_territory_split" not in patterns:
                            patterns.append("suboptimal_territory_split")
                    elif chosen_entry.metrics.degree <= 1 and best_entry.metrics.degree >= 3:
                        add_cat("Tactical mistakes")
                        mark_earliest(t_num)
                        key_turns.append(
                            {
                                "t": t_num,
                                "issue": "entered_low_exit_square",
                                "detail": f"chose {action['dir']} (deg={chosen_entry.metrics.degree}) vs {best_dir} (deg={best_entry.metrics.degree})",
                            }
                        )

            prev_opp_was_hidden = opp is None
            prev_opp_belief = set(world.opp_reachable)

        if turn.get("fallback_used") or turn.get("error"):
            add_cat("Search or evaluation weaknesses")
            key_turns.append(
                {
                    "t": t_num,
                    "issue": "fallback_or_error",
                    "detail": f"fallback={turn.get('fallback_used')} error={turn.get('error')}",
                }
            )
            if "fallback_or_error_turn" not in patterns:
                patterns.append("fallback_or_error_turn")

        if timeout_ms > 0 and lat > timeout_ms * 0.5:
            add_cat("Search or evaluation weaknesses")
            key_turns.append(
                {
                    "t": t_num,
                    "issue": "high_latency",
                    "detail": f"latency={lat:.1f}ms vs timeout={timeout_ms}ms",
                }
            )
            if "high_latency_turn" not in patterns:
                patterns.append("high_latency_turn")

        if prev_area is not None and area is not None:
            drop = prev_area - area
            if drop >= 8 and area <= 12 and prev_area >= 16:
                add_cat("Poor territory management")
                mark_earliest(t_num)
                key_turns.append(
                    {
                        "t": t_num,
                        "issue": "sharp_territory_drop",
                        "detail": f"reachable_area dropped {prev_area} -> {area} with {len(legal)} legal moves",
                    }
                )
                if "sharp_territory_drop" not in patterns:
                    patterns.append("sharp_territory_drop")

        if len(legal) <= 1 and outcome != "WIN":
            if t_num >= max(1, turns_survived - 4):
                add_cat("Endgame mistakes")
            else:
                add_cat("Tactical mistakes")
            mark_earliest(t_num)
            key_turns.append(
                {
                    "t": t_num,
                    "issue": "low_mobility",
                    "detail": f"only {len(legal)} legal move(s) remaining at pos={turn.get('pos')}",
                }
            )
            if "entered_low_mobility_pocket" not in patterns:
                patterns.append("entered_low_mobility_pocket")

        if area is not None:
            prev_area = area

    # Strategic check: bomb pickup ignored for >= 6 consecutive turns without collecting.
    if pickup_available_turns >= 6 and not held_bomb_at_end and bombs_placed == 0 and outcome != "WIN":
        add_cat("Strategic mistakes")
        patterns.append("ignored_center_bomb_pickup")
        recommendations.append(
            "Increase urgency to collect reachable (4, 4) bomb pickup when pickup=True."
        )

    # Bomb misuse check on loss/draw.
    if outcome in {"LOSS", "DRAW"} and held_bomb_at_end and bombs_placed == 0:
        add_cat("Bomb misuse")
        patterns.append("missed_bomb_in_tight_space")
        recommendations.append(
            "Evaluate lower defensive/offensive bomb thresholds when holding a bomb near match end."
        )

    # Draw classification.
    both_no_moves_draw = outcome == "DRAW" and "NO_MOVES" in reason
    draw_classification = "not_a_draw"
    if outcome == "DRAW":
        open_cells = _count_open_board_cells(end.get("final_board"))
        recent_drops = [
            k for k in key_turns
            if k["issue"] in {"sharp_territory_drop", "suboptimal_territory_split"}
            and k["t"] >= max(1, turns_survived - 4)
        ]
        if recent_drops or (open_cells is not None and open_cells >= 25):
            draw_classification = "avoidable_draw"
            add_cat("Excessive caution")
            add_cat("Endgame mistakes")
            patterns.append("avoidable_draw_in_endgame")
            recommendations.append(
                "Avoid curling into cramped visited areas when open territory (>=25 open cells) is available."
            )
        elif both_no_moves_draw:
            draw_classification = "strategically_acceptable_or_forced"
        else:
            draw_classification = "other_draw"

    if "sharp_territory_drop" in patterns or "suboptimal_territory_split" in patterns:
        recommendations.append(
            "Strengthen pocket-loss and border penalties when splitting into smaller board components."
        )
    if "fallback_or_error_turn" in patterns:
        recommendations.append(
            "Inspect fallback/error turn logs immediately to eliminate edge-case exceptions."
        )
    if "high_latency_turn" in patterns:
        recommendations.append(
            "Tighten per-turn search time budget so max latency stays well below 50% of turn_timeout_ms."
        )

    return MatchAnalysis(
        match_id=match_id,
        strategy_version=strategy_version,
        outcome=outcome,
        reason=reason,
        turns_survived=turns_survived,
        avg_latency_ms=avg_latency_ms,
        max_latency_ms=max_latency_ms,
        fallback_count=fallback_count,
        error_count=error_count,
        bombs_placed=bombs_placed,
        held_bomb_at_end=held_bomb_at_end,
        pickup_available_turns=pickup_available_turns,
        both_no_moves_draw=both_no_moves_draw,
        draw_classification=draw_classification,
        opp_prediction_hits=opp_pred_hits,
        opp_prediction_total=opp_pred_total,
        earliest_mistake_turn=earliest_mistake_turn,
        key_turns=key_turns,
        mistake_categories=categories,
        mistake_patterns=patterns,
        recommendations=recommendations,
    )
