"""Automated post-match and draw analysis for AgentWars match logs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class MatchAnalysis:
    """Structured diagnostic summary for a single completed match."""

    match_id: str
    outcome: str
    reason: str
    turns_survived: int
    avg_latency_ms: float
    max_latency_ms: float
    fallback_count: int
    error_count: int
    bombs_placed: int
    held_bomb_at_end: bool
    both_no_moves_draw: bool
    draw_classification: str
    key_turns: list[dict[str, Any]] = field(default_factory=list)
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


def analyze_match(record: dict[str, Any]) -> MatchAnalysis:
    """Analyze a completed match dictionary produced by `MatchLogger`."""
    end = record.get("end") or {}
    turns: list[dict[str, Any]] = record.get("turns") or []
    match_id = str(record.get("match_id", ""))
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

    key_turns: list[dict[str, Any]] = []
    patterns: list[str] = []
    recommendations: list[str] = []

    prev_area: int | None = None
    for turn in turns:
        t_num = int(turn.get("t", 0))
        legal = turn.get("legal_moves") or []
        area = turn.get("reachable_area")
        lat = float(turn.get("latency_ms", 0.0))

        if turn.get("fallback_used") or turn.get("error"):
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

    # Bomb miss check on loss/draw
    if outcome in {"LOSS", "DRAW"} and held_bomb_at_end and bombs_placed == 0:
        patterns.append("missed_bomb_in_tight_space")
        recommendations.append(
            "Evaluate lower defensive/offensive bomb thresholds when holding a bomb near match end."
        )

    # Draw classification
    both_no_moves_draw = outcome == "DRAW" and "NO_MOVES" in reason
    draw_classification = "not_a_draw"
    if outcome == "DRAW":
        open_cells = _count_open_board_cells(end.get("final_board"))
        recent_drops = [k for k in key_turns if k["issue"] == "sharp_territory_drop" and k["t"] >= max(1, turns_survived - 4)]
        if recent_drops or (open_cells is not None and open_cells >= 25):
            draw_classification = "avoidable_draw"
            patterns.append("avoidable_draw_in_endgame")
            recommendations.append(
                "Reduce bias toward already-visited center squares when open unexplored edge territory (>=25 open cells) is available."
            )
        elif both_no_moves_draw:
            draw_classification = "strategically_acceptable_or_forced"
        else:
            draw_classification = "other_draw"

    if "sharp_territory_drop" in patterns:
        recommendations.append(
            "Increase pocket-loss penalty or search depth when entering regions with <12 reachable squares."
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
        outcome=outcome,
        reason=reason,
        turns_survived=turns_survived,
        avg_latency_ms=avg_latency_ms,
        max_latency_ms=max_latency_ms,
        fallback_count=fallback_count,
        error_count=error_count,
        bombs_placed=bombs_placed,
        held_bomb_at_end=held_bomb_at_end,
        both_no_moves_draw=both_no_moves_draw,
        draw_classification=draw_classification,
        key_turns=key_turns,
        mistake_patterns=patterns,
        recommendations=recommendations,
    )
