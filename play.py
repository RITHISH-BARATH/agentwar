"""AgentWars Python starter entry point.

Edit `setup_match`, `on_turn`, and `on_match_end` below to implement your bot.
Configure SERVER_URL, TEAM_NAME, TEAM_TOKEN, and VIEWER_PORT via env vars.
Do NOT modify anything inside `client/`.

Available Actions (returned by `on_turn`):

1. `move(direction)`
    Moves your agent 1 tile in the given compass direction:
    `'N'`, `'NE'`, `'E'`, `'SE'`, `'S'`, `'SW'`, `'W'`, or `'NW'`.
    - Leaves a permanent trail on the tile you moved from.
    - Cannot move out of bounds, into obstacles, into existing trails,
      or onto the opponent's current tile (`state.board.legal_moves()` lists valid moves).
    - Stepping onto the center tile `(4, 4)` when `state.pickup` is `True`
      picks up the bomb (`state.has_bomb` becomes `True`).

2. `place_bomb(countdown)`
    Places a bomb on your current tile with a fuse of `2`, `3`, `4`, or `5` turns.
    - Requires `state.has_bomb` to be `True` (otherwise the server rejects it).
    - Consumes your turn: you stay in place and do not leave a new trail.
    - When the countdown reaches `0`, it detonates in a 3x3 blast centered on
      the bomb's tile, destroying trails and obstacles and eliminating any agent
      caught inside (hitting both agents results in a draw).
"""

from __future__ import annotations

import random
import time
from typing import Any

from analysis import MatchLogger, analyze_match

from client import (
    Action,
    Direction,
    EndInfo,
    StartInfo,
    TurnState,
    move,
    place_bomb,
    run_agent,
)
from strategy import (
    StrategyWeights,
    WorldModel,
    choose_best_move,
    choose_search_move,
    evaluate_bomb_options,
)
from viewer_lifecycle import ReplayLifecycleManager

# Persistent state shared across all matches in a session.
tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
    "total_turns": 0,
    "history": [],
}


def safe_legal_moves(state: TurnState) -> list[Direction]:
    """Return legal move directions, also excluding any active placed bomb tile."""
    legal = state.board.legal_moves()
    if state.placed is None:
        return legal
    bomb_pos = state.placed.pos
    return [d for d in legal if state.board.simulate_move(d) != bomb_pos]


def setup_match(
    start: StartInfo,
    tournament_state: dict[str, Any],
) -> dict[str, Any]:
    """Called once when a match starts. Return your per-match state."""
    logger: MatchLogger | None = None
    try:
        logger = MatchLogger.from_start(start)
    except Exception:
        logger = None
    return {
        "match_id": start.match_id,
        "you": start.you,
        "turns": 0,
        "turn_timeout_ms": start.turn_timeout_ms,
        "rng": random.Random(),
        "world": WorldModel.from_start(start),
        "weights": StrategyWeights(),
        "logger": logger,
    }


def _compute_turn_budget_ms(state: TurnState, match_state: dict[str, Any]) -> float:
    """Compute a safe per-turn search budget from observed deadline/timeout."""
    raw_limit = state.deadline_ms if state.deadline_ms > 0 else int(match_state.get("turn_timeout_ms", 0))
    if raw_limit <= 0:
        return 100.0
    # Use at most 20% of the reported turn limit, capped at 200ms for safety margin.
    return max(20.0, min(200.0, raw_limit * 0.2))


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> Action:
    """Called each turn. Return `move(direction)` or `place_bomb(countdown)`."""
    t0 = time.perf_counter_ns()
    match_state["turns"] = state.t
    world: WorldModel | None = match_state.get("world")
    logger: MatchLogger | None = match_state.get("logger")
    legal = safe_legal_moves(state)

    chosen_action: Action | None = None
    fallback_used = False
    err_msg: str | None = None

    if world is not None:
        try:
            world.update_from_turn(state)
            weights: StrategyWeights = match_state.get("weights", StrategyWeights())
            budget_ms = _compute_turn_budget_ms(state, match_state)
            search_res = choose_search_move(
                world,
                weights=weights,
                max_depth=3,
                time_budget_ms=budget_ms,
            )

            if state.has_bomb and state.placed is None:
                bomb_decision = evaluate_bomb_options(
                    world,
                    best_move_score=search_res.score,
                )
                if bomb_decision.countdown is not None:
                    chosen_action = place_bomb(bomb_decision.countdown)

            if chosen_action is None and search_res.direction is not None:
                chosen_action = move(search_res.direction)

            if chosen_action is None:
                best_dir, _ = choose_best_move(world, weights=weights)
                if best_dir is not None:
                    chosen_action = move(best_dir)
                    fallback_used = True
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"

    if chosen_action is None:
        fallback_used = True
        chosen_action = move(legal[0]) if legal else move("N")

    if logger is not None:
        try:
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            logger.record_turn(
                state=state,
                legal_moves=legal,
                action=chosen_action,
                latency_ms=elapsed_ms,
                fallback_used=fallback_used,
                error=err_msg,
            )
        except Exception:
            pass

    return chosen_action


def on_match_end(
    end: EndInfo,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> None:
    """Called when a match finishes. Update `tournament_state` across matches."""
    tournament_state["matches"] += 1
    tournament_state["total_turns"] += end.t
    if end.is_draw:
        tournament_state["draws"] += 1
        outcome = "DRAW"
    elif end.is_win:
        tournament_state["wins"] += 1
        outcome = "WIN"
    else:
        tournament_state["losses"] += 1
        outcome = "LOSS"

    tournament_state["history"].append(
        {
            "match_id": match_state.get("match_id", ""),
            "you": match_state.get("you"),
            "outcome": outcome,
            "reason": end.reason,
            "turns": end.t,
        }
    )

    logger: MatchLogger | None = match_state.get("logger")
    if logger is not None:
        try:
            logger.record_end(end)
            record = logger.to_dict()
            analysis = analyze_match(record)
            saved_path = logger.save(analysis=analysis.to_dict())
            print(
                f"[analysis] {outcome} ({end.reason}) t={end.t} "
                f"avg_lat={analysis.avg_latency_ms:.2f}ms "
                f"patterns={analysis.mistake_patterns or 'none'} -> {saved_path.name}"
            )
        except Exception:
            pass


if __name__ == "__main__":
    ReplayLifecycleManager().run_with_lifecycle(
        lambda: run_agent(setup_match, on_turn, on_match_end, tournament_state)
    )
