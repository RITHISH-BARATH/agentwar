"""Configurable decision scoring for survival and territory control."""

from __future__ import annotations

from dataclasses import dataclass

from client import Direction

from .territory import TerritoryMetrics, analyze_territory, compute_base_reachable
from .world import WorldModel


@dataclass(frozen=True, slots=True)
class StrategyWeights:
    """Tunable evaluation weights for Phase 2 move scoring."""

    w_reachable: float = 4.0
    w_known_safe: float = 1.2
    w_uncertainty_penalty: float = 0.8
    w_opp_overlap_penalty: float = 1.5
    w_mobility: float = 3.0
    w_next_mobility: float = 1.5
    w_zero_exit_penalty: float = 10000.0
    w_one_exit_penalty: float = 75.0
    w_two_exit_penalty: float = 14.0
    w_bottleneck_penalty: float = 0.6
    w_pocket_loss_penalty: float = 60.0
    w_voronoi: float = 1.5
    w_centrality: float = 1.6
    w_edge_penalty: float = 1.8


@dataclass(frozen=True, slots=True)
class MoveScore:
    """Scored candidate move with full metric breakdown."""

    direction: Direction
    score: float
    metrics: TerritoryMetrics


def evaluate_move(
    world: WorldModel,
    direction: Direction,
    weights: StrategyWeights,
    *,
    base_reachable: int | None = None,
) -> MoveScore:
    """Score a legal move direction using survival and territory heuristics."""
    dest = world.simulate_move(direction)
    if dest is None:
        raise ValueError(f"Illegal move direction: {direction!r}")

    m = analyze_territory(world, dest, base_reachable=base_reachable)

    score = 0.0
    score += weights.w_reachable * m.reachable_count
    score += weights.w_known_safe * m.known_safe_count
    score -= weights.w_uncertainty_penalty * m.uncertain_count
    score -= weights.w_opp_overlap_penalty * m.opp_overlap_count
    score += weights.w_mobility * m.degree
    score += weights.w_next_mobility * m.avg_next_degree
    score -= weights.w_bottleneck_penalty * m.narrow_cell_count
    score -= weights.w_pocket_loss_penalty * m.pocket_loss_ratio
    score += weights.w_voronoi * m.voronoi_diff
    score += weights.w_centrality * m.centrality

    if m.degree == 0:
        score -= weights.w_zero_exit_penalty
    elif m.degree == 1:
        score -= weights.w_one_exit_penalty

    return MoveScore(direction=direction, score=score, metrics=m)


def choose_best_move(
    world: WorldModel,
    weights: StrategyWeights | None = None,
) -> tuple[Direction | None, list[MoveScore]]:
    """Evaluate all legal moves and return `(best_direction, sorted_scores)`."""
    legal = world.legal_moves()
    if not legal:
        return None, []

    resolved_weights = weights if weights is not None else StrategyWeights()
    base_reachable = compute_base_reachable(world)
    scored = [
        evaluate_move(world, d, resolved_weights, base_reachable=base_reachable)
        for d in legal
    ]
    scored.sort(
        key=lambda item: (
            item.score,
            item.metrics.reachable_count,
            item.metrics.degree,
            item.metrics.centrality,
        ),
        reverse=True,
    )
    return scored[0].direction, scored
