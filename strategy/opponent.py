"""Opponent modelling, future reachability prediction, and threat estimation."""

from __future__ import annotations

from client import CENTRE, DIR_DELTAS, Coord

from .world import WorldModel

_DELTAS = tuple(DIR_DELTAS.values())


def predict_future_reachable(
    world: WorldModel,
    *,
    horizon: int = 2,
) -> list[set[Coord]]:
    """Predict sets of squares the opponent could reach in 1..`horizon` turns.

    `result[0]` is the current `opp_reachable` belief set; `result[k]` (k >= 1)
    is the set of squares reachable after `k` additional turns, never assuming
    an unseen opponent is stationary.
    """
    layers: list[set[Coord]] = [set(world.opp_reachable)]
    for _ in range(horizon):
        prev = layers[-1]
        nxt: set[Coord] = set()
        for r, c in prev:
            # Opponent could remain on (r, c) only if placing a bomb or colliding.
            if not world.is_blocked((r, c), include_opp=False) and (r, c) != world.pos:
                nxt.add((r, c))
            for dr, dc in _DELTAS:
                cand = (r + dr, c + dc)
                if (
                    world.in_bounds(cand[0], cand[1])
                    and cand != world.pos
                    and not world.is_blocked(cand, include_opp=False)
                ):
                    nxt.add(cand)
        layers.append(nxt)
    return layers


def build_threat_map(
    world: WorldModel,
    *,
    horizon: int = 2,
) -> dict[Coord, float]:
    """Compute per-square opponent threat/collision-risk scores.

    Squares reachable by the opponent in 1 turn carry the highest risk
    (simultaneous collision or immediate cut-off), scaled by localization
    confidence `1 / len(opp_reachable)`.
    """
    layers = predict_future_reachable(world, horizon=horizon)
    threat: dict[Coord, float] = {}

    for step in range(1, len(layers)):
        layer = layers[step]
        if not layer:
            continue
        # Confidence is 1.0 when opponent is localized, smaller when diffused.
        confidence = min(1.0, 2.0 / max(1, len(layers[0])))
        step_weight = confidence / (step * step)
        for coord in layer:
            threat[coord] = max(threat.get(coord, 0.0), step_weight)

    return threat


def estimated_opp_pos(world: WorldModel, *, max_belief_spread: int = 4) -> Coord | None:
    """Return exact opponent position if visible, or localized estimate if tight.

    Returns `None` when the opponent is unseen and diffused across more than
    `max_belief_spread` squares so search does not hallucinate an exact location.
    """
    if world.opp is not None:
        return world.opp
    if not world.opp_reachable or len(world.opp_reachable) > max_belief_spread:
        return None
    cr, cc = CENTRE
    return min(
        world.opp_reachable,
        key=lambda p: (abs(p[0] - cr) + abs(p[1] - cc), p[0], p[1]),
    )
