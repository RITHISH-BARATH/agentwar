"""Unit tests for strategy.opponent opponent modelling and threat estimation."""

from __future__ import annotations

import unittest

from client import BoardState, StartInfo, TurnState
from strategy.opponent import (
    build_threat_map,
    estimated_opp_pos,
    predict_future_reachable,
)
from strategy.world import WorldModel


def _make_world(
    *,
    pos: tuple[int, int] = (0, 0),
    opp: tuple[int, int] | None = None,
    opp_start: tuple[int, int] = (8, 8),
    obstacles: list[tuple[int, int]] | None = None,
    trails: list[tuple[int, int]] | None = None,
    t: int = 1,
) -> WorldModel:
    obs = obstacles or []
    trl = trails or []
    start = StartInfo(
        match_id="opp-test",
        resume_token="r",
        you="A",
        size=9,
        pos=pos,
        opp_start=opp_start,
        obstacles=obs,
        turn_timeout_ms=3000,
        max_strikes=3,
    )
    board = BoardState.from_start(
        size=9, you="A", pos=pos, opp_start=opp_start, obstacles=obs
    )
    board.update_from_turn(
        t=t,
        pos=pos,
        opp=opp,
        trails=trl,
        pickup=False,
        has_bomb=False,
        placed=None,
        strikes=0,
    )
    state = TurnState(
        t=t,
        pos=pos,
        opp=opp,
        trails=trl,
        pickup=False,
        has_bomb=False,
        placed=None,
        strikes=0,
        deadline_ms=3000,
        board=board,
    )
    world = WorldModel.from_start(start)
    world.update_from_turn(state)
    return world


class TestOpponentModelling(unittest.TestCase):
    def test_future_reachable_expands_and_never_assumes_stationary(self) -> None:
        world = _make_world(pos=(0, 0), opp=None, opp_start=(8, 8), t=1)
        layers = predict_future_reachable(world, horizon=2)
        self.assertEqual(len(layers), 3)
        # After 1 turn from (8,8), unseen opponent could be at (7,7), (7,8), (8,7), etc.
        self.assertIn((7, 7), layers[0])
        self.assertIn((6, 6), layers[1])
        self.assertIn((5, 5), layers[2])

    def test_threat_map_identifies_high_risk_collision_squares(self) -> None:
        world = _make_world(pos=(4, 3), opp=(4, 5), opp_start=(4, 5), t=2)
        threat = build_threat_map(world, horizon=2)
        # (4, 4) and (3, 4) are 1 step from visible opp (4, 5) -> highest threat 1.0
        self.assertEqual(threat[(4, 4)], 1.0)
        self.assertEqual(threat[(3, 4)], 1.0)
        # 2-step square (4, 2) has lower threat than 1-step square (4, 4)
        self.assertLess(threat.get((4, 2), 0.0), threat[(4, 4)])

    def test_estimated_opp_pos_returns_none_when_diffused(self) -> None:
        world = _make_world(pos=(0, 0), opp=None, opp_start=(8, 8), t=1)
        # On turn 1 from (8,8), opponent could be in 4 squares (7,7),(7,8),(8,7),(8,8)
        # After 2 more turns unseen, belief spreads well past 4 squares.
        board = BoardState.from_start(size=9, you="A", pos=(0, 0), opp_start=(8, 8), obstacles=[])
        for t in range(2, 5):
            board.update_from_turn(t=t, pos=(0, t - 1), opp=None, trails=[], pickup=False, has_bomb=False, placed=None, strikes=0)
            world.update_from_turn(
                TurnState(t=t, pos=(0, t - 1), opp=None, trails=[], pickup=False, has_bomb=False, placed=None, strikes=0, deadline_ms=3000, board=board)
            )
        self.assertGreater(len(world.opp_reachable), 4)
        self.assertIsNone(estimated_opp_pos(world, max_belief_spread=4))


if __name__ == "__main__":
    unittest.main()
