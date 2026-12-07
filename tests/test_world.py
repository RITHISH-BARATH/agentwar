"""Unit tests for strategy.world.WorldModel and fog-of-war belief tracking."""

from __future__ import annotations

import unittest

from client import BoardState, PlacedBomb, StartInfo, TurnState
from strategy.world import WorldModel


def _make_start(
    *,
    pos: tuple[int, int] = (0, 0),
    opp_start: tuple[int, int] = (8, 8),
    obstacles: list[tuple[int, int]] | None = None,
) -> StartInfo:
    return StartInfo(
        match_id="world-test",
        resume_token="r",
        you="A",
        size=9,
        pos=pos,
        opp_start=opp_start,
        obstacles=obstacles or [],
        turn_timeout_ms=3000,
        max_strikes=3,
    )


def _step(
    world: WorldModel,
    board: BoardState,
    *,
    t: int,
    pos: tuple[int, int],
    opp: tuple[int, int] | None = None,
    trails: list[tuple[int, int]] | None = None,
    placed: PlacedBomb | None = None,
) -> TurnState:
    trail_list = trails or []
    board.update_from_turn(
        t=t,
        pos=pos,
        opp=opp,
        trails=trail_list,
        pickup=False,
        has_bomb=False,
        placed=placed,
        strikes=0,
    )
    state = TurnState(
        t=t,
        pos=pos,
        opp=opp,
        trails=trail_list,
        pickup=False,
        has_bomb=False,
        placed=placed,
        strikes=0,
        deadline_ms=3000,
        board=board,
    )
    world.update_from_turn(state)
    return state


class TestWorldModel(unittest.TestCase):
    def test_initial_vision_and_staleness(self) -> None:
        start = _make_start(pos=(0, 0), opp_start=(8, 8))
        world = WorldModel.from_start(start)

        # (0, 0) to (2, 2) are visible at turn 0; (3, 3) and (8, 8) are unseen.
        self.assertTrue(world.is_seen((2, 2)))
        self.assertEqual(world.staleness((2, 2)), 0)
        self.assertFalse(world.is_seen((3, 3)))
        self.assertEqual(world.staleness((3, 3)), 1)
        self.assertEqual(world.opp_reachable, {(8, 8)})

    def test_staleness_increases_when_leaving_region(self) -> None:
        start = _make_start(pos=(0, 0), opp_start=(8, 8))
        board = BoardState.from_start(
            size=9, you="A", pos=(0, 0), opp_start=(8, 8), obstacles=[]
        )
        world = WorldModel.from_start(start)

        _step(world, board, t=1, pos=(1, 1), trails=[(0, 0)])
        _step(world, board, t=2, pos=(2, 2), trails=[(0, 0), (1, 1)])
        _step(world, board, t=3, pos=(3, 3), trails=[(1, 1), (2, 2)])

        # At (3, 3), (0, 0) is outside 5x5 vision; last seen at turn 2.
        self.assertEqual(world.staleness((0, 0)), 1)
        # (3, 3) is currently visible.
        self.assertEqual(world.staleness((3, 3)), 0)
        # (8, 8) has still never been seen -> turn + 1 = 4.
        self.assertEqual(world.staleness((8, 8)), 4)

    def test_opp_belief_propagates_and_excludes_vision(self) -> None:
        start = _make_start(pos=(0, 0), opp_start=(3, 3))
        board = BoardState.from_start(
            size=9, you="A", pos=(0, 0), opp_start=(3, 3), obstacles=[]
        )
        world = WorldModel.from_start(start)

        # Move to (1, 1); opponent is NOT visible, so opp cannot be in (0..3, 0..3).
        _step(world, board, t=1, pos=(1, 1), opp=None, trails=[(0, 0)])
        self.assertNotIn((3, 3), world.opp_reachable)
        self.assertNotIn((2, 2), world.opp_reachable)
        self.assertIn((4, 4), world.opp_reachable)

        # When opponent becomes visible, belief collapses to exact position.
        _step(world, board, t=2, pos=(2, 2), opp=(4, 4), trails=[(0, 0), (1, 1)])
        self.assertEqual(world.opp_reachable, {(4, 4)})

    def test_legal_moves_excludes_placed_bomb_and_prev_trail(self) -> None:
        start = _make_start(pos=(4, 4), opp_start=(8, 8), obstacles=[(3, 3)])
        board = BoardState.from_start(
            size=9, you="A", pos=(4, 4), opp_start=(8, 8), obstacles=[(3, 3)]
        )
        world = WorldModel.from_start(start)
        _step(
            world,
            board,
            t=1,
            pos=(4, 5),
            trails=[(4, 4)],
            placed=PlacedBomb(pos=(5, 5), pt=1, cd=None),
        )
        legal = world.legal_moves()
        dests = {world.simulate_move(d) for d in legal}
        self.assertNotIn((4, 4), dests)  # trail
        self.assertNotIn((5, 5), dests)  # placed bomb
        self.assertNotIn((3, 3), dests)  # obstacle
        self.assertIn((3, 5), dests)

    def test_pickup_spawn_clears_stale_centre_trail_outside_vision(self) -> None:
        start = _make_start(pos=(4, 4), opp_start=(8, 8))
        board = BoardState.from_start(size=9, you="A", pos=(4, 4), opp_start=(8, 8), obstacles=[])
        world = WorldModel.from_start(start)

        # Leave (4, 4) as a trail, then move out of vision of (4, 4) to (7, 7)
        _step(world, board, t=1, pos=(5, 5), trails=[(4, 4)])
        _step(world, board, t=2, pos=(7, 7), trails=[(5, 5)])
        self.assertIn((4, 4), world.trails)

        # Now pickup=True spawns at (4, 4) while we are at (7, 7) (outside 5x5 vision).
        board.update_from_turn(
            t=6, pos=(7, 7), opp=None, trails=[], pickup=True, has_bomb=False, placed=None, strikes=0
        )
        state = TurnState(
            t=6, pos=(7, 7), opp=None, trails=[], pickup=True, has_bomb=False, placed=None, strikes=0, deadline_ms=3000, board=board
        )
        world.update_from_turn(state)
        self.assertNotIn((4, 4), world.trails)


if __name__ == "__main__":
    unittest.main()
