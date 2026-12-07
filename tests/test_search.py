"""Unit tests for strategy.search adversarial and lookahead search."""

from __future__ import annotations

import unittest

from client import BoardState, StartInfo, TurnState
from strategy.search import choose_search_move
from strategy.world import WorldModel


def _make_world(
    *,
    pos: tuple[int, int],
    opp: tuple[int, int] | None = None,
    opp_start: tuple[int, int] = (8, 8),
    obstacles: list[tuple[int, int]] | None = None,
    trails: list[tuple[int, int]] | None = None,
    t: int = 2,
) -> WorldModel:
    obs = obstacles or []
    trl = trails or []
    start = StartInfo(
        match_id="search-test",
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


class TestSearchStrategy(unittest.TestCase):
    def test_avoids_opponent_corridor_trap(self) -> None:
        # At (4, 4) with opp=(4, 6), obstacles above/below row 4 at cols 3..5:
        # (4, 5) is adjacent to opp (4, 6) and has fewer safe escapes than (5, 5)?
        # Wait: (5, 5) is trail; only legal moves from (4, 4) are W? No, (4, 3) is trail.
        # Legal moves from (4, 4): E -> (4, 5) or SW -> (5, 3)? No, (5,3),(5,4) are obstacles.
        # Leave (5, 3) open so SW -> (5, 3) is open field while E -> (4, 5) walks into opp (4, 6).
        world = _make_world(
            pos=(4, 4),
            opp=(4, 6),
            opp_start=(4, 6),
            obstacles=[(3, 3), (3, 4), (3, 5), (5, 4)],
            trails=[(4, 3), (5, 5)],
        )
        res = choose_search_move(world, max_depth=3, time_budget_ms=150.0)
        self.assertIsNotNone(res.direction)
        self.assertNotEqual(res.direction, "E")  # Must not walk into (4, 5) trap

    def test_finds_winning_cutoff_against_visible_opponent(self) -> None:
        # Opponent at (0, 0) only has one exit (0, 1); we are at (1, 1).
        # Moving N to (0, 1) collides? No, if opp moves to (0, 1) and we move to (0, 1),
        # simultaneous collision blocks (0, 1) and opp is stuck at (0, 0) with 0 moves!
        world = _make_world(
            pos=(1, 1),
            opp=(0, 0),
            opp_start=(0, 0),
            obstacles=[(1, 0)],
            trails=[],
        )
        res = choose_search_move(world, max_depth=2, time_budget_ms=150.0)
        self.assertEqual(res.direction, "N")  # Forces collision on (0, 1), trapping opp at (0, 0)

    def test_respects_configurable_depth_and_time_budget(self) -> None:
        world = _make_world(pos=(4, 4), opp=(6, 6), opp_start=(6, 6))
        res_d1 = choose_search_move(world, max_depth=1, time_budget_ms=200.0)
        res_d3 = choose_search_move(world, max_depth=3, time_budget_ms=200.0)
        self.assertEqual(res_d1.depth_reached, 1)
        self.assertGreaterEqual(res_d3.depth_reached, 2)
        self.assertLess(res_d3.elapsed_ms, 250.0)

    def test_single_agent_lookahead_when_opp_unseen(self) -> None:
        world = _make_world(pos=(1, 2), opp=None, opp_start=(8, 8), obstacles=[(0, 2), (2, 0), (2, 1), (2, 2)])
        res = choose_search_move(world, max_depth=3, time_budget_ms=150.0)
        self.assertIn(res.direction, {"E", "NE", "SE"})

    def test_prefers_interior_over_border_hugging_in_open_board(self) -> None:
        world = _make_world(pos=(6, 3), opp=None, opp_start=(0, 8), trails=[(5, 4)])
        res = choose_search_move(world, max_depth=3, time_budget_ms=150.0)
        self.assertIsNotNone(res.direction)
        dest = world.simulate_move(res.direction)  # type: ignore[arg-type]
        self.assertIsNotNone(dest)
        self.assertNotIn(dest[0], (0, 8))  # type: ignore[index]
        self.assertNotIn(dest[1], (0, 8))  # type: ignore[index]

    def test_collects_center_bomb_pickup_when_adjacent_and_safe(self) -> None:
        # At (3, 4) with pickup=True at (4, 4), depth-3 search must step onto (4, 4)
        # even though subsequent plies move off (4, 4).
        start = StartInfo(
            match_id="pickup-test",
            resume_token="r",
            you="A",
            size=9,
            pos=(3, 4),
            opp_start=(8, 8),
            obstacles=[],
            turn_timeout_ms=3000,
            max_strikes=3,
        )
        board = BoardState.from_start(size=9, you="A", pos=(3, 4), opp_start=(8, 8), obstacles=[])
        board.update_from_turn(
            t=6, pos=(3, 4), opp=None, trails=[], pickup=True, has_bomb=False, placed=None, strikes=0
        )
        state = TurnState(
            t=6, pos=(3, 4), opp=None, trails=[], pickup=True, has_bomb=False, placed=None, strikes=0, deadline_ms=3000, board=board
        )
        world = WorldModel.from_start(start)
        world.update_from_turn(state)
        res = choose_search_move(world, max_depth=3, time_budget_ms=150.0)
        self.assertEqual(res.direction, "S")  # (3, 4) -> (4, 4)

    def test_does_not_enter_one_exit_pickup_trap_d52baaa8_t6(self) -> None:
        # At (5, 3), NE -> (4, 4) has pickup=True but only 1 exit (3, 5) while SE -> (6, 4) is open.
        start = StartInfo(
            match_id="d52baaa8-t6",
            resume_token="r",
            you="A",
            size=9,
            pos=(5, 3),
            opp_start=(1, 1),
            obstacles=[(3, 3), (3, 4), (5, 4), (5, 5)],
            turn_timeout_ms=3000,
            max_strikes=3,
        )
        board = BoardState.from_start(size=9, you="A", pos=(5, 3), opp_start=(1, 1), obstacles=start.obstacles)
        board.update_from_turn(
            t=6, pos=(5, 3), opp=None, trails=[(4, 3), (4, 5)], pickup=True, has_bomb=False, placed=None, strikes=0
        )
        state = TurnState(
            t=6, pos=(5, 3), opp=None, trails=[(4, 3), (4, 5)], pickup=True, has_bomb=False, placed=None, strikes=0, deadline_ms=3000, board=board
        )
        world = WorldModel.from_start(start)
        world.update_from_turn(state)
        res = choose_search_move(world, max_depth=3, time_budget_ms=150.0)
        self.assertNotEqual(res.direction, "NE")

    def test_prefers_interior_over_col8_border_drift(self) -> None:
        # At (4, 7) with unseen opp and open interior vs col-8 border, must not drift onto col 8.
        world = _make_world(pos=(4, 7), opp=None, opp_start=(0, 0), trails=[(4, 6)], t=10)
        res = choose_search_move(world, max_depth=3, time_budget_ms=150.0)
        self.assertIsNotNone(res.direction)
        dest = world.simulate_move(res.direction)  # type: ignore[arg-type]
        self.assertIsNotNone(dest)
        self.assertLess(dest[1], 8)  # type: ignore[index]

    def test_avoids_repeated_collision_after_stall_8b31cc93(self) -> None:
        # After a simultaneous collision stall (prev_pos is None), prefer uncontested open exit (SW/NW/S)
        # over another 50/50 contested square adjacent to opp=(1, 4).
        world = _make_world(
            pos=(1, 2),
            opp=(1, 4),
            opp_start=(1, 4),
            trails=[(0, 2), (1, 3)],
            t=26,
        )
        # world.prev_pos is None because pos stayed (1, 2) -> stall.
        res = choose_search_move(world, max_depth=3, time_budget_ms=150.0)
        self.assertIsNotNone(res.direction)
        self.assertIn(res.direction, {"S", "SW", "NW"})

    def test_does_not_detour_into_tight_pocket_for_far_pickup(self) -> None:
        # At (8, 1) with pickup=True at (4, 4) (dist=4) and open space to E=(8, 2) / NE=(7, 2),
        # must not take a cramped 2-exit detour just to chase the far bomb.
        start = StartInfo(
            match_id="no-detour",
            resume_token="r",
            you="A",
            size=9,
            pos=(8, 1),
            opp_start=(0, 8),
            obstacles=[(7, 0), (8, 0)],
            turn_timeout_ms=3000,
            max_strikes=3,
        )
        board = BoardState.from_start(size=9, you="A", pos=(8, 1), opp_start=(0, 8), obstacles=start.obstacles)
        board.update_from_turn(
            t=10, pos=(8, 1), opp=None, trails=[(7, 1)], pickup=True, has_bomb=False, placed=None, strikes=0
        )
        state = TurnState(
            t=10, pos=(8, 1), opp=None, trails=[(7, 1)], pickup=True, has_bomb=False, placed=None, strikes=0, deadline_ms=3000, board=board
        )
        world = WorldModel.from_start(start)
        world.update_from_turn(state)
        res = choose_search_move(world, max_depth=3, time_budget_ms=150.0)
        self.assertIsNotNone(res.direction)
        self.assertIn(res.direction, {"E", "NE"})

    def test_avoids_one_exit_border_tunnel_against_visible_opp_13fe835b_t19(self) -> None:
        # Reproduces match 13fe835b Turn 19: pos=(5, 7), opp=(4, 5), legal=['NE', 'SW', 'W'].
        # NE -> (4, 8) is a 1-exit border tunnel; SW -> (6, 6) preserves open mobility.
        world = _make_world(
            pos=(5, 7),
            opp=(4, 5),
            opp_start=(4, 5),
            trails=[(4, 6), (4, 7), (5, 8), (6, 7), (6, 8)],
            t=19,
        )
        res = choose_search_move(world, max_depth=3, time_budget_ms=150.0)
        self.assertNotEqual(res.direction, "NE")

    def test_prefers_interior_over_col8_border_drift(self) -> None:
        # At (4, 7) with unseen opp and open interior vs col-8 border, must not drift onto col 8.
        world = _make_world(pos=(4, 7), opp=None, opp_start=(0, 0), trails=[(4, 6)], t=10)
        res = choose_search_move(world, max_depth=3, time_budget_ms=150.0)
        self.assertIsNotNone(res.direction)
        dest = world.simulate_move(res.direction)  # type: ignore[arg-type]
        self.assertIsNotNone(dest)
        self.assertLess(dest[1], 8)  # type: ignore[index]

    def test_avoids_repeated_collision_after_stall_8b31cc93(self) -> None:
        # After a simultaneous collision stall (prev_pos is None), prefer uncontested open exit (SW/NW/S)
        # over another 50/50 contested square adjacent to opp=(1, 4).
        world = _make_world(
            pos=(1, 2),
            opp=(1, 4),
            opp_start=(1, 4),
            trails=[(0, 2), (1, 3)],
            t=26,
        )
        # world.prev_pos is None because pos stayed (1, 2) -> stall.
        res = choose_search_move(world, max_depth=3, time_budget_ms=150.0)
        self.assertIsNotNone(res.direction)
        self.assertIn(res.direction, {"S", "SW", "NW"})


if __name__ == "__main__":
    unittest.main()
