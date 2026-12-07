"""Unit tests for Phase 4 bomb intelligence and defensive/offensive decisions."""

from __future__ import annotations

import unittest

import play
from client import BoardState, PlacedBomb, StartInfo, TurnState
from strategy.bombs import (
    active_bomb_danger,
    blast_zone,
    evaluate_bomb_options,
)
from strategy.search import choose_search_move
from strategy.world import WorldModel


def _make_world(
    *,
    pos: tuple[int, int],
    opp: tuple[int, int] | None = None,
    opp_start: tuple[int, int] = (8, 8),
    obstacles: list[tuple[int, int]] | None = None,
    trails: list[tuple[int, int]] | None = None,
    pickup: bool = False,
    has_bomb: bool = False,
    placed: PlacedBomb | None = None,
    t: int = 5,
) -> tuple[StartInfo, TurnState, WorldModel]:
    obs = obstacles or []
    trl = trails or []
    start = StartInfo(
        match_id="bomb-test",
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
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
    )
    state = TurnState(
        t=t,
        pos=pos,
        opp=opp,
        trails=trl,
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
        deadline_ms=3000,
        board=board,
    )
    world = WorldModel.from_start(start)
    world.update_from_turn(state)
    return start, state, world


class TestBombStrategy(unittest.TestCase):
    def test_blast_zone_respects_board_bounds(self) -> None:
        corner = blast_zone((0, 0))
        self.assertEqual(corner, {(0, 0), (0, 1), (1, 0), (1, 1)})
        center = blast_zone((4, 4))
        self.assertEqual(len(center), 9)

    def test_active_bomb_danger_handles_known_and_unknown_countdowns(self) -> None:
        # Opponent bomb placed at turn 4 at (4, 4); earliest detonation is after movement on t=6.
        # At t=5: 2 moves left (t=5, t=6) -> danger = 0.25. At t=6: 1 move left -> urgent danger = 1.0.
        _, _, world_t5 = _make_world(
            pos=(4, 5),
            placed=PlacedBomb(pos=(4, 4), pt=4, cd=None),
            t=5,
        )
        self.assertEqual(active_bomb_danger(world_t5)[(4, 5)], 0.25)

        _, _, world_t6 = _make_world(
            pos=(4, 5),
            placed=PlacedBomb(pos=(4, 4), pt=4, cd=None),
            t=6,
        )
        danger = active_bomb_danger(world_t6)
        self.assertEqual(danger[(4, 5)], 1.0)
        self.assertNotIn((4, 6), danger)

    def test_search_escapes_imminent_blast_zone(self) -> None:
        # Opponent bomb at (4, 4) placed at t=4; now t=6 -> earliest blast is end of t=6!
        _, _, world = _make_world(
            pos=(4, 5),
            opp=(8, 8),
            placed=PlacedBomb(pos=(4, 4), pt=4, cd=None),
            t=6,
        )
        res = choose_search_move(world, max_depth=2, time_budget_ms=150.0)
        self.assertIsNotNone(res.direction)
        dest = world.simulate_move(res.direction)  # type: ignore[arg-type]
        self.assertNotIn(dest, blast_zone((4, 4)))

    def test_never_places_bomb_if_cannot_escape(self) -> None:
        # Trapped at (0, 0) with only (0, 1) open, and (0, 2), (1, 0), (1, 1), (1, 2) are obstacles.
        # Placing a bomb at (0, 0) leaves no way out of the 3x3 blast zone in 2..5 turns.
        _, _, world = _make_world(
            pos=(0, 0),
            opp=(0, 2),
            obstacles=[(1, 0), (1, 1), (1, 2), (0, 2)],
            has_bomb=True,
            t=5,
        )
        decision = evaluate_bomb_options(world, best_move_score=0.0)
        self.assertIsNone(decision.countdown)

    def test_never_places_bomb_when_only_escape_is_opp_adjacent_d52baaa8_t12(self) -> None:
        # Reproduces match d52baaa8 Turn 12: pos=(4, 1), opp=(4, 0), only legal move SW=(5, 0).
        # Because opp=(4, 0) can step onto (5, 0) during placement, placing a bomb traps us at (4, 1).
        _, _, world = _make_world(
            pos=(4, 1),
            opp=(4, 0),
            opp_start=(4, 0),
            obstacles=[(3, 1), (3, 3), (3, 4), (5, 4), (5, 5), (5, 7)],
            trails=[(3, 0), (3, 2), (4, 2), (5, 1), (5, 2)],
            has_bomb=True,
            t=12,
        )
        decision = evaluate_bomb_options(world, best_move_score=0.0)
        self.assertIsNone(decision.countdown)

    def test_offensive_bomb_traps_low_mobility_opponent(self) -> None:
        # Opponent at (0, 0) surrounded by obstacles except (0, 1) and (1, 0) blocked by us/obstacles;
        # We are at (1, 1) with bomb and wide-open escape SE/E/S.
        _, _, world = _make_world(
            pos=(1, 1),
            opp=(0, 0),
            opp_start=(0, 0),
            obstacles=[(1, 0), (0, 2)],
            trails=[(0, 1)],
            has_bomb=True,
            t=6,
        )
        decision = evaluate_bomb_options(world, best_move_score=50.0)
        self.assertIn(decision.countdown, (2, 3, 4, 5))

    def test_defensive_bomb_breaks_out_of_trailed_pocket(self) -> None:
        # Trapped in <=10-cell pocket at (2, 2); bomb clears trails along row 3 / col 3
        # while we escape safely to (0, 0)/(0, 1) outside 3x3 blast, reopening the board!
        _, _, world = _make_world(
            pos=(2, 2),
            opp=(8, 8),
            trails=[(3, 1), (3, 2), (3, 3), (2, 3), (1, 3), (0, 3), (3, 0)],
            has_bomb=True,
            t=8,
        )
        decision = evaluate_bomb_options(world, best_move_score=20.0)
        self.assertIn(decision.countdown, (2, 3, 4, 5))
        self.assertIn("defensive_breakout_gain=", decision.reason)

    def test_defensive_bomb_rescues_one_legal_move_pocket(self) -> None:
        # Only 1 legal move W=(2, 1) -> (1, 0) -> (0, 1) -> (0, 2) inside a 7-cell sealed pocket,
        # while trails at (3, 1), (3, 2), (3, 3), (2, 3), (1, 3) block the rest of the board.
        _, _, world = _make_world(
            pos=(2, 2),
            opp=(8, 8),
            obstacles=[(1, 1), (1, 2)],
            trails=[(3, 0), (3, 1), (3, 2), (3, 3), (2, 3), (1, 3), (0, 3)],
            has_bomb=True,
            t=10,
        )
        self.assertEqual(len(world.legal_moves()), 1)
        decision = evaluate_bomb_options(world, best_move_score=10.0)
        self.assertIn(decision.countdown, (2, 3, 4, 5))

    def test_does_not_plant_defensive_bomb_when_obstacles_block_gain(self) -> None:
        # Enclosed by permanent obstacles (not trails), so clearing 1 trail yields no real gain or escape.
        _, _, world = _make_world(
            pos=(1, 1),
            opp=(8, 8),
            obstacles=[(0, 2), (1, 2), (2, 2), (2, 1), (2, 0)],
            trails=[(0, 0)],
            has_bomb=True,
            t=10,
        )
        decision = evaluate_bomb_options(world, best_move_score=10.0)
        self.assertIsNone(decision.countdown)

    def test_prefers_normal_move_when_not_trapped_even_near_trails(self) -> None:
        # At (4, 4) with wide-open board (>14 reachable, >=3 legal moves), do not waste bomb defensively.
        _, _, world = _make_world(
            pos=(4, 4),
            opp=(8, 8),
            trails=[(3, 3), (3, 4)],
            has_bomb=True,
            t=8,
        )
        decision = evaluate_bomb_options(world, best_move_score=60.0)
        self.assertIsNone(decision.countdown)

    def test_simultaneous_defensive_and_offensive_bomb_opportunity(self) -> None:
        # Pocketed at (2, 2) with trails at (3, 0..3) and (2, 3) AND opp=(1, 3) trapped inside 3x3 blast
        # while we escape safely via (2, 1) -> (1, 0) -> (0, 0) (dist >= 2 from opp).
        _, _, world = _make_world(
            pos=(2, 2),
            opp=(1, 3),
            opp_start=(1, 3),
            obstacles=[(0, 2), (0, 3), (0, 4), (1, 4), (2, 4)],
            trails=[(3, 0), (3, 1), (3, 2), (3, 3), (2, 3), (1, 2)],
            has_bomb=True,
            t=10,
        )
        decision = evaluate_bomb_options(world, best_move_score=20.0)
        self.assertIn(decision.countdown, (2, 3, 4, 5))

    def test_search_escapes_ply2_bomb_detonation(self) -> None:
        # Bomb at (4, 4) placed at t=4 with cd=3 -> explodes after movement on t=7 (turns_left=2 from t=6).
        # At (4, 6), moving W into (4, 5) leaves us inside blast_zone on ply 2 if we get stuck,
        # whereas moving E to (4, 7) is safely outside.
        _, _, world = _make_world(
            pos=(4, 6),
            opp=(8, 8),
            obstacles=[(3, 5), (5, 5), (3, 6), (5, 6)],
            placed=PlacedBomb(pos=(4, 4), pt=4, cd=3),
            t=6,
        )
        res = choose_search_move(world, max_depth=3, time_budget_ms=150.0)
        self.assertIsNotNone(res.direction)
        dest = world.simulate_move(res.direction)  # type: ignore[arg-type]
        self.assertNotIn(dest, blast_zone((4, 4)))

    def test_offensive_bomb_zones_opponent_with_restricted_8way_escapes(self) -> None:
        # Opponent at (1, 1) with trails/obstacles along row 2/col 2, we are at (2, 2) with bomb
        # and wide-open escape SE/E/S.
        _, _, world = _make_world(
            pos=(2, 2),
            opp=(1, 1),
            opp_start=(1, 1),
            obstacles=[(0, 2), (2, 0), (3, 0), (0, 3)],
            trails=[(1, 2), (2, 1)],
            has_bomb=True,
            t=8,
        )
        decision = evaluate_bomb_options(world, best_move_score=50.0)
        self.assertIn(decision.countdown, (2, 3, 4, 5))

    def test_does_not_plant_when_opponent_nearby_with_many_escapes(self) -> None:
        # Opponent at (3, 3) is inside blast zone of (4, 4), but has open board with many escapes.
        _, _, world = _make_world(
            pos=(4, 4),
            opp=(3, 3),
            opp_start=(3, 3),
            has_bomb=True,
            t=8,
        )
        decision = evaluate_bomb_options(world, best_move_score=60.0)
        self.assertIsNone(decision.countdown)

    def test_on_turn_does_not_waste_bomb_in_open_field_far_from_opp(self) -> None:
        start, state, _ = _make_world(
            pos=(2, 2),
            opp=None,
            opp_start=(8, 8),
            has_bomb=True,
            t=6,
        )
        m_state = play.setup_match(start, {"matches": 0, "wins": 0, "draws": 0, "losses": 0, "total_turns": 0, "history": []})
        action = play.on_turn(state, m_state, {})
        self.assertEqual(action.kind, "MOVE")


if __name__ == "__main__":
    unittest.main()
