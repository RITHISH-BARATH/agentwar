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
        # Opponent bomb placed at turn 4 at (4, 4), current turn is 5 -> earliest detonate is 6 (turns_left=1).
        _, _, world_opp = _make_world(
            pos=(4, 5),
            placed=PlacedBomb(pos=(4, 4), pt=4, cd=None),
            t=5,
        )
        danger = active_bomb_danger(world_opp)
        self.assertEqual(danger[(4, 5)], 1.0)
        self.assertNotIn((4, 6), danger)

    def test_search_escapes_imminent_blast_zone(self) -> None:
        # Opponent bomb at (4, 4) placed at t=4; now t=5 -> must exit 3x3 blast zone this turn!
        _, _, world = _make_world(
            pos=(4, 5),
            opp=(8, 8),
            placed=PlacedBomb(pos=(4, 4), pt=4, cd=None),
            t=5,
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

    def test_defensive_bomb_clears_trails_to_escape_pocket(self) -> None:
        # We are at (1, 1) inside a small pocket walled by trails at (2, 0), (2, 1), (2, 2), (0, 2), (1, 2).
        # Placing a bomb at (1, 1) clears those trails and opens the board while we step to (0, 1) -> (0, 0) -> ... wait:
        # We must survive `cd` steps AND be outside 3x3 blast on turn `cd`, OR wait:
        # If pocket has (0,0),(0,1),(1,0),(1,1), can we exit 3x3 BEFORE blast?
        # If (0, 2) is a trail and (2, 2) is a trail, we can't exit 3x3 before blast unless there's a corridor outside 3x3!
        # Let's give a 3-cell corridor inside pocket leading to (0, 3) outside 3x3 of (1, 2),
        # where trails at (2, 1), (2, 2), (2, 3) block the rest of the board!
        _, _, world = _make_world(
            pos=(1, 2),
            opp=(8, 8),
            obstacles=[(0, 0), (1, 0)],
            trails=[(2, 1), (2, 2), (2, 3), (0, 4), (1, 4), (2, 4), (2, 0)],
            has_bomb=True,
            t=8,
        )
        # Note: from (1, 2), (0, 3) is NOT in blast_zone((1, 2))? Wait: |0-1|=1, |3-2|=1 -> (0,3) IS in 3x3.
        # (0, 4) is outside, blocked. So pocket must reach row/col outside 3x3, e.g. bomb at (2, 2) while we escape to (0, 1).
        _, _, world2 = _make_world(
            pos=(2, 2),
            opp=(8, 8),
            trails=[(3, 1), (3, 2), (3, 3), (2, 3), (1, 3), (0, 3), (3, 0)],
            has_bomb=True,
            t=8,
        )
        # From (2, 2), (0, 0), (0, 1), (0, 2) are outside 3x3 blast of (2, 2)!
        # Current reachable is small (cols 0..2, rows 0..2 = 9 cells); blast at (2, 2) clears 4 trails!
        decision = evaluate_bomb_options(world2, best_move_score=20.0)
        self.assertIn(decision.countdown, (2, 3, 4, 5))

    def test_search_escapes_ply2_bomb_detonation(self) -> None:
        # Bomb at (4, 4) placed at t=4 with cd=3 -> detonates at t=7 (turns_left=2 from t=5).
        # At (4, 6), moving W into (4, 5) leaves us inside blast_zone on ply 2 if we get stuck,
        # whereas moving E to (4, 7) is safely outside.
        _, _, world = _make_world(
            pos=(4, 6),
            opp=(8, 8),
            obstacles=[(3, 5), (5, 5), (3, 6), (5, 6)],
            placed=PlacedBomb(pos=(4, 4), pt=4, cd=3),
            t=5,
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
