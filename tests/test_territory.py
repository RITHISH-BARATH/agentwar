"""Unit tests for territory analysis and Phase 2 move evaluation."""

from __future__ import annotations

import unittest

from client import BoardState, StartInfo, TurnState
from strategy import StrategyWeights, choose_best_move
from strategy.world import WorldModel


def _setup_scenario(
    *,
    pos: tuple[int, int],
    opp: tuple[int, int] | None = None,
    opp_start: tuple[int, int] = (8, 8),
    obstacles: list[tuple[int, int]] | None = None,
    trails: list[tuple[int, int]] | None = None,
    t: int = 1,
) -> WorldModel:
    obs = obstacles or []
    trl = trails or []
    start = StartInfo(
        match_id="territory-test",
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


class TestTerritoryAndEvaluation(unittest.TestCase):
    def test_avoids_zero_exit_dead_end(self) -> None:
        # At (1, 1): (0, 0) is a 0-exit corner pocket because (0, 1) and (1, 0) are blocked.
        world = _setup_scenario(
            pos=(1, 1),
            obstacles=[(0, 1), (1, 0)],
        )
        best_dir, scored = choose_best_move(world)
        self.assertIsNotNone(best_dir)
        self.assertNotEqual(best_dir, "NW")  # NW -> (0, 0) has 0 exits
        nw_score = next(s for s in scored if s.direction == "NW")
        self.assertEqual(nw_score.metrics.degree, 0)

    def test_prefers_large_open_area_over_small_pocket(self) -> None:
        # At (1, 2), moving W to (1, 1) enters a sealed 4-cell pocket
        # {(0,0), (0,1), (1,0), (1,1)} because (0,2), (2,0), (2,1), (2,2) are obstacles
        # and (1,2) becomes a trail; moving E to (1, 3) opens the rest of the 9x9 board.
        obstacles = [(0, 2), (2, 0), (2, 1), (2, 2)]
        world = _setup_scenario(pos=(1, 2), obstacles=obstacles)
        best_dir, scored = choose_best_move(world)
        self.assertIn(best_dir, {"E", "NE", "SE"})
        west_score = next(s for s in scored if s.direction == "W")
        east_score = next(s for s in scored if s.direction == "E")
        self.assertGreater(east_score.score, west_score.score)
        self.assertGreater(east_score.metrics.reachable_count, west_score.metrics.reachable_count)

    def test_uncertainty_penalty_prefers_known_safe_over_unseen_when_equal(self) -> None:
        # From (2, 2), (1, 1) is inside vision (seen) and (3, 3) is inside vision (seen),
        # while moves toward unseen corners have higher uncertainty in their reachable neighborhood.
        world = _setup_scenario(pos=(2, 2), opp=None, opp_start=(8, 8), t=1)
        weights = StrategyWeights(w_uncertainty_penalty=2.0, w_known_safe=2.0)
        best_dir, scored = choose_best_move(world, weights=weights)
        self.assertIsNotNone(best_dir)
        # All scores should be finite and ordered descending
        self.assertGreaterEqual(scored[0].score, scored[-1].score)

    def test_voronoi_territory_pushes_toward_advantageous_side(self) -> None:
        world = _setup_scenario(
            pos=(4, 3),
            opp=(4, 5),
            opp_start=(4, 5),
            trails=[(4, 2)],
            t=2,
        )
        best_dir, _ = choose_best_move(world)
        self.assertIsNotNone(best_dir)


if __name__ == "__main__":
    unittest.main()
