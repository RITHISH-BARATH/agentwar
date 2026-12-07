"""Stress tests for Phase 5: edge cases, restricted boards, bomb threats, and fallback safety."""

from __future__ import annotations

import unittest

import play
from client import Action, BoardState, PlacedBomb, StartInfo, TurnState


def _build_turn(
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
    deadline_ms: int = 3000,
) -> tuple[StartInfo, TurnState, dict]:
    obs = obstacles or []
    trl = trails or []
    start = StartInfo(
        match_id="stress-test",
        resume_token="r",
        you="A",
        size=9,
        pos=pos,
        opp_start=opp_start,
        obstacles=obs,
        turn_timeout_ms=deadline_ms,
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
        deadline_ms=deadline_ms,
        board=board,
    )
    t_state = {"matches": 0, "wins": 0, "draws": 0, "losses": 0, "total_turns": 0, "history": []}
    m_state = play.setup_match(start, t_state)
    return start, state, m_state


class TestStressAndReliability(unittest.TestCase):
    def test_highly_restricted_single_legal_move(self) -> None:
        # At (0, 0) with (0, 1) and (1, 0) blocked -> only SE (1, 1) is legal.
        _, state, m_state = _build_turn(pos=(0, 0), obstacles=[(0, 1), (1, 0)])
        act = play.on_turn(state, m_state, {})
        self.assertEqual(act.kind, "MOVE")
        self.assertEqual(act.dir, "SE")

    def test_large_open_area_with_center_pickup_contested(self) -> None:
        _, state, m_state = _build_turn(pos=(3, 3), opp=(6, 6), pickup=True, t=4)
        act = play.on_turn(state, m_state, {})
        self.assertIsInstance(act, Action)
        self.assertEqual(act.kind, "MOVE")
        # Should step toward/onto (4, 4) or stay in open center
        self.assertIn(act.dir, {"SE", "E", "S"})

    def test_narrow_passage_multiple_dead_ends(self) -> None:
        # From (2, 2), NW/N/NE/W/SW lead to dead ends; E leads to open space.
        obstacles = [
            (0, 0), (0, 1), (0, 2), (0, 3),
            (1, 0), (1, 3),
            (2, 0), (3, 0), (3, 1), (3, 2), (3, 3),
        ]
        _, state, m_state = _build_turn(pos=(2, 2), obstacles=obstacles, trails=[(2, 1)])
        act = play.on_turn(state, m_state, {})
        self.assertEqual(act.kind, "MOVE")
        self.assertEqual(act.dir, "E")

    def test_unexpected_deadline_zero_and_missing_world_fallback(self) -> None:
        _, state, m_state = _build_turn(pos=(4, 4), deadline_ms=0)
        # Normal call with deadline_ms=0
        act = play.on_turn(state, m_state, {})
        self.assertIsInstance(act, Action)

        # Corrupted match_state["world"] triggers safe fallback without crashing
        m_state["world"] = "corrupted"  # type: ignore[assignment]
        act_fallback = play.on_turn(state, m_state, {})
        self.assertIsInstance(act_fallback, Action)
        self.assertEqual(act_fallback.kind, "MOVE")

    def test_bomb_threat_and_fog_of_war_uncertainty(self) -> None:
        _, state, m_state = _build_turn(
            pos=(4, 5),
            opp=None,
            opp_start=(8, 8),
            placed=PlacedBomb(pos=(4, 4), pt=4, cd=None),
            t=6,
        )
        act = play.on_turn(state, m_state, {})
        self.assertEqual(act.kind, "MOVE")
        dest = state.board.simulate_move(act.dir)  # type: ignore[arg-type]
        self.assertIsNotNone(dest)
        self.assertGreater(max(abs(dest[0] - 4), abs(dest[1] - 4)), 1)  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
