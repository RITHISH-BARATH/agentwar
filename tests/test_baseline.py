"""Unit tests for the Phase 1 baseline agent in play.py."""

from __future__ import annotations

import os
import tempfile
import unittest

import play
from client import (
    DIR_DELTAS,
    Action,
    BoardState,
    EndInfo,
    PlacedBomb,
    StartInfo,
    TurnState,
)


def _make_start(
    *,
    you: str = "A",
    pos: tuple[int, int] = (0, 0),
    opp_start: tuple[int, int] = (8, 8),
    obstacles: list[tuple[int, int]] | None = None,
) -> StartInfo:
    return StartInfo(
        match_id="test-match-001",
        resume_token="resume-001",
        you=you,  # type: ignore[arg-type]
        size=9,
        pos=pos,
        opp_start=opp_start,
        obstacles=obstacles or [],
        turn_timeout_ms=3000,
        max_strikes=3,
    )


def _make_turn(
    board: BoardState,
    *,
    t: int = 1,
    pos: tuple[int, int] = (4, 4),
    opp: tuple[int, int] | None = None,
    trails: list[tuple[int, int]] | None = None,
    pickup: bool = False,
    has_bomb: bool = False,
    placed: PlacedBomb | None = None,
) -> TurnState:
    trail_list = trails or []
    board.update_from_turn(
        t=t,
        pos=pos,
        opp=opp,
        trails=trail_list,
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
    )
    return TurnState(
        t=t,
        pos=pos,
        opp=opp,
        trails=trail_list,
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
        deadline_ms=3000,
        board=board,
    )


class TestBaselineAgent(unittest.TestCase):
    def test_setup_and_match_end_tracking(self) -> None:
        t_state = {
            "matches": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "total_turns": 0,
            "history": [],
        }
        start = _make_start(you="A")
        m_state = play.setup_match(start, t_state)
        self.assertEqual(m_state["match_id"], "test-match-001")
        self.assertEqual(m_state["you"], "A")
        self.assertEqual(m_state["turns"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            orig_dir = os.environ.get("MATCH_LOG_DIR")
            os.environ["MATCH_LOG_DIR"] = tmp
            try:
                play.on_match_end(
                    EndInfo(winner="A", reason="OPP_NO_MOVES", t=18, you="A"),
                    m_state,
                    t_state,
                )
                play.on_match_end(
                    EndInfo(winner=None, reason="BOTH_NO_MOVES", t=12, you="A"),
                    m_state,
                    t_state,
                )
                play.on_match_end(
                    EndInfo(winner="B", reason="BLAST", t=9, you="A"),
                    m_state,
                    t_state,
                )
            finally:
                if orig_dir is None:
                    os.environ.pop("MATCH_LOG_DIR", None)
                else:
                    os.environ["MATCH_LOG_DIR"] = orig_dir

        self.assertEqual(t_state["matches"], 3)
        self.assertEqual(t_state["wins"], 1)
        self.assertEqual(t_state["draws"], 1)
        self.assertEqual(t_state["losses"], 1)
        self.assertEqual(t_state["total_turns"], 39)
        self.assertEqual(len(t_state["history"]), 3)

    def test_safe_legal_moves_respects_bounds_obstacles_trails_opp_and_bomb(self) -> None:
        start = _make_start(
            pos=(0, 0),
            obstacles=[(0, 1)],
        )
        board = BoardState.from_start(
            size=start.size,
            you=start.you,
            pos=start.pos,
            opp_start=start.opp_start,
            obstacles=start.obstacles,
        )
        # From (0, 0): valid neighbors are (0, 1), (1, 0), (1, 1).
        # (0, 1) is an obstacle; (1, 0) has a placed bomb; (1, 1) is the opponent.
        # Wait: if all 3 are blocked, legal should be empty. Let's leave (1, 1) open first.
        state = _make_turn(
            board,
            t=1,
            pos=(0, 0),
            opp=(2, 2),
            trails=[],
            placed=PlacedBomb(pos=(1, 0), pt=1, cd=None),
        )
        legal = play.safe_legal_moves(state)
        self.assertEqual(legal, ["SE"])

        # Also verify opponent & trail blocking from center (4, 4)
        board2 = BoardState.from_start(
            size=9,
            you="A",
            pos=(4, 4),
            opp_start=(8, 8),
            obstacles=[(3, 3), (3, 4)],
        )
        state2 = _make_turn(
            board2,
            t=4,
            pos=(4, 4),
            opp=(3, 5),
            trails=[(4, 3), (4, 5)],
            placed=PlacedBomb(pos=(5, 4), pt=3, cd=2),
        )
        legal2 = play.safe_legal_moves(state2)
        for d in legal2:
            dr, dc = DIR_DELTAS[d]
            dest = (4 + dr, 4 + dc)
            self.assertNotIn(dest, [(3, 3), (3, 4), (3, 5), (4, 3), (4, 5), (5, 4)])
        self.assertEqual(set(legal2), {"SW", "SE"})

    def test_on_turn_always_returns_valid_action_and_avoids_placed_bomb(self) -> None:
        obstacles = [(3, 3), (3, 4), (3, 5), (4, 3), (4, 5), (5, 3)]
        start = _make_start(pos=(4, 4), obstacles=obstacles)
        board = BoardState.from_start(
            size=9,
            you="A",
            pos=(4, 4),
            opp_start=(8, 8),
            obstacles=obstacles,
        )
        state = _make_turn(
            board,
            t=5,
            pos=(4, 4),
            placed=PlacedBomb(pos=(5, 4), pt=4, cd=None),
        )
        t_state = {"matches": 0, "wins": 0, "draws": 0, "losses": 0, "total_turns": 0, "history": []}
        m_state = play.setup_match(start, t_state)

        for _ in range(25):
            action = play.on_turn(state, m_state, t_state)
            self.assertIsInstance(action, Action)
            self.assertEqual(action.kind, "MOVE")
            self.assertEqual(action.dir, "SE")
            wire = action.to_wire(state.t)
            self.assertEqual(wire, {"op": "act", "t": 5, "move": "SE"})

    def test_on_turn_fallback_when_no_safe_moves(self) -> None:
        start = _make_start(pos=(0, 0), obstacles=[(0, 1), (1, 0), (1, 1)])
        board = BoardState.from_start(
            size=9,
            you="A",
            pos=(0, 0),
            opp_start=(8, 8),
            obstacles=start.obstacles,
        )
        state = _make_turn(board, t=1, pos=(0, 0))
        t_state = {"matches": 0, "wins": 0, "draws": 0, "losses": 0, "total_turns": 0, "history": []}
        m_state = play.setup_match(start, t_state)
        action = play.on_turn(state, m_state, t_state)
        self.assertIsInstance(action, Action)
        self.assertEqual(action.kind, "MOVE")


if __name__ == "__main__":
    unittest.main()
