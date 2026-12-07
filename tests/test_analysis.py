"""Unit tests for continuous match logging, draw/mistake analysis, and reporting."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import play
from analysis import MISTAKE_CATEGORIES, MatchLogger, analyze_match
from analysis.experiments import load_experiments, run_controlled_experiment
from analysis.replay_eval import evaluate_historical_matches
from analysis.report import build_aggregate_stats, format_report, load_valid_matches
from client import BoardState, EndInfo, StartInfo, TurnState, move
from strategy import StrategyWeights


class TestMatchAnalysisSystem(unittest.TestCase):
    def test_logger_excludes_secrets_and_saves_structured_json(self) -> None:
        start = StartInfo(
            match_id="log-match-1",
            resume_token="secret-resume-token-xyz",
            you="A",
            size=9,
            pos=(4, 3),
            opp_start=(4, 5),
            obstacles=[(0, 2)],
            turn_timeout_ms=3000,
            max_strikes=3,
        )
        board = BoardState.from_start(
            size=9, you="A", pos=(4, 3), opp_start=(4, 5), obstacles=[(0, 2)]
        )
        logger = MatchLogger.from_start(start)
        board.update_from_turn(
            t=1, pos=(4, 3), opp=(4, 5), trails=[], pickup=False, has_bomb=False, placed=None, strikes=0
        )
        state = TurnState(
            t=1,
            pos=(4, 3),
            opp=(4, 5),
            trails=[],
            pickup=False,
            has_bomb=False,
            placed=None,
            strikes=0,
            deadline_ms=3000,
            board=board,
        )
        logger.record_turn(
            state=state,
            legal_moves=["N", "S", "E"],
            action=move("E"),
            latency_ms=12.345,
            reachable_area=70,
        )
        logger.record_end(EndInfo(winner="A", reason="NO_MOVES", t=18, you="A"))

        with tempfile.TemporaryDirectory() as tmp:
            out_path = logger.save(log_dir=Path(tmp))
            raw_text = out_path.read_text(encoding="utf-8")
            self.assertNotIn("secret-resume-token-xyz", raw_text)
            data = json.loads(raw_text)
            self.assertEqual(data["match_id"], "log-match-1")
            self.assertEqual(data["end"]["outcome"], "WIN")
            self.assertEqual(len(data["turns"]), 1)

    def test_draw_analysis_distinguishes_avoidable_vs_forced(self) -> None:
        avoidable_rec = {
            "match_id": "draw-avoidable",
            "you": "A",
            "turn_timeout_ms": 3000,
            "turns": [
                {"t": 17, "pos": [6, 5], "legal_moves": ["E", "S", "SE"], "latency_ms": 15.0, "reachable_area": 30, "has_bomb": False, "action": {"kind": "MOVE", "dir": "E"}},
                {"t": 18, "pos": [6, 6], "legal_moves": ["NW", "S", "SW"], "latency_ms": 18.0, "reachable_area": 28, "has_bomb": False, "action": {"kind": "MOVE", "dir": "NW"}},
                {"t": 19, "pos": [5, 5], "legal_moves": [], "latency_ms": 1.0, "reachable_area": 1, "has_bomb": False, "action": {"kind": "MOVE", "dir": "N"}},
            ],
            "end": {
                "winner": None,
                "outcome": "DRAW",
                "reason": "DRAW_NO_MOVES",
                "turns_survived": 19,
                "final_board": {
                    "size": 9,
                    "obstacles": [[0, 2]],
                    "trails": [[4, 4], [4, 5], [5, 6], [6, 5], [6, 6]],
                    "posA": [5, 5],
                    "posB": [5, 4],
                },
            },
        }
        a1 = analyze_match(avoidable_rec)
        self.assertTrue(a1.both_no_moves_draw)
        self.assertEqual(a1.draw_classification, "avoidable_draw")
        self.assertIn("avoidable_draw_in_endgame", a1.mistake_patterns)

        forced_rec = {
            "match_id": "draw-forced",
            "you": "A",
            "turn_timeout_ms": 3000,
            "turns": [
                {"t": 35, "pos": [0, 0], "legal_moves": ["E"], "latency_ms": 10.0, "reachable_area": 2, "has_bomb": False, "action": {"kind": "MOVE", "dir": "E"}},
            ],
            "end": {
                "winner": None,
                "outcome": "DRAW",
                "reason": "DRAW_NO_MOVES",
                "turns_survived": 35,
                "final_board": {
                    "size": 9,
                    "obstacles": [],
                    "trails": [[r, c] for r in range(9) for c in range(9) if not (r == 0 and c <= 1)][:70],
                    "posA": [0, 0],
                    "posB": [0, 1],
                },
            },
        }
        a2 = analyze_match(forced_rec)
        self.assertEqual(a2.draw_classification, "strategically_acceptable_or_forced")

    def test_aggregate_report_and_incomplete_file_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Incomplete / corrupt files should be ignored safely.
            (tmp_path / "broken.json").write_text("{not-json", encoding="utf-8")
            (tmp_path / "incomplete.json").write_text(json.dumps({"match_id": "inc", "end": None}), encoding="utf-8")

            valid = {
                "match_id": "m1",
                "you": "A",
                "turn_timeout_ms": 3000,
                "turns": [{"t": 1, "pos": [4, 3], "legal_moves": ["N", "E"], "latency_ms": 20.0, "action": {"kind": "MOVE", "dir": "E"}}],
                "end": {"winner": "A", "outcome": "WIN", "reason": "NO_MOVES", "turns_survived": 20},
            }
            (tmp_path / "m1.json").write_text(json.dumps(valid), encoding="utf-8")

            loaded = load_valid_matches(tmp_path)
            self.assertEqual(len(loaded), 1)
            stats = build_aggregate_stats(loaded)
            self.assertEqual(stats.total_matches, 1)
            self.assertEqual(stats.win_rate, 100.0)
            self.assertEqual(stats.win_rate_excl_draws, 100.0)
            report = format_report(stats)
            self.assertIn("Total Matches            : 1", report)

    def test_fog_of_war_counterfactual_earliest_mistake_and_categories(self) -> None:
        # At (1, 2) with obstacles [(0,2),(2,0),(2,1),(2,2)], moving W into (1, 1) enters
        # a 4-cell sealed pocket while E opens the rest of the board.
        rec = {
            "match_id": "cf-test",
            "strategy_version": "v-test",
            "you": "A",
            "size": 9,
            "pos_start": [1, 2],
            "opp_start": [8, 8],
            "obstacles": [[0, 2], [2, 0], [2, 1], [2, 2]],
            "turn_timeout_ms": 3000,
            "max_strikes": 3,
            "turns": [
                {
                    "t": 1,
                    "pos": [1, 2],
                    "opp": None,
                    "visible_trails": [],
                    "pickup": False,
                    "has_bomb": False,
                    "placed": None,
                    "strikes": 0,
                    "legal_moves": ["W", "E"],
                    "action": {"kind": "MOVE", "dir": "W"},
                    "latency_ms": 10.0,
                }
            ],
            "end": {
                "winner": "B",
                "outcome": "LOSS",
                "reason": "NO_MOVES",
                "turns_survived": 4,
            },
        }
        res = analyze_match(rec)
        self.assertEqual(res.earliest_mistake_turn, 1)
        self.assertIn("Poor territory management", res.mistake_categories)
        for cat in res.mistake_categories:
            self.assertIn(cat, MISTAKE_CATEGORIES)

    def test_controlled_experiment_gating_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_path = Path(tmp) / "history.json"
            rec_ok = run_controlled_experiment(
                experiment_id="exp-001",
                hypothesis="Baseline vs baseline check",
                component="evaluation",
                baseline_version="test-base",
                baseline_weights=StrategyWeights(),
                candidate_weights=StrategyWeights(),
                candidate_params={"w_centrality": 1.6},
                seeds=[11, 23],
                record_path=exp_path,
            )
            self.assertEqual(rec_ok.status, "ACCEPTED")
            self.assertEqual(rec_ok.candidate_invalid, 0)
            history = load_experiments(exp_path)
            self.assertEqual(len(history), 1)

    def test_play_lifecycle_saves_match_log_and_replay_eval_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orig_dir = os.environ.get("MATCH_LOG_DIR")
            os.environ["MATCH_LOG_DIR"] = tmp
            try:
                start = StartInfo(
                    match_id="integration-001",
                    resume_token="secret-token",
                    you="A",
                    size=9,
                    pos=(4, 3),
                    opp_start=(4, 5),
                    obstacles=[(0, 2)],
                    turn_timeout_ms=3000,
                    max_strikes=3,
                )
                board = BoardState.from_start(
                    size=9, you="A", pos=(4, 3), opp_start=(4, 5), obstacles=[(0, 2)]
                )
                t_state = {"matches": 0, "wins": 0, "draws": 0, "losses": 0, "total_turns": 0, "history": []}
                m_state = play.setup_match(start, t_state)

                board.update_from_turn(t=1, pos=(4, 3), opp=(4, 5), trails=[], pickup=False, has_bomb=False, placed=None, strikes=0)
                state = TurnState(t=1, pos=(4, 3), opp=(4, 5), trails=[], pickup=False, has_bomb=False, placed=None, strikes=0, deadline_ms=3000, board=board)
                _ = play.on_turn(state, m_state, t_state)
                play.on_match_end(EndInfo(winner="A", reason="NO_MOVES", t=1, you="A"), m_state, t_state)

                saved = load_valid_matches(Path(tmp))
                self.assertEqual(len(saved), 1)

                eval_res = evaluate_historical_matches(
                    saved,
                    candidate_weights=StrategyWeights(w_centrality=0.2),
                )
                self.assertEqual(eval_res.matches_evaluated, 1)
                self.assertEqual(eval_res.turns_evaluated, 1)
                self.assertEqual(eval_res.invalid_decisions, 0)
            finally:
                if orig_dir is None:
                    os.environ.pop("MATCH_LOG_DIR", None)
                else:
                    os.environ["MATCH_LOG_DIR"] = orig_dir


if __name__ == "__main__":
    unittest.main()
