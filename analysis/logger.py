"""Structured per-match JSON logger for AgentWars (never stores secrets)."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from client import Action, Direction, EndInfo, StartInfo, TurnState


def detect_strategy_version() -> str:
    """Return `STRATEGY_VERSION` env var or current git short SHA."""
    env_ver = os.getenv("STRATEGY_VERSION", "").strip()
    if env_ver:
        return env_ver
    try:
        root = Path(__file__).resolve().parent.parent
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.0,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return "unknown"


def default_log_dir() -> Path:
    """Return the directory where match JSON logs are saved."""
    raw = os.getenv("MATCH_LOG_DIR", "").strip()
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parent.parent / "matches"


def _serialize_action(action: Action) -> dict[str, Any]:
    if action.kind == "MOVE":
        return {"kind": "MOVE", "dir": action.dir}
    return {"kind": "BOMB", "cd": action.cd}


@dataclass(slots=True)
class MatchLogger:
    """Collects per-match and per-turn telemetry and writes structured JSON."""

    match_id: str
    you: str
    size: int
    pos_start: list[int]
    opp_start: list[int]
    obstacles: list[list[int]]
    turn_timeout_ms: int
    max_strikes: int
    started_at: str
    strategy_version: str = "unknown"
    opponent_id: str | None = None
    turns: list[dict[str, Any]] = field(default_factory=list)
    end_record: dict[str, Any] | None = None

    @classmethod
    def from_start(cls, start: StartInfo, *, strategy_version: str | None = None) -> MatchLogger:
        """Create a logger from `StartInfo`, excluding `resume_token` and credentials."""
        opp_id = None
        if isinstance(start.raw, dict):
            raw_opp = start.raw.get("opponent") or start.raw.get("oppName") or start.raw.get("oppId")
            if raw_opp is not None:
                opp_id = str(raw_opp)

        return cls(
            match_id=start.match_id,
            you=start.you,
            size=start.size,
            pos_start=[int(start.pos[0]), int(start.pos[1])],
            opp_start=[int(start.opp_start[0]), int(start.opp_start[1])],
            obstacles=[[int(r), int(c)] for r, c in start.obstacles],
            turn_timeout_ms=int(start.turn_timeout_ms),
            max_strikes=int(start.max_strikes),
            started_at=datetime.now(timezone.utc).isoformat(),
            strategy_version=strategy_version or detect_strategy_version(),
            opponent_id=opp_id,
        )

    def record_turn(
        self,
        *,
        state: TurnState,
        legal_moves: list[Direction],
        action: Action,
        latency_ms: float,
        reachable_area: int | None = None,
        fallback_used: bool = False,
        error: str | None = None,
    ) -> None:
        """Append a single turn snapshot."""
        self.turns.append(
            {
                "t": int(state.t),
                "pos": [int(state.pos[0]), int(state.pos[1])],
                "opp": [int(state.opp[0]), int(state.opp[1])] if state.opp is not None else None,
                "visible_trails": [[int(r), int(c)] for r, c in state.trails],
                "remembered_trails_count": len(state.board.trails),
                "pickup": bool(state.pickup),
                "has_bomb": bool(state.has_bomb),
                "placed": (
                    {
                        "pos": [int(state.placed.pos[0]), int(state.placed.pos[1])],
                        "pt": int(state.placed.pt),
                        "cd": state.placed.cd,
                    }
                    if state.placed is not None
                    else None
                ),
                "strikes": int(state.strikes),
                "legal_moves": list(legal_moves),
                "action": _serialize_action(action),
                "latency_ms": round(float(latency_ms), 3),
                "reachable_area": reachable_area,
                "fallback_used": bool(fallback_used),
                "error": error,
            }
        )

    def record_end(self, end: EndInfo) -> None:
        """Record match completion metadata and `final_board`."""
        outcome = "DRAW" if end.is_draw else ("WIN" if end.is_win else "LOSS")
        opp_id = self.opponent_id
        if opp_id is None and isinstance(end.raw, dict):
            raw_opp = end.raw.get("opponent") or end.raw.get("oppName") or end.raw.get("oppId")
            if raw_opp is not None:
                opp_id = str(raw_opp)
        self.opponent_id = opp_id

        self.end_record = {
            "winner": end.winner,
            "outcome": outcome,
            "reason": end.reason,
            "turns_survived": int(end.t),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "final_board": end.final_board,
        }

    def to_dict(self, analysis: dict[str, Any] | None = None) -> dict[str, Any]:
        """Serialize complete match record to a JSON-safe dictionary."""
        payload: dict[str, Any] = {
            "schema_version": 2,
            "strategy_version": self.strategy_version,
            "match_id": self.match_id,
            "you": self.you,
            "opponent_id": self.opponent_id,
            "size": self.size,
            "pos_start": self.pos_start,
            "opp_start": self.opp_start,
            "obstacles": self.obstacles,
            "turn_timeout_ms": self.turn_timeout_ms,
            "max_strikes": self.max_strikes,
            "started_at": self.started_at,
            "turns": self.turns,
            "end": self.end_record,
        }
        if analysis is not None:
            payload["analysis"] = analysis
        return payload

    def save(
        self,
        *,
        log_dir: Path | None = None,
        analysis: dict[str, Any] | None = None,
    ) -> Path:
        """Write match JSON to `log_dir` and return the created file path."""
        target_dir = log_dir if log_dir is not None else default_log_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        short_id = (self.match_id or "unknown")[:8]
        out_path = target_dir / f"{stamp}_{short_id}.json"
        out_path.write_text(json.dumps(self.to_dict(analysis=analysis), indent=2), encoding="utf-8")
        return out_path
