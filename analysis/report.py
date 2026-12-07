"""Aggregate match statistics dashboard and trend reporter.

Usage:
    .venv/bin/python -m analysis.report
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .analyzer import analyze_match
from .logger import default_log_dir


@dataclass(frozen=True, slots=True)
class AggregateStats:
    """Aggregated tournament/practice statistics across valid match logs."""

    total_matches: int
    wins: int
    draws: int
    losses: int
    win_rate: float
    draw_rate: float
    loss_rate: float
    avg_turns: float
    avg_latency_ms: float
    max_latency_ms: float
    loss_reasons: dict[str, int]
    draw_reasons: dict[str, int]
    avoidable_draws: int
    repeated_mistakes: dict[str, int]
    recommendations: list[str]
    by_seat: dict[str, dict[str, int]]


def load_valid_matches(log_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load complete match JSON records from `log_dir`, skipping incomplete files."""
    target = log_dir if log_dir is not None else default_log_dir()
    if not target.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(target.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        end = data.get("end")
        if not isinstance(end, dict) or end.get("outcome") not in {"WIN", "LOSS", "DRAW"}:
            continue
        records.append(data)
    return records


def build_aggregate_stats(records: list[dict[str, Any]]) -> AggregateStats:
    """Compute aggregate performance, draw, and mistake statistics."""
    total = len(records)
    if total == 0:
        return AggregateStats(
            total_matches=0,
            wins=0,
            draws=0,
            losses=0,
            win_rate=0.0,
            draw_rate=0.0,
            loss_rate=0.0,
            avg_turns=0.0,
            avg_latency_ms=0.0,
            max_latency_ms=0.0,
            loss_reasons={},
            draw_reasons={},
            avoidable_draws=0,
            repeated_mistakes={},
            recommendations=[],
            by_seat={},
        )

    wins = 0
    draws = 0
    losses = 0
    turns_sum = 0
    turn_latencies: list[float] = []
    loss_reasons: Counter[str] = Counter()
    draw_reasons: Counter[str] = Counter()
    mistake_counts: Counter[str] = Counter()
    rec_counts: Counter[str] = Counter()
    avoidable_draws = 0
    by_seat: dict[str, dict[str, int]] = {}

    for rec in records:
        analysis = analyze_match(rec)
        seat = str(rec.get("you", "?"))
        seat_bucket = by_seat.setdefault(seat, {"W": 0, "D": 0, "L": 0})

        turns_sum += analysis.turns_survived
        for t in rec.get("turns") or []:
            turn_latencies.append(float(t.get("latency_ms", 0.0)))

        if analysis.outcome == "WIN":
            wins += 1
            seat_bucket["W"] += 1
        elif analysis.outcome == "DRAW":
            draws += 1
            seat_bucket["D"] += 1
            draw_reasons[analysis.reason or "UNKNOWN"] += 1
            if analysis.draw_classification == "avoidable_draw":
                avoidable_draws += 1
        else:
            losses += 1
            seat_bucket["L"] += 1
            loss_reasons[analysis.reason or "UNKNOWN"] += 1

        for pat in analysis.mistake_patterns:
            mistake_counts[pat] += 1
        for r in analysis.recommendations:
            rec_counts[r] += 1

    avg_lat = (sum(turn_latencies) / len(turn_latencies)) if turn_latencies else 0.0
    max_lat = max(turn_latencies) if turn_latencies else 0.0

    return AggregateStats(
        total_matches=total,
        wins=wins,
        draws=draws,
        losses=losses,
        win_rate=round(100.0 * wins / total, 1),
        draw_rate=round(100.0 * draws / total, 1),
        loss_rate=round(100.0 * losses / total, 1),
        avg_turns=round(turns_sum / total, 2),
        avg_latency_ms=round(avg_lat, 2),
        max_latency_ms=round(max_lat, 2),
        loss_reasons=dict(loss_reasons.most_common()),
        draw_reasons=dict(draw_reasons.most_common()),
        avoidable_draws=avoidable_draws,
        repeated_mistakes=dict(mistake_counts.most_common()),
        recommendations=[r for r, _ in rec_counts.most_common(5)],
        by_seat=by_seat,
    )


def format_report(stats: AggregateStats) -> str:
    """Format `AggregateStats` into a human-readable dashboard report."""
    lines = [
        "=== AgentWars Match Statistics Report ===",
        f"Total Matches      : {stats.total_matches}",
        f"W / D / L          : {stats.wins} / {stats.draws} / {stats.losses}",
        f"Win / Draw / Loss  : {stats.win_rate:.1f}% / {stats.draw_rate:.1f}% / {stats.loss_rate:.1f}%",
        f"Avg Turns Survived : {stats.avg_turns:.2f}",
        f"Decision Latency   : avg={stats.avg_latency_ms:.2f} ms | max={stats.max_latency_ms:.2f} ms",
        f"Avoidable Draws    : {stats.avoidable_draws}",
        f"By Seat            : {stats.by_seat}",
        f"Loss Reasons       : {stats.loss_reasons or 'None'}",
        f"Draw Reasons       : {stats.draw_reasons or 'None'}",
        f"Repeated Mistakes  : {stats.repeated_mistakes or 'None'}",
        "Recommended Improvements:",
    ]
    if stats.recommendations:
        for idx, rec in enumerate(stats.recommendations, start=1):
            lines.append(f"  {idx}. {rec}")
    else:
        lines.append("  None yet (collect more matches).")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AgentWars match analysis report.")
    parser.add_argument("--dir", default="", help="Override match log directory")
    args = parser.parse_args()
    log_dir = Path(args.dir) if args.dir else None
    records = load_valid_matches(log_dir)
    stats = build_aggregate_stats(records)
    print(format_report(stats))


if __name__ == "__main__":
    main()
