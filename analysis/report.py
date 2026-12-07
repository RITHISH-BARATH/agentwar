"""Aggregate match statistics dashboard and trend reporter.

Strictly separates live/saved match statistics from synthetic/offline experiments.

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

from .analyzer import MISTAKE_CATEGORIES, analyze_match
from .experiments import load_experiments
from .logger import default_log_dir


@dataclass(frozen=True, slots=True)
class AggregateStats:
    """Aggregated tournament/practice statistics across valid match logs."""

    total_matches: int
    wins: int
    draws: int
    losses: int
    win_rate: float
    win_rate_excl_draws: float
    draw_rate: float
    loss_rate: float
    avg_turns: float
    avg_latency_ms: float
    max_latency_ms: float
    opp_pred_hits: int
    opp_pred_total: int
    loss_reasons: dict[str, int]
    draw_reasons: dict[str, int]
    avoidable_draws: int
    mistake_categories: dict[str, int]
    repeated_mistakes: dict[str, int]
    recommendations: list[str]
    by_seat: dict[str, dict[str, int]]
    by_start_pos: dict[str, dict[str, int]]
    by_opponent: dict[str, dict[str, int]]
    by_version: dict[str, dict[str, int]]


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


def _bump_bucket(table: dict[str, dict[str, int]], key: str, outcome: str) -> None:
    bucket = table.setdefault(key, {"W": 0, "D": 0, "L": 0})
    if outcome == "WIN":
        bucket["W"] += 1
    elif outcome == "DRAW":
        bucket["D"] += 1
    else:
        bucket["L"] += 1


def build_aggregate_stats(records: list[dict[str, Any]]) -> AggregateStats:
    """Compute aggregate performance, draw, and 9-category mistake statistics."""
    total = len(records)
    if total == 0:
        return AggregateStats(
            total_matches=0,
            wins=0,
            draws=0,
            losses=0,
            win_rate=0.0,
            win_rate_excl_draws=0.0,
            draw_rate=0.0,
            loss_rate=0.0,
            avg_turns=0.0,
            avg_latency_ms=0.0,
            max_latency_ms=0.0,
            opp_pred_hits=0,
            opp_pred_total=0,
            loss_reasons={},
            draw_reasons={},
            avoidable_draws=0,
            mistake_categories={},
            repeated_mistakes={},
            recommendations=[],
            by_seat={},
            by_start_pos={},
            by_opponent={},
            by_version={},
        )

    wins = 0
    draws = 0
    losses = 0
    turns_sum = 0
    turn_latencies: list[float] = []
    loss_reasons: Counter[str] = Counter()
    draw_reasons: Counter[str] = Counter()
    mistake_counts: Counter[str] = Counter()
    cat_counts: Counter[str] = Counter()
    rec_counts: Counter[str] = Counter()
    avoidable_draws = 0
    opp_pred_hits = 0
    opp_pred_total = 0

    by_seat: dict[str, dict[str, int]] = {}
    by_start_pos: dict[str, dict[str, int]] = {}
    by_opponent: dict[str, dict[str, int]] = {}
    by_version: dict[str, dict[str, int]] = {}

    for rec in records:
        analysis = analyze_match(rec)
        seat = str(rec.get("you", "?"))
        start_pos = str(rec.get("pos_start", "?"))
        opp_key = str(rec.get("opponent_id") or "unknown")
        ver_key = analysis.strategy_version

        _bump_bucket(by_seat, seat, analysis.outcome)
        _bump_bucket(by_start_pos, start_pos, analysis.outcome)
        _bump_bucket(by_opponent, opp_key, analysis.outcome)
        _bump_bucket(by_version, ver_key, analysis.outcome)

        turns_sum += analysis.turns_survived
        opp_pred_hits += analysis.opp_prediction_hits
        opp_pred_total += analysis.opp_prediction_total
        for t in rec.get("turns") or []:
            turn_latencies.append(float(t.get("latency_ms", 0.0)))

        if analysis.outcome == "WIN":
            wins += 1
        elif analysis.outcome == "DRAW":
            draws += 1
            draw_reasons[analysis.reason or "UNKNOWN"] += 1
            if analysis.draw_classification == "avoidable_draw":
                avoidable_draws += 1
        else:
            losses += 1
            loss_reasons[analysis.reason or "UNKNOWN"] += 1

        for cat, cnt in analysis.mistake_categories.items():
            cat_counts[cat] += cnt
        for pat in analysis.mistake_patterns:
            mistake_counts[pat] += 1
        for r in analysis.recommendations:
            rec_counts[r] += 1

    avg_lat = (sum(turn_latencies) / len(turn_latencies)) if turn_latencies else 0.0
    max_lat = max(turn_latencies) if turn_latencies else 0.0
    decisive = wins + losses
    win_excl_draws = round(100.0 * wins / decisive, 1) if decisive > 0 else 0.0

    ordered_cats = {
        cat: cat_counts[cat] for cat in MISTAKE_CATEGORIES if cat_counts.get(cat, 0) > 0
    }

    return AggregateStats(
        total_matches=total,
        wins=wins,
        draws=draws,
        losses=losses,
        win_rate=round(100.0 * wins / total, 1),
        win_rate_excl_draws=win_excl_draws,
        draw_rate=round(100.0 * draws / total, 1),
        loss_rate=round(100.0 * losses / total, 1),
        avg_turns=round(turns_sum / total, 2),
        avg_latency_ms=round(avg_lat, 2),
        max_latency_ms=round(max_lat, 2),
        opp_pred_hits=opp_pred_hits,
        opp_pred_total=opp_pred_total,
        loss_reasons=dict(loss_reasons.most_common()),
        draw_reasons=dict(draw_reasons.most_common()),
        avoidable_draws=avoidable_draws,
        mistake_categories=ordered_cats,
        repeated_mistakes=dict(mistake_counts.most_common()),
        recommendations=[r for r, _ in rec_counts.most_common(5)],
        by_seat=by_seat,
        by_start_pos=by_start_pos,
        by_opponent=by_opponent,
        by_version=by_version,
    )


def format_report(
    stats: AggregateStats,
    *,
    experiments: list[dict[str, Any]] | None = None,
) -> str:
    """Format `AggregateStats` (live matches) separately from controlled experiments."""
    opp_acc = (
        f"{100.0 * stats.opp_pred_hits / stats.opp_pred_total:.1f}% ({stats.opp_pred_hits}/{stats.opp_pred_total})"
        if stats.opp_pred_total > 0
        else "N/A"
    )
    lines = [
        "=== AgentWars Live Match Statistics Report ===",
        f"Total Matches            : {stats.total_matches}",
        f"W / D / L                : {stats.wins} / {stats.draws} / {stats.losses}",
        f"Win% (100*W/Total)       : {stats.win_rate:.1f}%",
        f"Win% Excl Draws (W/(W+L)): {stats.win_rate_excl_draws:.1f}%",
        f"Draw% / Loss%            : {stats.draw_rate:.1f}% / {stats.loss_rate:.1f}%",
        f"Avg Turns Survived       : {stats.avg_turns:.2f}",
        f"Decision Latency         : avg={stats.avg_latency_ms:.2f} ms | max={stats.max_latency_ms:.2f} ms",
        f"Opp Belief Accuracy      : {opp_acc}",
        f"Avoidable Draws          : {stats.avoidable_draws}",
        f"By Seat                  : {stats.by_seat}",
        f"By Starting Position     : {stats.by_start_pos}",
        f"By Opponent              : {stats.by_opponent}",
        f"By Strategy Version      : {stats.by_version}",
        f"Loss Reasons             : {stats.loss_reasons or 'None'}",
        f"Draw Reasons             : {stats.draw_reasons or 'None'}",
        f"Mistake Categories       : {stats.mistake_categories or 'None'}",
        f"Repeated Patterns        : {stats.repeated_mistakes or 'None'}",
        "Recommended Improvements:",
    ]
    if stats.recommendations:
        for idx, rec in enumerate(stats.recommendations, start=1):
            lines.append(f"  {idx}. {rec}")
    else:
        lines.append("  None yet (collect more matches).")

    if experiments is not None:
        accepted = [e for e in experiments if e.get("status") == "ACCEPTED"]
        rejected = [e for e in experiments if e.get("status") == "REJECTED"]
        lines.append("")
        lines.append("=== Offline Controlled Experiments (Separate from Live Stats) ===")
        lines.append(f"Total: {len(experiments)} | Accepted: {len(accepted)} | Rejected: {len(rejected)}")
        for e in experiments[-5:]:
            lines.append(
                f"  - [{e.get('status')}] {e.get('experiment_id')} ({e.get('component')}): "
                f"{e.get('candidate_score_rate')}% vs {e.get('baseline_score_rate')}% — {e.get('reason')}"
            )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AgentWars match analysis report.")
    parser.add_argument("--dir", default="", help="Override match log directory")
    args = parser.parse_args()
    log_dir = Path(args.dir) if args.dir else None
    records = load_valid_matches(log_dir)
    stats = build_aggregate_stats(records)
    experiments = load_experiments()
    print(format_report(stats, experiments=experiments))


if __name__ == "__main__":
    main()
