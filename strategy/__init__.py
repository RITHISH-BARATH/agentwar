"""Competitive strategy package for AgentWars 2026."""

from .bombs import BombDecision, active_bomb_danger, blast_zone, evaluate_bomb_options
from .evaluation import MoveScore, StrategyWeights, choose_best_move, evaluate_move
from .opponent import build_threat_map, estimated_opp_pos, predict_future_reachable
from .search import SearchResult, choose_search_move
from .territory import TerritoryMetrics, analyze_territory
from .world import WorldModel

__all__ = [
    "BombDecision",
    "MoveScore",
    "SearchResult",
    "StrategyWeights",
    "TerritoryMetrics",
    "WorldModel",
    "active_bomb_danger",
    "analyze_territory",
    "blast_zone",
    "build_threat_map",
    "choose_best_move",
    "choose_search_move",
    "estimated_opp_pos",
    "evaluate_bomb_options",
    "evaluate_move",
    "predict_future_reachable",
]
