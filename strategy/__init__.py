"""Competitive strategy package for AgentWars 2026."""

from .evaluation import MoveScore, StrategyWeights, choose_best_move, evaluate_move
from .opponent import build_threat_map, estimated_opp_pos, predict_future_reachable
from .search import SearchResult, choose_search_move
from .territory import TerritoryMetrics, analyze_territory
from .world import WorldModel

__all__ = [
    "MoveScore",
    "SearchResult",
    "StrategyWeights",
    "TerritoryMetrics",
    "WorldModel",
    "analyze_territory",
    "build_threat_map",
    "choose_best_move",
    "choose_search_move",
    "estimated_opp_pos",
    "evaluate_move",
    "predict_future_reachable",
]
