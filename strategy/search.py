"""Time-bounded bitmask Minimax (Alpha-Beta) and lookahead search for Isolation Arena."""

from __future__ import annotations

import time
from dataclasses import dataclass

from client import BOARD_SIZE, CENTRE, DIR_DELTAS, DIRECTIONS, Coord, Direction

from .bombs import active_bomb_danger, blast_zone
from .evaluation import StrategyWeights
from .opponent import build_threat_map, estimated_opp_pos
from .world import WorldModel

_TT_EXACT = 0
_TT_LOWER = 1
_TT_UPPER = 2

_N = BOARD_SIZE * BOARD_SIZE
_DELTAS = tuple(DIR_DELTAS.values())


def _build_tables() -> tuple[
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
    tuple[dict[Direction, int], ...],
    tuple[int, ...],
]:
    neighbor_masks: list[int] = [0] * _N
    neighbors: list[tuple[int, ...]] = [() for _ in range(_N)]
    dir_to_idx: list[dict[Direction, int]] = [{} for _ in range(_N)]
    centrality: list[int] = [0] * _N

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            idx = r * BOARD_SIZE + c
            centrality[idx] = 4 - max(abs(r - 4), abs(c - 4))
            mask = 0
            n_list: list[int] = []
            d_map: dict[Direction, int] = {}
            for d in DIRECTIONS:
                dr, dc = DIR_DELTAS[d]
                nr, nc = r + dr, c + dc
                if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                    n_idx = nr * BOARD_SIZE + nc
                    mask |= 1 << n_idx
                    n_list.append(n_idx)
                    d_map[d] = n_idx
            neighbor_masks[idx] = mask
            neighbors[idx] = tuple(n_list)
            dir_to_idx[idx] = d_map

    return (
        tuple(neighbor_masks),
        tuple(neighbors),
        tuple(dir_to_idx),
        tuple(centrality),
    )


_NEIGHBOR_MASKS, _NEIGHBORS, _DIR_TO_IDX, _CENTRALITY = _build_tables()
_BORDER_MASK = 0
for _r in range(BOARD_SIZE):
    for _c in range(BOARD_SIZE):
        if _r in (0, BOARD_SIZE - 1) or _c in (0, BOARD_SIZE - 1):
            _BORDER_MASK |= 1 << (_r * BOARD_SIZE + _c)


class _SearchTimeout(Exception):
    """Internal signal raised when the per-turn time budget expires."""


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Result of iterative-deepening search."""

    direction: Direction | None
    score: float
    depth_reached: int
    nodes: int
    elapsed_ms: float


def _coord_to_idx(coord: Coord) -> int:
    return coord[0] * BOARD_SIZE + coord[1]


def _bitmask_flood(start: int, blocked: int) -> tuple[int, int]:
    """Return `(reachable_mask, narrow_count)` via bitmask BFS from `start`."""
    visited = 1 << start
    frontier = visited
    narrow = 0
    while frontier:
        next_f = 0
        f = frontier
        while f:
            lsb = f & -f
            f ^= lsb
            idx = lsb.bit_length() - 1
            deg = (_NEIGHBOR_MASKS[idx] & ~blocked).bit_count()
            if deg <= 2:
                narrow += 1
            next_f |= _NEIGHBOR_MASKS[idx]
        frontier = next_f & ~(visited | blocked)
        visited |= frontier
    return visited, narrow


def _bitmask_voronoi(my_pos: int, opp_pos: int, blocked: int) -> tuple[int, int, int, int, int, int]:
    """Simultaneous wave-front BFS returning `(my_area, opp_area, my_vor, opp_vor, my_reach_mask, narrow)`."""
    my_vis = 1 << my_pos
    opp_vis = 1 << opp_pos
    my_f = my_vis
    opp_f = opp_vis
    my_vor = 0
    opp_vor = 0
    both_blocked = blocked | my_vis | opp_vis

    while my_f or opp_f:
        next_my = 0
        f = my_f
        while f:
            lsb = f & -f
            f ^= lsb
            next_my |= _NEIGHBOR_MASKS[lsb.bit_length() - 1]
        next_my &= ~both_blocked

        next_opp = 0
        f = opp_f
        while f:
            lsb = f & -f
            f ^= lsb
            next_opp |= _NEIGHBOR_MASKS[lsb.bit_length() - 1]
        next_opp &= ~both_blocked

        only_my = next_my & ~next_opp
        only_opp = next_opp & ~next_my
        my_vor += only_my.bit_count()
        opp_vor += only_opp.bit_count()

        newly_claimed = next_my | next_opp
        both_blocked |= newly_claimed
        my_f = next_my
        opp_f = next_opp

    my_reach, narrow = _bitmask_flood(my_pos, blocked | (1 << opp_pos))
    opp_reach, _ = _bitmask_flood(opp_pos, blocked | (1 << my_pos))
    return my_reach.bit_count(), opp_reach.bit_count(), my_vor, opp_vor, my_reach, narrow


def _compute_pickup_bonus(
    my_pos: int,
    my_reach: int,
    pickup_idx: int | None,
    collected_bomb: bool,
    my_deg: int,
) -> float:
    """Opportunistic pickup bonus: never chase across the board or into tight pockets."""
    if pickup_idx is None or my_deg <= 2:
        return 0.0
    if collected_bomb or my_pos == pickup_idx:
        return 14.0
    if not (my_reach & (1 << pickup_idx)):
        return 0.0
    mr, mc = divmod(my_pos, BOARD_SIZE)
    pr, pc = divmod(pickup_idx, BOARD_SIZE)
    dist = max(abs(mr - pr), abs(mc - pc))
    if dist > 3:
        return 0.0
    return max(0.0, 2.5 * (4 - dist))


def _evaluate_leaf(
    my_pos: int,
    opp_pos: int | None,
    blocked: int,
    *,
    threat_weights: tuple[float, ...],
    bomb_danger: tuple[float, ...],
    pickup_idx: int | None,
    collected_bomb: bool,
    weights: StrategyWeights,
) -> float:
    """Fast heuristic leaf evaluation combining territory, mobility, threat, and bombs."""
    my_deg = (_NEIGHBOR_MASKS[my_pos] & ~blocked & ~(1 << opp_pos if opp_pos is not None else 0)).bit_count()
    if my_deg == 0:
        return -90_000.0

    bomb_pen = 0.0
    bd = bomb_danger[my_pos]
    if bd >= 0.99:
        bomb_pen = 80_000.0
    elif bd > 0.0:
        bomb_pen = 90.0 * bd

    border_pen = 0.0
    mr, mc = divmod(my_pos, BOARD_SIZE)
    if mr == 0 or mr == BOARD_SIZE - 1:
        border_pen += weights.w_edge_penalty
    if mc == 0 or mc == BOARD_SIZE - 1:
        border_pen += weights.w_edge_penalty

    if opp_pos is not None:
        opp_deg = (_NEIGHBOR_MASKS[opp_pos] & ~blocked & ~(1 << my_pos)).bit_count()
        if opp_deg == 0:
            return 90_000.0 - bomb_pen
        my_area, opp_area, my_vor, opp_vor, my_reach, narrow = _bitmask_voronoi(
            my_pos, opp_pos, blocked
        )
        pickup_bonus = _compute_pickup_bonus(my_pos, my_reach, pickup_idx, collected_bomb, my_deg)

        score = 0.0
        score += weights.w_reachable * (my_area - 0.55 * opp_area)
        score += weights.w_voronoi * (my_vor - opp_vor)
        score += weights.w_mobility * (my_deg - 0.5 * opp_deg)
        score -= weights.w_bottleneck_penalty * narrow
        score += weights.w_centrality * _CENTRALITY[my_pos]
        score += pickup_bonus - bomb_pen - border_pen
        if my_deg == 1:
            score -= weights.w_one_exit_penalty
        elif my_deg == 2:
            score -= weights.w_two_exit_penalty
        return score

    my_reach, narrow = _bitmask_flood(my_pos, blocked)
    my_area = my_reach.bit_count()
    pickup_bonus = _compute_pickup_bonus(my_pos, my_reach, pickup_idx, collected_bomb, my_deg)

    score = 0.0
    score += weights.w_reachable * my_area
    score += weights.w_mobility * my_deg
    score -= weights.w_bottleneck_penalty * narrow
    score += weights.w_centrality * _CENTRALITY[my_pos]
    score -= 12.0 * threat_weights[my_pos]
    score += pickup_bonus - bomb_pen - border_pen
    if my_deg == 1:
        score -= weights.w_one_exit_penalty
    elif my_deg == 2:
        score -= weights.w_two_exit_penalty
    return score


def _ordered_moves(pos: int, other_pos: int | None, blocked: int) -> list[int]:
    """Generate legal moves ordered by local mobility + centrality."""
    other_bit = (1 << other_pos) if other_pos is not None else 0
    cand_mask = _NEIGHBOR_MASKS[pos] & ~blocked & ~other_bit
    moves: list[int] = []
    next_blocked = blocked | (1 << pos)
    while cand_mask:
        lsb = cand_mask & -cand_mask
        cand_mask ^= lsb
        m = lsb.bit_length() - 1
        moves.append(m)
    moves.sort(
        key=lambda m: (
            (_NEIGHBOR_MASKS[m] & ~next_blocked & ~other_bit).bit_count(),
            _CENTRALITY[m],
        ),
        reverse=True,
    )
    return moves


class _Searcher:
    __slots__ = (
        "threat_weights",
        "bomb_danger",
        "bomb_det_ply",
        "bomb_zone_mask",
        "pickup_idx",
        "weights",
        "deadline_s",
        "nodes",
        "tt",
    )

    def __init__(
        self,
        threat_weights: tuple[float, ...],
        bomb_danger: tuple[float, ...],
        bomb_det_ply: int | None,
        bomb_zone_mask: int,
        pickup_idx: int | None,
        weights: StrategyWeights,
        deadline_s: float | None,
    ) -> None:
        self.threat_weights = threat_weights
        self.bomb_danger = bomb_danger
        self.bomb_det_ply = bomb_det_ply
        self.bomb_zone_mask = bomb_zone_mask
        self.pickup_idx = pickup_idx
        self.weights = weights
        self.deadline_s = deadline_s
        self.nodes = 0
        self.tt: dict[tuple[int, int | None, int, int, bool], tuple[int, float]] = {}

    def _check_time(self) -> None:
        if self.deadline_s is not None and (self.nodes & 63) == 0:
            if time.perf_counter() >= self.deadline_s:
                raise _SearchTimeout()

    def search_two_player(
        self,
        my_pos: int,
        opp_pos: int,
        blocked: int,
        ply: int,
        depth_left: int,
        alpha: float,
        beta: float,
        collected_bomb: bool = False,
    ) -> float:
        self.nodes += 1
        self._check_time()

        if self.pickup_idx is not None and my_pos == self.pickup_idx:
            collected_bomb = True

        # Check blast detonation at the exact ply it occurs.
        if self.bomb_det_ply is not None and ply == self.bomb_det_ply:
            my_hit = bool(self.bomb_zone_mask & (1 << my_pos))
            opp_hit = bool(self.bomb_zone_mask & (1 << opp_pos))
            if my_hit and opp_hit:
                return 0.0
            if my_hit:
                return -80_000.0 + ply * 100.0
            if opp_hit:
                return 80_000.0 - ply * 100.0

        key = (my_pos, opp_pos, blocked, depth_left, collected_bomb)
        cached = self.tt.get(key)
        orig_alpha = alpha
        if cached is not None:
            flag, c_val = cached
            if flag == _TT_EXACT:
                return c_val
            if flag == _TT_LOWER and c_val > alpha:
                alpha = c_val
            elif flag == _TT_UPPER and c_val < beta:
                beta = c_val
            if alpha >= beta:
                return c_val

        if depth_left <= 0:
            my_mask = _NEIGHBOR_MASKS[my_pos] & ~blocked & ~(1 << opp_pos)
            opp_mask = _NEIGHBOR_MASKS[opp_pos] & ~blocked & ~(1 << my_pos)
            if not my_mask and not opp_mask:
                return 0.0
            if not my_mask:
                return -100_000.0 + ply * 100.0
            if not opp_mask:
                return 100_000.0 - ply * 100.0
            val = _evaluate_leaf(
                my_pos,
                opp_pos,
                blocked,
                threat_weights=self.threat_weights,
                bomb_danger=self.bomb_danger,
                pickup_idx=self.pickup_idx,
                collected_bomb=collected_bomb,
                weights=self.weights,
            )
            self.tt[key] = (_TT_EXACT, val)
            return val

        my_moves = _ordered_moves(my_pos, opp_pos, blocked)
        opp_moves = _ordered_moves(opp_pos, my_pos, blocked)

        if not my_moves and not opp_moves:
            return 0.0
        if not my_moves:
            return -100_000.0 + ply * 100.0
        if not opp_moves:
            return 100_000.0 - ply * 100.0

        best = float("-inf")
        for m in my_moves:
            worst = float("inf")
            for o in opp_moves:
                if m == o:
                    n_my, n_opp = my_pos, opp_pos
                    n_blocked = blocked | (1 << m)
                    next_collected = collected_bomb
                else:
                    n_my, n_opp = m, o
                    n_blocked = blocked | (1 << my_pos) | (1 << opp_pos)
                    next_collected = collected_bomb or (self.pickup_idx is not None and m == self.pickup_idx)

                val = self.search_two_player(
                    n_my, n_opp, n_blocked, ply + 1, depth_left - 1, alpha, beta, next_collected
                )
                if val < worst:
                    worst = val
                if worst <= alpha:
                    break
            if worst > best:
                best = worst
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break

        if best <= orig_alpha:
            tt_flag = _TT_UPPER
        elif best >= beta:
            tt_flag = _TT_LOWER
        else:
            tt_flag = _TT_EXACT
        self.tt[key] = (tt_flag, best)
        return best

    def search_single_agent(
        self,
        my_pos: int,
        blocked: int,
        ply: int,
        depth_left: int,
        collected_bomb: bool = False,
    ) -> float:
        self.nodes += 1
        self._check_time()

        if self.pickup_idx is not None and my_pos == self.pickup_idx:
            collected_bomb = True

        if self.bomb_det_ply is not None and ply == self.bomb_det_ply:
            if self.bomb_zone_mask & (1 << my_pos):
                return -80_000.0 + ply * 100.0

        key = (my_pos, None, blocked, depth_left, collected_bomb)
        cached = self.tt.get(key)
        if cached is not None:
            return cached[1]

        if depth_left <= 0:
            if not (_NEIGHBOR_MASKS[my_pos] & ~blocked):
                return -100_000.0 + ply * 100.0
            val = _evaluate_leaf(
                my_pos,
                None,
                blocked,
                threat_weights=self.threat_weights,
                bomb_danger=self.bomb_danger,
                pickup_idx=self.pickup_idx,
                collected_bomb=collected_bomb,
                weights=self.weights,
            )
            self.tt[key] = (_TT_EXACT, val)
            return val

        my_moves = _ordered_moves(my_pos, None, blocked)
        if not my_moves:
            return -100_000.0 + ply * 100.0

        best = float("-inf")
        next_blocked = blocked | (1 << my_pos)
        for m in my_moves:
            m_deg = (_NEIGHBOR_MASKS[m] & ~next_blocked).bit_count()
            step_penalty = 12.0 * self.threat_weights[m]
            if m_deg <= 1:
                step_penalty += self.weights.w_one_exit_penalty
            if _BORDER_MASK & (1 << m):
                step_penalty += 0.5 * self.weights.w_edge_penalty
            next_collected = collected_bomb or (self.pickup_idx is not None and m == self.pickup_idx)
            val = self.search_single_agent(m, next_blocked, ply + 1, depth_left - 1, next_collected) - step_penalty
            if val > best:
                best = val

        self.tt[key] = (_TT_EXACT, best)
        return best


def choose_search_move(
    world: WorldModel,
    *,
    weights: StrategyWeights | None = None,
    max_depth: int = 3,
    time_budget_ms: float | None = 150.0,
) -> SearchResult:
    """Choose the best move using iterative-deepening Alpha-Beta / lookahead search."""
    t0 = time.perf_counter()
    resolved_weights = weights if weights is not None else StrategyWeights()
    legal = world.legal_moves()
    if not legal:
        return SearchResult(direction=None, score=-100_000.0, depth_reached=0, nodes=0, elapsed_ms=0.0)

    my_pos = _coord_to_idx(world.pos)
    opp_coord = estimated_opp_pos(world)
    opp_pos = _coord_to_idx(opp_coord) if opp_coord is not None else None

    blocked = 0
    for c in world.obstacles:
        blocked |= 1 << _coord_to_idx(c)
    for c in world.trails:
        blocked |= 1 << _coord_to_idx(c)
    if world.placed is not None:
        blocked |= 1 << _coord_to_idx(world.placed.pos)

    threat_dict = build_threat_map(world, horizon=2)
    threat_list = [0.0] * _N
    for coord, val in threat_dict.items():
        threat_list[_coord_to_idx(coord)] = val
    threat_weights = tuple(threat_list)

    bomb_dict = active_bomb_danger(world)
    bomb_list = [0.0] * _N
    for coord, val in bomb_dict.items():
        bomb_list[_coord_to_idx(coord)] = val
    bomb_danger = tuple(bomb_list)

    bomb_det_ply: int | None = None
    bomb_zone_mask = 0
    if world.placed is not None:
        placed = world.placed
        if placed.cd is not None:
            bomb_det_ply = min(placed.cd, max(1, (placed.pt + placed.cd) - world.turn + 1))
        else:
            bomb_det_ply = max(1, (placed.pt + 2) - world.turn + 1)
        for zc in blast_zone(placed.pos, world.size):
            bomb_zone_mask |= 1 << _coord_to_idx(zc)

    pickup_idx = _coord_to_idx(CENTRE) if (world.pickup and not world.has_bomb) else None

    deadline_s = (t0 + time_budget_ms / 1000.0) if time_budget_ms is not None else None
    searcher = _Searcher(
        threat_weights,
        bomb_danger,
        bomb_det_ply,
        bomb_zone_mask,
        pickup_idx,
        resolved_weights,
        deadline_s,
    )

    best_dir: Direction = legal[0]
    best_score = float("-inf")
    depth_reached = 0

    root_dir_map = _DIR_TO_IDX[my_pos]
    root_moves: list[tuple[Direction, int]] = [
        (d, root_dir_map[d]) for d in legal if d in root_dir_map
    ]
    # Order root moves by centrality & local exits.
    next_b = blocked | (1 << my_pos)
    other_bit = (1 << opp_pos) if opp_pos is not None else 0
    root_moves.sort(
        key=lambda item: (
            (_NEIGHBOR_MASKS[item[1]] & ~next_b & ~other_bit).bit_count(),
            _CENTRALITY[item[1]],
        ),
        reverse=True,
    )

    try:
        for depth in range(1, max(1, max_depth) + 1):
            cur_best_dir = root_moves[0][0]
            cur_best_score = float("-inf")
            alpha = float("-inf")
            beta = float("inf")

            if opp_pos is not None:
                opp_moves = _ordered_moves(opp_pos, my_pos, blocked)
                if not opp_moves:
                    # Opponent is already trapped; any legal move wins.
                    cur_best_dir = root_moves[0][0]
                    cur_best_score = 100_000.0
                else:
                    for d, m in root_moves:
                        if bomb_danger[m] >= 0.99:
                            worst = -80_000.0
                        else:
                            worst = float("inf")
                            for o in opp_moves:
                                if m == o:
                                    n_my, n_opp = my_pos, opp_pos
                                    n_blocked = blocked | (1 << m)
                                    root_collected = False
                                else:
                                    n_my, n_opp = m, o
                                    n_blocked = blocked | (1 << my_pos) | (1 << opp_pos)
                                    root_collected = pickup_idx is not None and m == pickup_idx
                                val = searcher.search_two_player(
                                    n_my, n_opp, n_blocked, 1, depth - 1, alpha, beta, root_collected
                                )
                                if val < worst:
                                    worst = val
                                if worst <= alpha:
                                    break
                            m_deg = (_NEIGHBOR_MASKS[m] & ~next_b & ~other_bit).bit_count()
                            if m_deg <= 1:
                                worst -= resolved_weights.w_one_exit_penalty
                            elif root_collected and m_deg >= 3:
                                worst += 14.0
                            if world.prev_pos is None and (_NEIGHBOR_MASKS[opp_pos] & (1 << m)):
                                # After a simultaneous collision stall, avoid another contested 50/50 square if possible.
                                worst -= 16.0
                            worst -= 40.0 * bomb_danger[m]
                        if worst > cur_best_score:
                            cur_best_score = worst
                            cur_best_dir = d
                        if cur_best_score > alpha:
                            alpha = cur_best_score
            else:
                for d, m in root_moves:
                    if bomb_danger[m] >= 0.99:
                        val = -80_000.0
                    else:
                        m_deg = (_NEIGHBOR_MASKS[m] & ~next_b).bit_count()
                        step_penalty = 12.0 * threat_weights[m] + 40.0 * bomb_danger[m]
                        if m_deg <= 1:
                            step_penalty += resolved_weights.w_one_exit_penalty
                        if _BORDER_MASK & (1 << m):
                            step_penalty += 0.5 * resolved_weights.w_edge_penalty
                        root_collected = pickup_idx is not None and m == pickup_idx
                        val = searcher.search_single_agent(m, next_b, 1, depth - 1, root_collected) - step_penalty
                        if root_collected and m_deg >= 3:
                            val += 14.0
                    if val > cur_best_score:
                        cur_best_score = val
                        cur_best_dir = d

            best_dir = cur_best_dir
            best_score = cur_best_score
            depth_reached = depth
            # Re-order root moves so best move is searched first at next depth.
            root_moves.sort(key=lambda item: 0 if item[0] == best_dir else 1)
    except _SearchTimeout:
        pass

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SearchResult(
        direction=best_dir,
        score=best_score,
        depth_reached=depth_reached,
        nodes=searcher.nodes,
        elapsed_ms=elapsed_ms,
    )
