"""Flood-fill reachability, bottleneck detection, and Voronoi territory analysis."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from client import CENTRE, DIR_DELTAS, Coord

from .world import WorldModel

_DELTAS = tuple(DIR_DELTAS.values())


@dataclass(frozen=True, slots=True)
class TerritoryMetrics:
    """Reachability and survival metrics for a candidate destination square."""

    dest: Coord
    degree: int
    avg_next_degree: float
    reachable_count: int
    known_safe_count: int
    uncertain_count: int
    opp_overlap_count: int
    narrow_cell_count: int
    pocket_loss_ratio: float
    voronoi_diff: int
    centrality: int


def _bfs_reachable(
    world: WorldModel,
    start: Coord,
    extra_blocked: frozenset[Coord],
) -> set[Coord]:
    """Return all coordinates reachable from `start` via 8-way BFS."""
    visited: set[Coord] = {start}
    queue: deque[Coord] = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in _DELTAS:
            nxt = (r + dr, c + dc)
            if nxt in visited or nxt in extra_blocked or world.is_blocked(nxt, include_opp=True):
                continue
            visited.add(nxt)
            queue.append(nxt)
    return visited


def _voronoi_advantage(
    world: WorldModel,
    my_pos: Coord,
    opp_pos: Coord,
    extra_blocked: frozenset[Coord],
) -> int:
    """Compute 8-way BFS Voronoi territory difference (`mine - yours`)."""
    dist_me: dict[Coord, int] = {my_pos: 0}
    q_me: deque[Coord] = deque([my_pos])
    while q_me:
        r, c = q_me.popleft()
        d = dist_me[(r, c)] + 1
        for dr, dc in _DELTAS:
            nxt = (r + dr, c + dc)
            if nxt in dist_me or nxt in extra_blocked or world.is_blocked(nxt, include_opp=False):
                continue
            if nxt == opp_pos:
                continue
            dist_me[nxt] = d
            q_me.append(nxt)

    dist_opp: dict[Coord, int] = {opp_pos: 0}
    q_opp: deque[Coord] = deque([opp_pos])
    while q_opp:
        r, c = q_opp.popleft()
        d = dist_opp[(r, c)] + 1
        for dr, dc in _DELTAS:
            nxt = (r + dr, c + dc)
            if nxt in dist_opp or nxt in extra_blocked or world.is_blocked(nxt, include_opp=False):
                continue
            if nxt == my_pos:
                continue
            dist_opp[nxt] = d
            q_opp.append(nxt)

    mine = 0
    theirs = 0
    all_cells = set(dist_me) | set(dist_opp)
    for cell in all_cells:
        dm = dist_me.get(cell, 999)
        do = dist_opp.get(cell, 999)
        if dm < do:
            mine += 1
        elif do < dm:
            theirs += 1
    return mine - theirs


def compute_base_reachable(world: WorldModel) -> int:
    """Return total reachable cells from the current position."""
    return len(_bfs_reachable(world, world.pos, frozenset()))


def analyze_territory(
    world: WorldModel,
    dest: Coord,
    *,
    base_reachable: int | None = None,
) -> TerritoryMetrics:
    """Analyze survival, mobility, bottlenecks, and territory from `dest`."""
    # Moving from world.pos to dest leaves a permanent trail on world.pos.
    extra_blocked = frozenset({world.pos})

    next_neighbors = world.neighbors(dest, extra_blocked=extra_blocked)
    degree = len(next_neighbors)

    if degree > 0:
        next_deg_sum = 0
        dest_blocked = frozenset({world.pos, dest})
        for n in next_neighbors:
            next_deg_sum += len(world.neighbors(n, extra_blocked=dest_blocked))
        avg_next_degree = next_deg_sum / degree
    else:
        avg_next_degree = 0.0

    reachable = _bfs_reachable(world, dest, extra_blocked)
    reachable_count = len(reachable)

    known_safe_count = 0
    uncertain_count = 0
    opp_overlap_count = 0
    narrow_cell_count = 0

    for cell in reachable:
        if cell in world.opp_reachable:
            opp_overlap_count += 1
        if world.is_seen(cell) and world.staleness(cell) <= 4 and cell not in world.opp_reachable:
            known_safe_count += 1
        else:
            uncertain_count += 1

        if len(world.neighbors(cell, extra_blocked=extra_blocked)) <= 2:
            narrow_cell_count += 1

    if base_reachable is None:
        base_reachable = compute_base_reachable(world)
    max_possible = max(1, base_reachable - 1)
    pocket_loss_ratio = max(0.0, (max_possible - reachable_count) / max_possible)

    opp_ref = world.opp if world.opp is not None else (
        world.opp_last_seen if (world.turn - world.opp_last_seen_turn) <= 3 else None
    )
    voronoi_diff = (
        _voronoi_advantage(world, dest, opp_ref, extra_blocked)
        if opp_ref is not None
        else 0
    )

    cr, cc = CENTRE
    centrality = 4 - max(abs(dest[0] - cr), abs(dest[1] - cc))

    return TerritoryMetrics(
        dest=dest,
        degree=degree,
        avg_next_degree=avg_next_degree,
        reachable_count=reachable_count,
        known_safe_count=known_safe_count,
        uncertain_count=uncertain_count,
        opp_overlap_count=opp_overlap_count,
        narrow_cell_count=narrow_cell_count,
        pocket_loss_ratio=pocket_loss_ratio,
        voronoi_diff=voronoi_diff,
        centrality=centrality,
    )
