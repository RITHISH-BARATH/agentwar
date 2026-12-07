"""Intelligent offensive and defensive bomb evaluation for Isolation Arena."""

from __future__ import annotations

from dataclasses import dataclass

from client import BOARD_SIZE, BOMB_COUNTDOWNS, DIR_DELTAS, BombCountdown, Coord

from .world import WorldModel

_DELTAS = tuple(DIR_DELTAS.values())


@dataclass(frozen=True, slots=True)
class BombDecision:
    """Result of evaluating whether to place a bomb this turn."""

    countdown: BombCountdown | None
    score: float
    reason: str


def blast_zone(center: Coord, size: int = BOARD_SIZE) -> set[Coord]:
    """Return all in-bounds coordinates inside the 3x3 blast centered at `center`."""
    cr, cc = center
    zone: set[Coord] = set()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            r, c = cr + dr, cc + dc
            if 0 <= r < size and 0 <= c < size:
                zone.add((r, c))
    return zone


def active_bomb_danger(world: WorldModel) -> dict[Coord, float]:
    """Return per-square danger penalties for an active placed bomb on the board.

    - If `placed.cd` is known (our bomb), `turns_left` is bounded conservatively.
    - If `placed.cd` is None (opponent bomb), earliest detonation is `pt + 2`.
    """
    if world.placed is None:
        return {}

    placed = world.placed
    if placed.cd is not None:
        # Per Figure 9: bomb placed on pt with cd explodes after movement on turn (pt + cd).
        turns_left = min(placed.cd, max(1, (placed.pt + placed.cd) - world.turn + 1))
    else:
        # Opponent bomb: earliest possible cd is 2 -> explodes after movement on turn (pt + 2).
        turns_left = max(1, (placed.pt + 2) - world.turn + 1)

    zone = blast_zone(placed.pos, world.size)
    # Urgent danger when detonation can happen after this turn's move (turns_left == 1).
    weight = 1.0 if turns_left <= 1 else (0.5 / turns_left)
    return {coord: weight for coord in zone}


def _can_survive_and_escape(
    world: WorldModel,
    start_pos: Coord,
    bomb_pos: Coord,
    turns_left: int,
    *,
    trails_override: set[Coord] | None = None,
) -> tuple[bool, Coord | None, set[Coord]]:
    """Check if an agent at `start_pos` can make `turns_left` legal moves and end outside `blast_zone(bomb_pos)`.

    Returns `(can_escape, escape_pos, trails_created_during_escape)`.
    """
    zone = blast_zone(bomb_pos, world.size)
    base_trails = trails_override if trails_override is not None else world.trails

    def dfs(pos: Coord, depth: int, temp_trails: set[Coord]) -> tuple[Coord, set[Coord]] | None:
        if depth == 0:
            if pos in zone:
                return None
            # Verify at least 1 legal exit remains after escaping the blast (trails inside zone will be cleared).
            pr, pc = pos
            for dr, dc in _DELTAS:
                nx = (pr + dr, pc + dc)
                if (
                    world.in_bounds(nx[0], nx[1])
                    and nx not in world.obstacles
                    and nx not in (base_trails - zone)
                    and nx not in (temp_trails - zone)
                    and nx != bomb_pos
                    and (world.opp is None or nx != world.opp)
                ):
                    return pos, set(temp_trails)
            return None

        r, c = pos
        # Order neighbors away from bomb center first for fast pruning.
        candidates: list[Coord] = []
        for dr, dc in _DELTAS:
            nxt = (r + dr, c + dc)
            if not world.in_bounds(nxt[0], nxt[1]):
                continue
            if nxt in world.obstacles or nxt in base_trails or nxt in temp_trails:
                continue
            if nxt == bomb_pos:
                continue
            if world.opp is not None and nxt == world.opp:
                continue
            candidates.append(nxt)

        candidates.sort(
            key=lambda p: (
                0 if p not in zone else 1,
                -(abs(p[0] - bomb_pos[0]) + abs(p[1] - bomb_pos[1])),
            )
        )

        for nxt in candidates:
            # On ply 1, never rely on a square where a nearby opponent can step/collide
            # during the placement turn and trap us inside our own blast zone.
            if depth == turns_left and world.opp is not None:
                if max(abs(nxt[0] - world.opp[0]), abs(nxt[1] - world.opp[1])) <= 1:
                    continue
            temp_trails.add(pos)
            escaped = dfs(nxt, depth - 1, temp_trails)
            temp_trails.remove(pos)
            if escaped is not None:
                return escaped
        return None

    res = dfs(start_pos, turns_left, set())
    if res is None:
        return False, None, set()
    return True, res[0], res[1]


def _count_post_blast_reachable(
    world: WorldModel,
    start_pos: Coord,
    bomb_pos: Coord,
    *,
    extra_trails: set[Coord] | None = None,
) -> int:
    """Estimate reachable territory from `start_pos` after `bomb_pos` clears trails in its 3x3 blast."""
    zone = blast_zone(bomb_pos, world.size)
    effective_trails = (world.trails | (extra_trails or set())) - zone
    visited: set[Coord] = {start_pos}
    stack: list[Coord] = [start_pos]
    while stack:
        r, c = stack.pop()
        for dr, dc in _DELTAS:
            nxt = (r + dr, c + dc)
            if not world.in_bounds(nxt[0], nxt[1]):
                continue
            if nxt in visited or nxt in world.obstacles or nxt in effective_trails:
                continue
            if world.opp is not None and nxt == world.opp:
                continue
            visited.add(nxt)
            stack.append(nxt)
    return len(visited)


def _opp_escape_count(
    world: WorldModel,
    opp_pos: Coord,
    bomb_pos: Coord,
    turns_left: int,
) -> int:
    """Count distinct safe squares outside `blast_zone(bomb_pos)` the opponent can reach in `turns_left` moves."""
    zone = blast_zone(bomb_pos, world.size)
    safe_endpoints: set[Coord] = set()

    def dfs(pos: Coord, depth: int, temp_trails: set[Coord]) -> None:
        if depth == 0:
            if pos not in zone:
                safe_endpoints.add(pos)
            return
        r, c = pos
        for dr, dc in _DELTAS:
            nxt = (r + dr, c + dc)
            if not world.in_bounds(nxt[0], nxt[1]):
                continue
            if nxt in world.obstacles or nxt in world.trails or nxt in temp_trails:
                continue
            if nxt == bomb_pos or nxt == world.pos:
                continue
            temp_trails.add(pos)
            dfs(nxt, depth - 1, temp_trails)
            temp_trails.remove(pos)

    dfs(opp_pos, turns_left, set())
    return len(safe_endpoints)


def evaluate_bomb_options(
    world: WorldModel,
    *,
    best_move_score: float,
    current_reachable: int | None = None,
) -> BombDecision:
    """Evaluate placing a bomb (`cd` in 2..5) vs making the best normal move."""
    if not world.has_bomb or world.placed is not None:
        return BombDecision(countdown=None, score=best_move_score, reason="no_bomb_available")

    bomb_pos = world.pos
    zone = blast_zone(bomb_pos, world.size)
    cleared_trails = len(world.trails & zone)
    legal_count = len(world.legal_moves())

    opp_ref: Coord | None = world.opp
    if opp_ref is None and len(world.opp_reachable) == 1:
        opp_ref = next(iter(world.opp_reachable))

    opp_threat_near = (
        opp_ref is not None
        and max(abs(opp_ref[0] - bomb_pos[0]), abs(opp_ref[1] - bomb_pos[1])) <= 2
    )

    if current_reachable is None:
        current_reachable = _count_post_blast_reachable(world, bomb_pos, (-99, -99))

    is_trapped = (
        legal_count <= 1
        or current_reachable <= 10
        or (legal_count == 2 and current_reachable <= 14)
    )
    defensive_candidate = is_trapped and cleared_trails >= 1

    # Fast exit: neither a killable opponent nor a trapped defensive breakout exists.
    if not opp_threat_near and not defensive_candidate:
        return BombDecision(countdown=None, score=best_move_score, reason="no_tactical_or_defensive_need")

    best_cd: BombCountdown | None = None
    best_score = best_move_score
    best_reason = "normal_move_better"

    for cd in BOMB_COUNTDOWNS:
        can_escape, escape_pos, escape_trails = _can_survive_and_escape(
            world, bomb_pos, bomb_pos, cd
        )
        if not can_escape or escape_pos is None:
            continue

        post_blast_area = _count_post_blast_reachable(
            world, escape_pos, bomb_pos, extra_trails=escape_trails
        )
        if post_blast_area <= 2:
            continue

        tactical_bonus = 0.0
        reason_parts: list[str] = []

        # Choice B: Defensive breakout when trapped / low-mobility and clearing trails reopens space.
        area_gain = post_blast_area - current_reachable
        min_gain = 3 if (legal_count <= 1 and current_reachable <= 4) else 5
        if defensive_candidate and area_gain >= min_gain:
            tactical_bonus += 90.0 + 6.0 * area_gain
            reason_parts.append(f"defensive_breakout_gain={area_gain}")

        # Choice C: Offensive kill / genuine trap when opponent is inside 3x3 blast with <=2 escapes.
        if opp_threat_near and opp_ref is not None:
            opp_escapes = _opp_escape_count(world, opp_ref, bomb_pos, cd + 1)
            if opp_escapes == 0 and opp_ref in zone:
                tactical_bonus += 50_000.0
                reason_parts.append("forced_opp_elim")
            elif opp_ref in zone and opp_escapes <= 2 and post_blast_area >= 8:
                tactical_bonus += 250.0 + 50.0 * (3 - opp_escapes)
                reason_parts.append(f"kill_trap_escapes={opp_escapes}")

        if tactical_bonus <= 0.0:
            continue

        # Prefer shorter countdowns so opponent has less time to react/escape.
        candidate_score = best_move_score + tactical_bonus - (cd - 2) * 2.0
        if candidate_score > best_score:
            best_score = candidate_score
            best_cd = cd  # type: ignore[assignment]
            best_reason = ",".join(reason_parts) if reason_parts else "tactical"

    return BombDecision(countdown=best_cd, score=best_score, reason=best_reason)
