"""World model and fog-of-war belief state for Isolation Arena."""

from __future__ import annotations

from dataclasses import dataclass, field

from client import (
    BOARD_SIZE,
    CENTRE,
    DIR_DELTAS,
    DIRECTIONS,
    Coord,
    Direction,
    PlacedBomb,
    StartInfo,
    TurnState,
)


@dataclass(slots=True)
class WorldModel:
    """Maintains 9x9 board knowledge, fog-of-war staleness, and opponent belief."""

    size: int = BOARD_SIZE
    you: str = "A"
    turn: int = 0
    pos: Coord = (0, 0)
    prev_pos: Coord | None = None
    opp: Coord | None = None
    opp_last_seen: Coord = (8, 8)
    opp_last_seen_turn: int = 0
    obstacles: frozenset[Coord] = field(default_factory=frozenset)
    trails: set[Coord] = field(default_factory=set)
    placed: PlacedBomb | None = None
    pickup: bool = False
    has_bomb: bool = False
    last_seen: list[list[int]] = field(default_factory=list)
    opp_reachable: set[Coord] = field(default_factory=set)

    @classmethod
    def from_start(cls, start: StartInfo) -> WorldModel:
        """Initialize the world model from `StartInfo`."""
        size = start.size
        last_seen = [[-1 for _ in range(size)] for _ in range(size)]
        model = cls(
            size=size,
            you=start.you,
            turn=0,
            pos=start.pos,
            prev_pos=None,
            opp=None,
            opp_last_seen=start.opp_start,
            opp_last_seen_turn=0,
            obstacles=frozenset(start.obstacles),
            trails=set(),
            placed=None,
            pickup=False,
            has_bomb=False,
            last_seen=last_seen,
            opp_reachable={start.opp_start},
        )
        model._mark_vision(start.pos, turn=0)
        return model

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.size and 0 <= c < self.size

    def in_vision(self, r: int, c: int, center: Coord | None = None) -> bool:
        cr, cc = center if center is not None else self.pos
        return abs(r - cr) <= 2 and abs(c - cc) <= 2

    def _mark_vision(self, center: Coord, turn: int) -> None:
        cr, cc = center
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                r, c = cr + dr, cc + dc
                if self.in_bounds(r, c):
                    self.last_seen[r][c] = turn

    def staleness(self, coord: Coord) -> int:
        """Return turns since `coord` was last observed (`turn + 1` if never seen)."""
        r, c = coord
        seen_t = self.last_seen[r][c]
        if seen_t < 0:
            return self.turn + 1
        return self.turn - seen_t

    def is_seen(self, coord: Coord) -> bool:
        """Return True if `coord` has been inside our 5x5 vision at least once."""
        r, c = coord
        return self.last_seen[r][c] >= 0

    def is_blocked(self, coord: Coord, *, include_opp: bool = True) -> bool:
        """Return True if `coord` is definitely impassable."""
        r, c = coord
        if not self.in_bounds(r, c):
            return True
        if coord in self.obstacles or coord in self.trails:
            return True
        if self.placed is not None and coord == self.placed.pos:
            return True
        if include_opp and self.opp is not None and coord == self.opp:
            return True
        return False

    def update_from_turn(self, state: TurnState) -> None:
        """Synchronize world memory and opponent belief from `TurnState`."""
        old_pos = self.pos
        self.prev_pos = old_pos if state.pos != old_pos else None
        self.turn = state.t
        self.pos = state.pos
        self.opp = state.opp
        self.pickup = state.pickup
        self.has_bomb = state.has_bomb
        self.placed = state.placed

        # Reconcile trails using BoardState (already reconciled in 5x5 vision).
        self.trails = set(state.board.trails)
        if self.prev_pos is not None:
            self.trails.add(self.prev_pos)
        if state.pickup:
            # Per official rules, bomb spawn at CENTRE clears any trail there.
            self.trails.discard(CENTRE)

        # Update last-seen timestamps for the current 5x5 vision window.
        self._mark_vision(state.pos, turn=state.t)

        # Update opponent belief set.
        if state.opp is not None:
            self.opp_last_seen = state.opp
            self.opp_last_seen_turn = state.t
            self.opp_reachable = {state.opp}
        else:
            # Propagate possible opponent positions by 1 step from previous belief.
            next_belief: set[Coord] = set()
            for r, c in self.opp_reachable:
                # Opponent could stay in place only if placing a bomb or colliding.
                if not self.is_blocked((r, c), include_opp=False) and not self.in_vision(r, c):
                    next_belief.add((r, c))
                for dr, dc in DIR_DELTAS.values():
                    nr, nc = r + dr, c + dc
                    cand = (nr, nc)
                    if (
                        self.in_bounds(nr, nc)
                        and cand != self.pos
                        and not self.is_blocked(cand, include_opp=False)
                        and not self.in_vision(nr, nc)
                    ):
                        next_belief.add(cand)
            if next_belief:
                self.opp_reachable = next_belief

    def simulate_move(self, direction: Direction, pos: Coord | None = None) -> Coord | None:
        """Return destination `(r, c)` if `direction` is legal, else `None`."""
        delta = DIR_DELTAS.get(direction)
        if delta is None:
            return None
        r, c = pos if pos is not None else self.pos
        dest = (r + delta[0], c + delta[1])
        if self.is_blocked(dest, include_opp=True):
            return None
        return dest

    def legal_moves(self, pos: Coord | None = None) -> list[Direction]:
        """Return all legal move directions from `pos` (defaults to `self.pos`)."""
        return [d for d in DIRECTIONS if self.simulate_move(d, pos=pos) is not None]

    def neighbors(self, pos: Coord, *, extra_blocked: frozenset[Coord] = frozenset()) -> list[Coord]:
        """Return passable 8-connected neighbor coordinates from `pos`."""
        r, c = pos
        out: list[Coord] = []
        for dr, dc in DIR_DELTAS.values():
            cand = (r + dr, c + dc)
            if cand in extra_blocked or self.is_blocked(cand, include_opp=True):
                continue
            out.append(cand)
        return out
