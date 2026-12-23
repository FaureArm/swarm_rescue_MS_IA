from dataclasses import dataclass, field, replace

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from ....common.config import (
    ROOM_CELL_PX as CELL_PX,
    ROOM_CROSSING_PX as CROSSING_PX,
    ROOM_FRONTIER_VIEW_MARGIN_PX as FRONTIER_VIEW_MARGIN_PX,
    ROOM_FRONTIER_VIEW_RADIUS_PX as FRONTIER_VIEW_RADIUS_PX,
    ROOM_MIN_EXIT_CELLS as MIN_EXIT_CELLS,
    ROOM_MIN_WALL_CELLS as MIN_WALL_CELLS,
    ROOM_MIN_WALL_RUN_CELLS,
    ROOM_ROW_SPACING_CELLS as ROW_SPACING_CELLS,
)
from ....common.data_types import WorldView
from ....navigation.global_planner.traversability import build_traversable_mask
from .explorationPolicy import ExplorationPolicy

NO_GOALS = np.empty((0, 2), dtype=float)


@dataclass(frozen=True)
class Door:
    centre: np.ndarray
    outward: tuple[int, int]


@dataclass
class Room:
    entry: np.ndarray
    incoming: Door | None = None
    centre: np.ndarray | None = None
    exits: list[Door] = field(default_factory=list)
    survey_row: int | None = None
    row_step: int = 1
    direction: int = 1
    tried: set[tuple[int, int]] = field(default_factory=set)


def _runs(indices):
    """Split sorted indices into contiguous runs."""
    if not len(indices):
        return []
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)


class _RoomMap:
    """A temporary room analysis view of the shared occupancy grid."""

    def __init__(self, world, clearance_px):
        grid = world.grid
        self.origin = np.array([grid.width // 2, grid.height // 2])
        self.traversable = build_traversable_mask(grid, clearance_px=clearance_px)

        states = grid.classify_cells()
        width, height = (length // CELL_PX for length in states.shape)
        shape = (width, CELL_PX, height, CELL_PX)
        tile_slice = np.s_[:width * CELL_PX, :height * CELL_PX]
        tiles = states[tile_slice].reshape(shape)

        self.wall = (tiles == grid.OCCUPIED).any(axis=(1, 3))
        self.free = ~self.wall & (tiles == grid.FREE).any(axis=(1, 3))

        safe_tiles = self.traversable[tile_slice].reshape(shape)
        self.survey_cells = np.argwhere(self.free & safe_tiles.any(axis=(1, 3)))

    def cell(self, point):
        return (np.rint(point).astype(int) + self.origin) // CELL_PX

    def centre(self, cell):
        return np.asarray(cell) * CELL_PX + CELL_PX // 2 - self.origin

    def safe_point(self, point):
        """Snap to a traversable pixel near the requested point."""
        index = np.rint(point).astype(int) + self.origin
        lower = np.maximum(0, index - CELL_PX // 2)
        upper = np.minimum(self.traversable.shape, index + CELL_PX // 2 + 1)
        if np.any(lower >= upper):
            return None

        pixels = np.argwhere(
            self.traversable[lower[0]:upper[0], lower[1]:upper[1]]
        )
        if not len(pixels):
            return None

        points = pixels + lower - self.origin
        nearest = np.argmin(np.linalg.norm(points - point, axis=1))
        return points[nearest].astype(float)

    def frontier_viewpoints(self, candidates, position):
        """Find reachable observation points inside the known free space."""
        regions, _ = label(self.traversable)
        start = np.rint(position).astype(int) + self.origin
        if np.any(start < 0) or np.any(start >= regions.shape):
            return
        start_region = regions[tuple(start)]
        if start_region == 0:
            return

        # Keep a buffer from both obstacles and the edge of mapped free space.
        comfortable = distance_transform_edt(self.traversable) >= FRONTIER_VIEW_MARGIN_PX
        eligible = (regions == start_region) & comfortable
        for candidate in candidates:
            index = np.rint(candidate).astype(int) + self.origin
            lower = np.maximum(0, index - FRONTIER_VIEW_RADIUS_PX)
            upper = np.minimum(eligible.shape, index + FRONTIER_VIEW_RADIUS_PX + 1)
            pixels = np.argwhere(eligible[lower[0]:upper[0], lower[1]:upper[1]])
            if not len(pixels):
                continue

            points = pixels + lower - self.origin
            distances = np.linalg.norm(points - candidate, axis=1)
            nearest = np.argmin(distances)
            if distances[nearest] <= FRONTIER_VIEW_RADIUS_PX:
                yield points[nearest].astype(float)

    def _wall_lines(self, wall):
        candidates = []
        for index in np.flatnonzero(wall.any(axis=1)):
            strip = wall[max(0, index - 1):index + 2].any(axis=0)
            hits = np.flatnonzero(strip)
            if len(hits) >= MIN_WALL_CELLS and any(
                len(run) >= ROOM_MIN_WALL_RUN_CELLS for run in _runs(hits)
            ):
                candidates.append(index)

        return [
            int(max(run, key=lambda index: wall[index].sum()))
            for run in _runs(np.asarray(candidates, dtype=int))
        ]

    def limits(self, room, position):
        entry = self.cell(room.entry)
        current = self.cell(position)
        limits = []

        for axis, wall in enumerate((self.wall, self.wall.T)):
            lines = self._wall_lines(wall)
            lower = max(
                (line for line in lines if line < min(entry[axis], current[axis])),
                default=None,
            )
            upper = min(
                (line for line in lines if line > max(entry[axis], current[axis])),
                default=None,
            )

            if room.incoming is not None:
                normal = room.incoming.outward[axis]
                boundary = int(self.cell(room.incoming.centre)[axis])
                if normal > 0:
                    lower = boundary
                elif normal < 0:
                    upper = boundary

            limits.append((lower, upper))

        return limits

    def perimeter(self, limits):
        doors = []
        incomplete = False
        axes = ((self.wall, self.free), (self.wall.T, self.free.T))

        for axis, (wall, free) in enumerate(axes):
            first, last = limits[1 - axis]
            along = np.arange(first + 2, last - 1)

            for boundary, sign in zip(limits[axis], (-1, 1)):
                if boundary < 2 or boundary + 2 >= wall.shape[0]:
                    incomplete = True
                    continue

                occupied = wall[boundary - 1:boundary + 2, :][:, along].any(axis=0)
                free_across = free[[boundary - 2, boundary, boundary + 2], :]
                opening = ~occupied & free_across[:, along].all(axis=0)
                incomplete |= bool((~occupied & ~opening).any())

                for run in _runs(along[opening]):
                    if len(run) < MIN_EXIT_CELLS:
                        continue
                    cell = [0.0, 0.0]
                    cell[axis] = boundary
                    cell[1 - axis] = (run[0] + run[-1]) / 2
                    outward = (sign, 0) if axis == 0 else (0, sign)
                    doors.append(Door(self.centre(cell), outward))

        return doors, incomplete


class RoomExplorer:
    def __init__(
        self,
        *,
        arrival_px: float,
        clearance_px: float,
        frontier_fallback: ExplorationPolicy,
    ):
        self._frontier_fallback = frontier_fallback
        self._fallback_revision: int | None = None
        self._tried_frontier_goals: set[tuple[float, float]] = set()
        self._arrival_px = arrival_px
        self._clearance_px = clearance_px
        self._rooms: list[Room] = []
        self._pending: tuple[str, np.ndarray] | None = None
        self._door: Door | None = None
        self._wait_revision: int | None = None
        self._done = False

    def candidates(self, world: WorldView, drone_position: np.ndarray) -> np.ndarray:
        if self._done or self._wait_revision == world.frontier_revision:
            return NO_GOALS

        position = np.asarray(drone_position, dtype=float)
        if not self._rooms:
            self._rooms.append(Room(position.copy()))

        room_map = _RoomMap(world, self._clearance_px)

        if self._pending is not None:
            action, goal = self._pending
            self._pending = None
            arrived = np.linalg.norm(position - goal) < self._arrival_px
            next_goal = self._after_goal(
                action, goal, arrived, position, room_map, world.frontier_revision,
            )
            if next_goal is not None:
                return next_goal

        room = self._rooms[-1]
        if room.centre is None:
            limits = room_map.limits(room, position)
            bounded = all(side is not None for pair in limits for side in pair)
            doors, incomplete = room_map.perimeter(limits) if bounded else ([], True)

            if incomplete:
                request = self._survey(room, room_map, limits, position)
                if request is not None:
                    return request
            if not bounded:
                self._wait_revision = world.frontier_revision
                return NO_GOALS

            lower = room_map.centre([pair[0] for pair in limits])
            upper = room_map.centre([pair[1] for pair in limits])
            room.centre = (lower + upper) / 2
            room.exits = [
                door for door in doors
                if room.incoming is None
                or np.linalg.norm(door.centre - room.incoming.centre) > CELL_PX
            ]

            goal = room_map.safe_point(room.centre)
            if goal is not None:
                return self._request("centre", goal)

        while room.exits:
            door = room.exits.pop(0)
            goal = room_map.safe_point(door.centre)
            if goal is not None:
                self._door = door
                return self._request("door", goal)

        if len(self._rooms) > 1:
            parent = self._rooms[-2]
            action = "return"
            goal = room_map.safe_point(parent.centre)
            if goal is None:
                goal = room_map.safe_point(parent.entry)
        else:
            # The cached frontiers can be older than the most recent observation.
            latest_world = replace(world, frontiers=world.grid.frontier_mask())
            frontier_goals = self._frontier_fallback.candidates(latest_world, position)
            if len(frontier_goals):
                if self._fallback_revision != world.frontier_revision:
                    self._fallback_revision = world.frontier_revision
                    self._tried_frontier_goals.clear()

                ordered = sorted(
                    frontier_goals, key=lambda point: np.linalg.norm(point - position),
                )
                for goal in room_map.frontier_viewpoints(ordered, position):
                    if np.linalg.norm(goal - position) < self._arrival_px:
                        continue

                    key = tuple(goal)
                    if key in self._tried_frontier_goals:
                        continue

                    self._tried_frontier_goals.add(key)
                    return goal.reshape(1, 2)

                # Try again after the mapper has refreshed its frontiers.
                self._wait_revision = world.frontier_revision
                return NO_GOALS

            action = "home"
            goal = room_map.safe_point(room.entry)

        if goal is None:
            self._wait_revision = world.frontier_revision
            return NO_GOALS
        return self._request(action, goal)

    def _request(self, action, goal):
        self._pending = action, goal
        return goal.reshape(1, 2)

    def _after_goal(self, action, goal, arrived, position, room_map, revision):
        if action == "shift" and arrived:
            room = self._rooms[-1]
            goal_row = int(room_map.cell(goal)[1])
            if goal_row != room.survey_row:
                room.row_step = 1 if goal_row > room.survey_row else -1
                room.survey_row = goal_row
                room.direction *= -1

        if action == "door":
            door = self._door
            if arrived:
                crossing = door.centre + CROSSING_PX * np.asarray(door.outward)
                goal = room_map.safe_point(crossing)
                if goal is not None:
                    return self._request("cross", goal)
            self._door = None

        if action == "cross":
            door, self._door = self._door, None
            if arrived and np.dot(position - door.centre, door.outward) > 0:
                self._rooms.append(Room(position.copy(), incoming=door))

        if action in ("return", "home"):
            if not arrived:
                self._wait_revision = revision
                return NO_GOALS
            if action == "home":
                self._done = True
                return NO_GOALS
            self._rooms.pop()

        return None

    def _survey(self, room, room_map, limits, position):
        origin_row = int(room_map.cell(room.entry)[1])
        if room.survey_row is None:
            room.survey_row = origin_row

        cells = [
            tuple(cell) for cell in room_map.survey_cells
            if tuple(cell) not in room.tried
            and all(
                (lower is None or lower < index) and (upper is None or index < upper)
                for index, (lower, upper) in zip(cell, limits)
            )
        ]

        current_x = room_map.cell(position)[0]
        sweep = [
            cell for cell in cells
            if cell[1] == room.survey_row
            and room.direction * (cell[0] - current_x) > 0
        ]
        sweep.sort(key=lambda cell: room.direction * cell[0], reverse=True)

        rows = [room.survey_row + room.row_step * ROW_SPACING_CELLS]
        if room.row_step > 0:
            rows.append(origin_row - ROW_SPACING_CELLS)

        nearest_x_first = sorted(cells, key=lambda cell: abs(cell[0] - current_x))
        shifts = [cell for row in rows for cell in nearest_x_first if cell[1] == row]

        for action, ordered in (("sweep", sweep), ("shift", shifts)):
            for cell in ordered:
                goal = room_map.safe_point(room_map.centre(cell))
                if goal is not None and np.linalg.norm(goal - position) >= self._arrival_px:
                    room.tried.add(cell)
                    return self._request(action, goal)

        return None
