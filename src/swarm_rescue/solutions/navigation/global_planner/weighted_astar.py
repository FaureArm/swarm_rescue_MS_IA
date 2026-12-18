"""Weighted A* pathfinding for grid-based navigation."""

from heapq import heappop, heappush
from numba import njit
from math import isfinite, sqrt
from scipy.ndimage import label
from skimage.draw import line

import numpy as np

from ...common import config
from ...mapping.occupancyGrid import OccupancyGrid


_DIAGONAL_LENGTH = sqrt(2)
_MOVES = (
    (0, -1), (1, 0), (0, 1), (-1, 0),
    (-1, -1), (1, -1), (1, 1), (-1, 1),
)

@njit(inline="always")
def _octile_priority(
    x: int, y: int, goal_x: int, goal_y: int, heuristic_weight: float,
    cardinal_weight: int = 0, diagonal_weight: int = 0,
) -> float:
    """Combine the accumulated cost and weighted octile estimate."""
    dx, dy = abs(goal_x - x), abs(goal_y - y)
    diagonal_steps = min(dx, dy)
    cardinal_steps = max(dx, dy) - diagonal_steps
    return (
        cardinal_weight + heuristic_weight * cardinal_steps
        + _DIAGONAL_LENGTH * (diagonal_weight + heuristic_weight * diagonal_steps)
    )


@njit
def _find_path(
    costs: np.ndarray, start: tuple[int, int], goal: tuple[int, int],
    best_costs: np.ndarray, parents: np.ndarray, heuristic_weight: float,
) -> list[tuple[int, int]] | None:
    """Weighted A* implementation for grid-based navigation.
    Returns a list of grid coordinates from start to goal, or None if no path exists.
    """
    # var init
    width, height = costs.shape
    start_x, start_y = start
    goal_x, goal_y = goal
    start_id = start_x * height + start_y  # create ids based on coords
    goal_id = goal_x * height + goal_y

    best_costs.fill(np.inf)
    best_costs[start_id] = 0.0
    # Every other parent is written when its cell is queued in this search.
    parents[start_id] = -1

    # break priority ties by preferring larger g, then by insertion order
    order = 0
    start_priority = _octile_priority(start_x, start_y, goal_x, goal_y, heuristic_weight)
    queue = [(start_priority, 0.0, order, start_id, 0, 0)]

    # find a route
    while queue:
        _, negative_cost, _, cell_id, cardinal_weight, diagonal_weight = heappop(queue)
        if -negative_cost != best_costs[cell_id]:
            continue  # a cheaper entry for this cell was queued later

        # if goal reached, recover path from parents and return
        if cell_id == goal_id:
            path = []
            while cell_id != -1:
                # recover coords from id and append to path
                path.append(divmod(cell_id, height))
                cell_id = int(parents[cell_id])
            return path[::-1]

        # explore neighbors
        x, y = divmod(cell_id, height)
        for dx, dy in _MOVES:  # we explore up to 8 neighbors (4 cardinal, 4 diagonal)
            next_x, next_y = x + dx, y + dy
            if not (0 <= next_x < width and 0 <= next_y < height):
                continue

            weight = int(costs[next_x, next_y])
            # if blocked cells then cannot use
            if weight <= 0:
                continue
            is_diagonal = dx != 0 and dy != 0
            if is_diagonal and (costs[next_x, y] <= 0 or costs[x, next_y] <= 0):
                continue

            # keep the two weight totals separate so step order cannot affect rounding
            next_cardinal_weight = cardinal_weight
            next_diagonal_weight = diagonal_weight
            if is_diagonal:
                next_diagonal_weight += weight
            else:
                next_cardinal_weight += weight
            next_cost = next_cardinal_weight + _DIAGONAL_LENGTH * next_diagonal_weight

            next_id = next_x * height + next_y
            # assess if worth keeping or no
            if next_cost >= best_costs[next_id]:
                continue

            best_costs[next_id] = next_cost
            parents[next_id] = cell_id
            # we weight the octile estimate to give progress toward the goal more priority
            priority = _octile_priority(
                next_x, next_y, goal_x, goal_y, heuristic_weight,
                next_cardinal_weight, next_diagonal_weight,
            )
            # store the next cost and both weight totals for when the entry is popped
            order += 1
            heappush(queue, (
                priority, -next_cost, order, next_id,
                next_cardinal_weight, next_diagonal_weight,
            ))

    return None

class WeightedAStarPlanner:

    def __init__(self, heuristic_weight: float | None = None) -> None:
        if heuristic_weight is None:
            heuristic_weight = config.WEIGHTED_ASTAR_HEURISTIC_WEIGHT
        self._heuristic_weight = float(heuristic_weight)
        if not isfinite(self._heuristic_weight) or self._heuristic_weight < 1.0:
            raise ValueError("heuristic_weight must be finite and at least 1")
        self._best_costs = np.empty(0, dtype=np.float64)
        self._parents = np.empty(0, dtype=np.intp)

    def plan_path(
        self, grid: OccupancyGrid, start: np.ndarray, goal: np.ndarray,
        *, traversable: np.ndarray,
    ) -> np.ndarray | None:
        """Sim interface for planning a path from start to goal on the given occupancy grid."""
        start_x, start_y, start_valid = grid.world_to_grid(*start)
        goal_x, goal_y, goal_valid = grid.world_to_grid(*goal)
        if not (start_valid and goal_valid):
            return None

        start_cell = (int(start_x), int(start_y))
        goal_cell = (int(goal_x), int(goal_y))
        if traversable[start_cell] <= 0 or traversable[goal_cell] <= 0:
            return None
        if start_cell == goal_cell:
            return np.stack((start, goal))

        # check if a straight line path is possible first,
        # as this is much faster than A*
        xs, ys = line(*start_cell, *goal_cell)
        if (
            (traversable[xs[1:], ys[1:]] == 1).all()
            and (traversable[xs[1:], ys[:-1]] > 0).all()
            and (traversable[xs[:-1], ys[1:]] > 0).all()
        ):
            path = np.column_stack((xs, ys))
        else:
            # scipy's default 2D structure uses four-neighbour connectivity
            components, _ = label(traversable > 0)
            if components[start_cell] != components[goal_cell]:
                return None

            # Allocate search arrays only when the number of cells changes.
            if self._best_costs.size != traversable.size:
                self._best_costs = np.empty(traversable.size, dtype=np.float64)
                self._parents = np.empty(traversable.size, dtype=np.intp)

            path = _find_path(
                traversable, start_cell, goal_cell,
                self._best_costs, self._parents, self._heuristic_weight,
            )
        if path is None:
            return None

        origin = np.array([grid.width // 2, grid.height // 2])
        route = np.asarray(path, dtype=float) - origin
        route[0], route[-1] = start, goal
        return route
