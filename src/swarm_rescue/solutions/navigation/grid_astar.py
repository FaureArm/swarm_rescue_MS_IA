"""Our own implementation of the A* pathfinding algorithm for grid-based navigation.
Directly uses our existing cost grid map, instead of creating a new graph representation of the world. This is more efficient and allows for dynamic updates to the cost grid."""

from heapq import heappop, heappush
from itertools import count
from math import sqrt
from scipy.ndimage import label
from skimage.draw import line

import numpy as np

from ..world.grid import OccupancyGrid


_DIAGONAL_LENGTH = sqrt(2)
_MOVES = (
    (0, -1, 1.0), (1, 0, 1.0), (0, 1, 1.0), (-1, 0, 1.0),
    (-1, -1, _DIAGONAL_LENGTH), (1, -1, _DIAGONAL_LENGTH),
    (1, 1, _DIAGONAL_LENGTH), (-1, 1, _DIAGONAL_LENGTH),
)


def _octile_distance(x: int, y: int, goal_x: int, goal_y: int) -> float:
    """Tell the seach how far away the goal is from a given cell."""
    dx, dy = abs(goal_x - x), abs(goal_y - y)
    return max(dx, dy) + (_DIAGONAL_LENGTH - 1.0) * min(dx, dy)


def _find_path(costs: np.ndarray, start: tuple[int, int], goal: tuple[int, int],
    ) -> list[tuple[int, int]] | None:
    """ Specialized A* implementation for grid-based navigation. 
    Returns a list of grid coordinates from start to goal, or None if no path exists. """
    # var init
    width, height = costs.shape
    start_x, start_y = start
    goal_x, goal_y = goal
    start_id = start_x * height + start_y # create ids based on coords
    goal_id = goal_x * height + goal_y
    best_costs = np.full(costs.size, np.inf)
    parents = np.full(costs.size, -1, dtype=np.intp)
    best_costs[start_id] = 0.0

    # break priority ties by insertion order
    order = count()
    queue = [(_octile_distance(*start, *goal), next(order), 0.0, start_id)]

    # find best route
    while queue:
        _, _, current_cost, cell_id = heappop(queue)
        if current_cost != best_costs[cell_id]:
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
        for dx, dy, length in _MOVES: # we explore up to 8 neighbors (4 cardinal, 4 diagonal)
            next_x, next_y = x + dx, y + dy
            if not (0 <= next_x < width and 0 <= next_y < height):
                continue

            weight = float(costs[next_x, next_y])
            # if occupied cells then cannot use
            if weight <= 0.0:
                continue
            if dx and dy and (costs[next_x, y] <= 0 or costs[x, next_y] <= 0):
                continue

            next_id = next_x * height + next_y
            next_cost = current_cost + length * weight
            # assess if worth keeping or no
            if next_cost >= best_costs[next_id]:
                continue

            best_costs[next_id] = next_cost
            parents[next_id] = cell_id
            # we use octile distance to estimate the cheapest path to the goal
            priority = next_cost + _octile_distance(next_x, next_y, goal_x, goal_y)
            # store the next cost in the queue to avoid re-calculating it when popping
            heappush(queue, (priority, next(order), next_cost, next_id))

    return None


class GridAStarPlanner:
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

            path = _find_path(traversable, start_cell, goal_cell)
        if path is None:
            return None

        origin = np.array([grid.width // 2, grid.height // 2])
        route = np.asarray(path, dtype=float) - origin
        route[0], route[-1] = start, goal
        return route