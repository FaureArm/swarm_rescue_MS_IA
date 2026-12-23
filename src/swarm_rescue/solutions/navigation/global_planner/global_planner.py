from typing import Protocol

import numpy as np

from ...mapping.occupancyGrid import OccupancyGrid


class PathPlanner(Protocol):
    def plan_path(
        self, grid: OccupancyGrid, start: np.ndarray, goal: np.ndarray,
        *, traversable: np.ndarray,
    ) -> np.ndarray | None:
        """Return ordered world-xy points from start to goal, or None.

        The borrowed [x, y] array contains traversal costs or a boolean mask.
        Positive cells are allowed. Treat the array and grid as read-only.
        """
        ...
