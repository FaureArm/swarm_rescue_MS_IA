from typing import Protocol

import numpy as np

from ..common.data_types import StateEstimate
from .occupancyGrid import OccupancyGrid


class Mapping(Protocol):
    @property
    def grid(self) -> OccupancyGrid: ...

    @property
    def frontiers(self) -> np.ndarray | None: ...

    @property
    def frontier_revision(self) -> int: ...

    def integrate(
        self, pose: StateEstimate, ranges: np.ndarray | None,
        angles: np.ndarray | None, timestep: int, *,
        wounded_positions: tuple[np.ndarray, ...] = (),
    ) -> None: ...
