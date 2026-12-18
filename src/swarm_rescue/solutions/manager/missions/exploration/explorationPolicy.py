from typing import Protocol

import numpy as np

from ....common.data_types import WorldView


class ExplorationPolicy(Protocol):
    def candidates(self, world: WorldView, drone_position: np.ndarray) -> np.ndarray:
        """Return an (N, 2) array of candidate goals in world pixels."""
        ...
