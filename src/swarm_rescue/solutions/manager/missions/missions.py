from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ...common.data_types import (
    MissionResult, MissionType, NavigationResult, Observations, StateEstimate, WorldView,
)


@dataclass(frozen=True)
class MissionContext:
    """One tick with a valid pose. Treat borrowed arrays and the map as read-only."""

    pose: StateEstimate
    world: WorldView
    tick_observations: Observations
    navigation_result: NavigationResult
    home: np.ndarray
    previous_mission: MissionType  # Mission that produced the previous navigation request.


class Mission(Protocol):
    def update(self, context: MissionContext) -> MissionResult: ...
