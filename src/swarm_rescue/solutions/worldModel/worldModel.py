import numpy as np

from ..common.data_types import WorldView
from ..mapping.mapping import Mapping
from ..perception.perception import ObjectTracking
from .interface import WorldContext


class WorldModel:
    def __init__(self, mapper: Mapping, tracker: ObjectTracking):
        self._mapper = mapper
        self._semantic_tracker = tracker
        self.wounded: tuple[np.ndarray, ...] = ()
        self.rescue_center: np.ndarray | None = None

    def update(self, drone: WorldContext) -> WorldView:
        readings = drone.tick_observations
        pose = drone.pose
        # Victims are visible for one tick. The first known rescue center persists.
        self.wounded = ()
        if pose is not None:
            self.wounded, self.rescue_center = self._semantic_tracker.update(
                pose, readings.detections,
            )
            self._mapper.integrate(
                pose, readings.ranges, readings.bearings, readings.timestep,
                wounded_positions=self.wounded,
            )

        return WorldView(
            grid=self._mapper.grid,
            frontiers=self._mapper.frontiers,
            frontier_revision=self._mapper.frontier_revision,
            wounded=self.wounded,
            rescue_center=self.rescue_center,
        )
