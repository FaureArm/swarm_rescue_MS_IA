from typing import Protocol

from ...common.data_types import MotionReference, Observations, StateEstimate


class LocalPlanner(Protocol):
    def track(self, pose: StateEstimate, observations: Observations) -> MotionReference | None: ...
