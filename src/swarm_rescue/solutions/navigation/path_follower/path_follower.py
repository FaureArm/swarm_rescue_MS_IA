from typing import Protocol

from ...common.data_types import MotionReference, StateEstimate, Waypoint


class Tracking(Protocol):
    def load(self, waypoints: list[Waypoint]) -> None:
        """Replace the route and reset tracking progress."""
        ...

    def track(self, pose: StateEstimate) -> MotionReference:
        """Advance the loaded route using the current pose."""
        ...
