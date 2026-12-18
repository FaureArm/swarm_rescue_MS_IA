from typing import Protocol

from ..common.data_types import MissionIntent, NavigationResult, Observations, StateEstimate, WorldView

"""Define what this subsystem can read and what it must provide.

These protocols document the required methods, inputs, and return values.
Any implementation that follows these contracts can be swapped in through
assembly.py without changing the code that calls it.
Implementations must provide the methods defined here and return the specified values.
"""

class NavigationContext(Protocol):
    @property
    def pose(self) -> StateEstimate | None: ...

    @property
    def world(self) -> WorldView: ...

    @property
    def tick_observations(self) -> Observations: ...

    @property
    def intent(self) -> MissionIntent: ...


class Navigation(Protocol):
    def update(self, drone: NavigationContext) -> NavigationResult:
        """Handle motion requests and return the reference, status and debug data."""
        ...
