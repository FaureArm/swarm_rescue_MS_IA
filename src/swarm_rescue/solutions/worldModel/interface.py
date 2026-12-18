from typing import Protocol

from ..common.data_types import Observations, StateEstimate, WorldView

"""Define what this subsystem can read and what it must provide.

These protocols document the required methods, inputs, and return values.
Any implementation that follows these contracts can be swapped in through
assembly.py without changing the code that calls it.
Implementations must provide the methods defined here and return the specified values.
"""

class WorldContext(Protocol):
    @property
    def tick_observations(self) -> Observations: ...

    @property
    def pose(self) -> StateEstimate | None: ...


class World(Protocol):
    def update(self, drone: WorldContext) -> WorldView:
        """Update the map and publish the current view. Retain map on missing pose."""
        ...
