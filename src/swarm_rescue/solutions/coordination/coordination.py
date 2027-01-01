from typing import Protocol

from ..common.data_types import WorldView


class Coordination(Protocol):
    """The coordination hook in the drone control loop."""

    def update(self, world: WorldView, timestep: int) -> None:
        """Consume the current world view and its simulator tick."""
        ...
