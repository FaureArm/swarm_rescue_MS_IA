"""Contract between the drone control loop and swarm coordination."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ..common.data_types import WorldView


class Coordination(Protocol):
    def update(self, world: WorldView, timestep: int) -> None:
        """Process the current world view at the given simulator tick."""
        ...
