from ..common.data_types import WorldView


class DroneCoordination:
    def update(self, world: WorldView, timestep: int) -> None:
        """Run the coordination hook before mission selection."""
        pass
