from typing import Protocol

from ..common.data_types import MissionStatus, MissionType
from .missions.missions import MissionContext


class MissionSelectionPolicy(Protocol):
    def select(
        self, context: MissionContext, active: MissionType, status: MissionStatus | None = None,
    ) -> MissionType:
        """Select before execution, then reconsider on non-running feedback."""
        ...


class GeneralistPolicy:
    def __init__(self) -> None:
        self._exhausted_revision: int | None = None

    def select(
        self, context: MissionContext, active: MissionType, status: MissionStatus | None = None,
    ) -> MissionType:
        # Keep pursuing a briefly hidden victim and finish carrying before switching.
        if active is MissionType.VICTIM_PICKUP:
            return MissionType.VICTIM_RESCUE if status is MissionStatus.COMPLETED else active
        if active is MissionType.VICTIM_RESCUE:
            if status is not MissionStatus.COMPLETED:
                return active
            active = MissionType.EXPLORATION

        if context.world.wounded and not context.tick_observations.holding_wounded:
            return MissionType.VICTIM_PICKUP

        if active is MissionType.EXPLORATION and status is MissionStatus.NO_OBJECTIVE:
            self._exhausted_revision = context.world.frontier_revision
            return MissionType.RETURN_TO_BASE

        # Retry once per refresh, whether still flying home or already there.
        if active is MissionType.RETURN_TO_BASE and context.world.frontier_revision != self._exhausted_revision:
            return MissionType.EXPLORATION
        return active
