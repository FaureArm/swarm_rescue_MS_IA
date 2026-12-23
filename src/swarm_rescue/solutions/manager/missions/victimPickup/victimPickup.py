import numpy as np

from ....common.data_types import MissionIntent, MissionResult, MissionStatus, MovementMode
from ..missions import MissionContext


class VictimPickupMission:
    def __init__(self):
        self._target: np.ndarray | None = None

    def update(self, context: MissionContext) -> MissionResult:
        if context.tick_observations.holding_wounded:
            self._target = None
            return MissionResult(MissionIntent(grasper=1), MissionStatus.COMPLETED)

        # Preserve the last visible detection across temporary loss of sight.
        if context.world.wounded:
            self._target = context.world.wounded[-1]
        if self._target is None:
            return MissionResult(MissionIntent(), MissionStatus.NO_OBJECTIVE)

        return MissionResult(MissionIntent(
            self._target, MovementMode.DIRECT, grasper=1, face_target=True,
        ))
