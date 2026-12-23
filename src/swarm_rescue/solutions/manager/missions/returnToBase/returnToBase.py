from ....common.data_types import (
    MissionIntent, MissionResult, MissionStatus, MissionType, MovementMode, NavigationStatus,
)
from ..missions import MissionContext


class ReturnToBaseMission:
    def update(self, context: MissionContext) -> MissionResult:
        intent = MissionIntent(context.home, MovementMode.PLANNED)
        if (context.previous_mission is MissionType.RETURN_TO_BASE
                and context.navigation_result.status is NavigationStatus.ARRIVED):
            return MissionResult(intent, MissionStatus.COMPLETED)
        return MissionResult(intent)
