import numpy as np

from ....common.data_types import (
    MissionIntent, MissionResult, MissionStatus, MovementMode, ObjectKind,
)
from ..missions import MissionContext


class VictimRescueMission:
    def update(self, context: MissionContext) -> MissionResult:
        observations = context.tick_observations
        if not observations.holding_wounded:
            return MissionResult(MissionIntent(), MissionStatus.COMPLETED)

        pose = context.pose
        visible_centers = [
            detection
            for detection in observations.detections
            if detection.kind is ObjectKind.RESCUE_CENTER
            and np.isfinite(detection.distance)
            and np.isfinite(detection.angle)
            and detection.distance > 0.0
        ]
        if visible_centers:
            # Change our current destination to the semantic
            # hit instead of the recorded original coord
            # we use the shortest path
            detection = min(visible_centers, key=lambda item: item.distance)
            direction = pose.yaw + detection.angle
            target = pose.position + detection.distance * np.array([np.cos(direction), np.sin(direction)])

            return MissionResult(MissionIntent(
                target, MovementMode.DIRECT, grasper=1, face_target=True,
            ))

        # If visibility is lost, resume planned return rather than pursuing a stale hit.
        return MissionResult(MissionIntent(context.home, MovementMode.PLANNED, grasper=1))
