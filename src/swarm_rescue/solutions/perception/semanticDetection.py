import numpy as np

from swarm_rescue.simulation.ray_sensors.drone_semantic_sensor import DroneSemanticSensor

from ..common.data_types import Detection, ObjectKind, StateEstimate


_DETECTION_KINDS = {
    DroneSemanticSensor.TypeEntity.WOUNDED_PERSON: ObjectKind.WOUNDED,
    DroneSemanticSensor.TypeEntity.RESCUE_CENTER: ObjectKind.RESCUE_CENTER,
}


def semantic_detections(detections) -> tuple[Detection, ...]:
    return tuple(
        Detection(_DETECTION_KINDS[item.entity_type], item.distance, item.angle)
        for item in (() if detections is None else detections)
        if item.entity_type in _DETECTION_KINDS
    )


class SemanticTracker:
    def __init__(self):
        self.rescue_center = None

    def update(self, pose: StateEstimate, detections: tuple[Detection, ...]):
        wounded = []
        for detection in detections:
            angle = pose.yaw + detection.angle
            point = pose.position + detection.distance * np.array([np.cos(angle), np.sin(angle)])
            if detection.kind is ObjectKind.WOUNDED:
                wounded.append(point)
            elif detection.kind is ObjectKind.RESCUE_CENTER and self.rescue_center is None:
                self.rescue_center = point
        return tuple(wounded), self.rescue_center
