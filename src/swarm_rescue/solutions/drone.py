from __future__ import annotations

from typing import TYPE_CHECKING

from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract

from .common.data_types import NavigationResult, Observations
from .communication.communication import DroneStateMessage, Point
from .perception.semanticDetection import semantic_detections

if TYPE_CHECKING:
    import numpy as np

    from .assembly import ComponentFactory


def _point(values: np.ndarray) -> Point:
    return float(values[0]), float(values[1])


class RescueDrone(DroneAbstract):
    def __init__(self, *, build_components: ComponentFactory, **kwargs):
        super().__init__(**kwargs)
        self._build_components = build_components
        self._initialize_components()

    def _initialize_components(self):
        self.parts = self._build_components(self.size_area)
        self.navigation_result = NavigationResult()

    def reset(self) -> None:
        super().reset()
        self._initialize_components()

    def define_message_for_all(self) -> DroneStateMessage | None:
        return self.parts.communication.outgoing

    def control(self) -> CommandsDict:
        parts = self.parts
        parts.communication.update_received_messages(
            (sender.agent.identifier, message)
            for sender, message in self.communicator.received_messages
        )
        self.tick_observations = self.read_observations()
        self.pose = parts.localisation.update(self)
        self.world = parts.world_model.update(self)
        parts.task_registry.update_from_world(self.world, self.tick_observations.timestep)
        self.intent = parts.mission.update(self)
        self.navigation_result = parts.navigator.update(self)
        commands = parts.controller.update(self)
        if parts.visualization is not None:
            parts.visualization.update(self)
        parts.communication.publish(self._communication_state())
        return commands

    def _communication_state(self) -> DroneStateMessage:
        pose = self.pose
        intent = self.intent
        world = self.world
        navigation = self.navigation_result
        return DroneStateMessage(
            timestep=self.tick_observations.timestep,
            position=_point(pose.position) if pose is not None else None,
            yaw=float(pose.yaw) if pose is not None else None,
            velocity=_point(pose.velocity) if pose is not None else None,
            mission=getattr(self.parts.mission, "active_mission", None),
            movement_mode=intent.mode,
            goal=_point(intent.destination) if intent.destination is not None else None,
            navigation_status=navigation.status,
            navigation_target=_point(navigation.motion.target) if navigation.motion is not None else None,
            frontier_goals=tuple(map(_point, intent.candidates)) if intent.candidates is not None else (),
            wounded=tuple(map(_point, world.wounded)),
            rescue_center=_point(world.rescue_center) if world.rescue_center is not None else None,
            holding_wounded=self.tick_observations.holding_wounded,
        )

    def read_observations(self) -> Observations:
        observed_objects = semantic_detections(self.semantic_values())
        ranges = self.lidar_values()
        odometry = self.odometer_values()
        return Observations(
            self.elapsed_timestep, self.get_GPS(), self.get_yaw(), self.get_velocity(),
            ranges, self.lidar_rays_angles() if ranges is not None else None,
            observed_objects, bool(self.grasped_wounded_persons()),
            odometry=odometry.copy() if odometry is not None else None,
        )

    def get_GPS(self):
        return self.measured_gps_position()

    def get_yaw(self):
        return self.measured_compass_angle()

    def get_velocity(self):
        return self.measured_velocity()
