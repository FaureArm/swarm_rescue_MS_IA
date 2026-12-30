from __future__ import annotations

from typing import TYPE_CHECKING

from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract

from .common.data_types import NavigationResult, Observations
from .perception.semanticDetection import semantic_detections

if TYPE_CHECKING:
    from .assembly import ComponentFactory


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

    def define_message_for_all(self):
        """Prepare message to broadcast to other drones."""
        parts = self.parts
        if parts.communication is not None:
            return parts.communication.get_broadcast_message(self)
        return None

    def control(self) -> CommandsDict:
        parts = self.parts
        self.tick_observations = self.read_observations()
        self.pose = parts.localisation.update(self)
        self.world = parts.world_model.update(self)
        
        # Process communication before mission selection
        if parts.communication is not None:
            self.received_messages = parts.communication.update(self)
        else:
            self.received_messages = None
        
        self.intent = parts.mission.update(self)
        self.navigation_result = parts.navigator.update(self)
        commands = parts.controller.update(self)
        if parts.visualization is not None:
            parts.visualization.update(self)
        return commands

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
