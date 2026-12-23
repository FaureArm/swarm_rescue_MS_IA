from collections.abc import Mapping

import numpy as np

from ..common.data_types import MissionIntent, MissionStatus, MissionType, MovementMode
from .manager import ManagerContext
from .missionSelection import MissionSelectionPolicy
from .missions.missions import Mission, MissionContext


class MissionManager:
    def __init__(
        self, missions: Mapping[MissionType, Mission], selection_policy: MissionSelectionPolicy,
    ):
        self._missions = missions
        self._selection_policy = selection_policy
        self._home: np.ndarray | None = None
        self.active_mission = MissionType.EXPLORATION

    def update(self, drone: ManagerContext) -> MissionIntent:
        pose = drone.pose
        observations = drone.tick_observations
        if pose is None:
            return MissionIntent(grasper=int(observations.holding_wounded))

        if self._home is None:
            self._home = pose.position.copy()
        context = MissionContext(
            pose, drone.world, observations, drone.navigation_result, self._home, self.active_mission,
        )
        selected = self._selection_policy.select(context, self.active_mission)

        # Allow same-tick handoffs, e.g. release -> no frontier -> return home.
        # A policy cycle must never run a stateful mission twice in one tick.
        visited: set[MissionType] = set()
        while selected not in visited:
            visited.add(selected)
            self.active_mission = selected
            result = self._missions[selected].update(context)
            if result.status is MissionStatus.RUNNING:
                return result.intent
            selected = self._selection_policy.select(context, selected, result.status)
            if selected is self.active_mission:
                return result.intent
        raise RuntimeError(f"Mission selection cycle at {selected.name}")


class FixedGoalMission:
    """Standalone manager for navigation tests and examples."""

    def __init__(self, goal, mode: MovementMode = MovementMode.DIRECT):
        self._intent = MissionIntent(np.asarray(goal, dtype=float), mode)

    def update(self, drone: ManagerContext) -> MissionIntent:
        return self._intent
