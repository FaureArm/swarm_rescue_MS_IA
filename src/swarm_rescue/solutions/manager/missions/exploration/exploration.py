import numpy as np

from ....common.data_types import (
    MissionIntent, MissionResult, MissionStatus, MissionType, MovementMode, NavigationStatus,
)
from ..missions import MissionContext
from .explorationPolicy import ExplorationPolicy


class ExplorationMission:
    def __init__(self, explorer: ExplorationPolicy, frontier_arrival_px: float):
        self._explorer = explorer
        self._frontier_arrival = frontier_arrival_px
        self._goal: np.ndarray | None = None
        self._revision = -1
        self._rejected: set[tuple[float, float]] = set()
        self._candidates: np.ndarray | None = None

    def update(self, context: MissionContext) -> MissionResult:
        world, pose = context.world, context.pose
        if context.previous_mission is not MissionType.EXPLORATION:
            # Resume with a fresh goal, retaining rejections for this frontier revision.
            self._goal = None
        if world.frontier_revision != self._revision:
            self._revision = world.frontier_revision
            self._rejected.clear()
        if self._goal is not None:
            if context.navigation_result.status is NavigationStatus.BLOCKED:
                self._rejected.add(tuple(self._goal))
                self._goal = None
            elif np.linalg.norm(self._goal - pose.position) < self._frontier_arrival:
                self._goal = None
        if self._goal is None:
            self._candidates = self._explorer.candidates(world, pose.position)
            candidates = [point for point in self._candidates if tuple(point) not in self._rejected]
            if candidates:
                self._goal = min(candidates, key=lambda p: np.linalg.norm(p - pose.position))
        intent = MissionIntent(self._goal, MovementMode.PLANNED, candidates=self._candidates)
        if self._goal is None:
            return MissionResult(intent, MissionStatus.NO_OBJECTIVE)
        return MissionResult(intent)
