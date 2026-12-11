import numpy as np

from ..data_types import (
    Activity, MissionIntent, MovementMode, NavigationStatus, ObjectKind,
)
from .interface import ExplorationPolicy, MissionContext


class MissionManager:
    def __init__(
        self, explorer: ExplorationPolicy, *, frontier_arrival_px: float):
        self._explorer = explorer
        self._frontier_arrival = frontier_arrival_px
        self._return_approach: np.ndarray | None = None        
        self._activity = Activity.EXPLORING
        self._goal = None
        self._wounded_goal = None
        self._revision = -1
        self._rejected: set[tuple[float, float]] = set()
        self._candidates = None

    def update(self, drone: MissionContext) -> MissionIntent:

        # -- Init -------------------------
        holding = drone.tick_observations.holding_wounded
        pose = drone.pose
        world = drone.world
        if pose is None:
            return MissionIntent(self._activity, grasper=int(holding))

        # keep in memory the starting position
        # to use to return back
        if self._return_approach is None:
            self._return_approach = pose.position.copy()

        # -- Activity switching -------------------------
        stopped_carrying = False
        if self._activity is Activity.GRASPING_WOUNDED and holding:
            self._activity = Activity.SEARCHING_RESCUE_CENTER
        
        elif self._activity in (Activity.SEARCHING_RESCUE_CENTER, Activity.DROPPING_AT_RESCUE_CENTER) and not holding:
            self._wounded_goal = None
            self._goal = None
            self._activity = Activity.EXPLORING
            stopped_carrying = True

        if (not holding and world.wounded and \
            self._activity in (Activity.EXPLORING,Activity.RETURNING_HOME,Activity.STAND_BY)):
            self._wounded_goal = min(world.wounded,key=lambda point: np.linalg.norm(point - pose.position))
            self._activity = Activity.GRASPING_WOUNDED
        
        # -- Exploration -------------------------
        if self._activity is Activity.EXPLORING:
            if world.frontier_revision != self._revision:
                self._revision = world.frontier_revision
                self._rejected.clear()
            if self._goal is not None:
                if drone.navigation_result.status is NavigationStatus.BLOCKED:
                    self._rejected.add(tuple(self._goal))
                    self._goal = None
                elif np.linalg.norm(self._goal - pose.position) < self._frontier_arrival:
                    self._goal = None
            if self._goal is None:
                self._candidates = self._explorer.candidates(world, pose.position)
                candidates = [point for point in self._candidates if tuple(point) not in self._rejected]
                if candidates:
                    self._goal = min(candidates, key=lambda p: np.linalg.norm(p - pose.position))
            if stopped_carrying and self._goal is None:
                self._activity = Activity.RETURNING_HOME
            else:
                return MissionIntent(
                    self._activity, self._goal, MovementMode.PLANNED, candidates=self._candidates,
                )

        if self._activity is Activity.GRASPING_WOUNDED:
            if world.wounded:
                self._wounded_goal = world.wounded[-1]
            return MissionIntent(
                self._activity, self._wounded_goal, MovementMode.DIRECT,
                grasper=1, face_target=True,
            )
        
        # -- Return home after delivery -------------------------
        if self._activity is Activity.RETURNING_HOME:
            return MissionIntent(
                self._activity,
                self._return_approach,
                MovementMode.PLANNED,
                grasper=0,
            )


        # -- Returning victim to rescue center -------------------------
        if self._activity in (Activity.SEARCHING_RESCUE_CENTER, Activity.DROPPING_AT_RESCUE_CENTER):        
            # check if our rescue center is visible
            # by the semantic sensor
            visible_centers = [
                detection
                for detection in drone.tick_observations.detections
                if detection.kind is ObjectKind.RESCUE_CENTER
                and np.isfinite(detection.distance)
                and np.isfinite(detection.angle)
                and detection.distance > 0.0
            ]
            if visible_centers:
                # Change our current destination to the semantic
                # hit instead of the recorded original coord
                # we use the shortest path
                detection = min(visible_centers,key=lambda item: item.distance)
                direction = pose.yaw + detection.angle
                target = pose.position + detection.distance * np.array([np.cos(direction), np.sin(direction)])

                # activity switch with our new target for control
                self._activity = Activity.DROPPING_AT_RESCUE_CENTER
                return MissionIntent(
                    self._activity,
                    target,
                    MovementMode.DIRECT,
                    grasper=1,
                    face_target=True,
                )

            # If visibility is lost, resume planned return rather than
            # continuing blindly toward a stale direct-approach target
            self._activity = Activity.SEARCHING_RESCUE_CENTER
            return MissionIntent(
                self._activity,
                self._return_approach,
                MovementMode.PLANNED,
                grasper=1,
            )
            
        return MissionIntent(Activity.STAND_BY)


class FixedGoalMission:
    def __init__(self, goal, mode: MovementMode = MovementMode.DIRECT):
        self._intent = MissionIntent(Activity.EXPLORING, np.asarray(goal, dtype=float), mode)

    def update(self, drone: MissionContext) -> MissionIntent:
        return self._intent
