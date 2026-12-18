import numpy as np

from ...common import config
from ...common.data_types import Waypoint
from ...mapping.occupancyGrid import OccupancyGrid
from ..global_planner.traversability import segment_is_traversable


class WaypointProfile:
    def __init__(self, *, min_speed: float, max_speed: float):
        self.min_speed_ = min_speed
        self.max_speed_ = max_speed

    def prepare(self, route: np.ndarray, grid: OccupancyGrid | None = None,
                mask: np.ndarray | None = None, *, step: int = config.WAYPOINT_SAMPLE_STEP) -> list[Waypoint]:
        """ Create a path of waypoints from a route"""
        points = np.asarray(route, dtype=float)
        if len(points) <= 1:
            return [Waypoint(*point, 0.0, None) for point in points]

        # sample up to the configured step where obstacles allow it
        sampled_indices = [0]
        while sampled_indices[-1] < len(points) - 1:
            current = sampled_indices[-1]
            next_index = min(current + step, len(points) - 1)

            if grid is not None and mask is not None:
                while next_index > current + 1 and not segment_is_traversable(
                    grid, mask, points[current], points[next_index]
                ):
                    next_index -= 1

            sampled_indices.append(next_index)

        sampled = points[sampled_indices]

        # estimate speed for each of these points
        # and transform them into waypoints
        # TODO: might want to assign a heading? not sure
        sampled, speeds = self.calculate_speeds(sampled)
        return [Waypoint(x, y, speed, None) for (x, y), speed in zip(sampled, speeds)]



    def calculate_speeds(self, route: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """ Estimate the best speed from a series of points based on the curvature"""
        # we initialise our array with a default speed val, then adjust
        speeds = np.full(len(route), self.min_speed_, dtype=float)

        # adjust speed based on angle
        for i in range(1, len(route) - 1):
            incoming = route[i] - route[i - 1]
            outgoing = route[i + 1] - route[i]
            cos_angle = np.dot(incoming, outgoing) / (np.linalg.norm(incoming) * np.linalg.norm(outgoing))
            angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            speeds[i] = max(
                self.min_speed_, self.max_speed_ / (1 + config.WAYPOINT_TURN_SLOWDOWN_GAIN * angle),
            )
        #print(speeds)

        # set our final target speed at 0
        #TODO: could perhaps be a problem?
        if len(speeds):
            speeds[-1] = 0.0

        # we apply a backwards braking pass
        # the first init of speed can be too abrupt in changes
        # leading to worse performances/overshoot bc drone doesnt
        # have time to slow down. With this we apply breaking earlier
        braking = config.WAYPOINT_BRAKING_DECELERATION
        for i in range(len(route) - 2, -1, -1):
            distance = np.linalg.norm(route[i + 1] - route[i])
            # based on distance to next waypoint and on our breaking capacity,
            # we try to lower the speed if necessary based on next waypoint speed
            speed_limit = np.sqrt(speeds[i + 1] ** 2 + 2 * braking * distance)
            speeds[i] = min(speeds[i], speed_limit)



        return route, speeds
