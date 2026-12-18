"Define path following control law"

import numpy as np

from swarm_rescue.solutions.common.data_types import MotionReference, StateEstimate, Waypoint
from swarm_rescue.solutions.localisation import MeasuredState

from ...common import config

class PathFollower:
    def __init__(self):
        self.index = 0
        # flag if a path has been set
        # to be reset each time a path is completed
        self.has_path = False

    def load(self, waypoints: list[Waypoint]) -> None:
        self.set_path(
            waypoints, lookahead=config.PATH_LOOKAHEAD_PX, gain=config.PATH_FINAL_APPROACH_GAIN,
            max_pos=config.NAVIGATION_POSITION_TOLERANCE_PX,
            max_vel=config.NAVIGATION_SPEED_TOLERANCE_PX_PER_TICK,
        )

    def track(self, pose: StateEstimate) -> MotionReference:
        return self._track_position(pose.position)

    def set_path(self, path, lookahead, gain, max_pos, max_vel):

        self.path_ = list(path) # path of waypoints to follow, final waypoint is final destination
        self.lookahead_ = lookahead # lookahead in pixels, could also implement in nber of waypoints/index?
        self.position_gain_  = gain #
        self.max_pos_ = max_pos # maximum positon tolerance for arrival # TODO change name?
        self.max_vel_ = max_vel # maximum velocity at arrival #TODO same change name?

        self.positions = np.array(
            [(waypoint.x, waypoint.y) for waypoint in self.path_], dtype=float
        )
        self.speeds = np.array(
            [waypoint.velocity for waypoint in self.path_], dtype=float
        )
        self.headings = [
            None if waypoint.heading is None else float(waypoint.heading)
            for waypoint in self.path_
        ]
        # set to True now the path is set and reset index
        self.index = 0
        self.has_path = True

    def update(self, estimate:MeasuredState) -> MotionReference:
        """path following module update function. At each uptade,
        checks the current waypoint to follow in path, and returns
        control targets

        Args:
            estimate (_type_): Drone current pose

        Returns:
            MotionReference: return to control module, what should currently target
            at timestep t
        """
        return self._track_position(estimate.position_)

    def _track_position(self, current_position) -> MotionReference:
        # need current drone position to check against
        # where we are in the path
        position = np.asarray(current_position, dtype=float)

        if self.positions.shape[0] == 1:
            current_waypoint = Waypoint(*position, config.PATH_SINGLE_WAYPOINT_START_SPEED, None)
            self.path_.insert(0, current_waypoint)
            self.set_path(self.path_, self.lookahead_, self.position_gain_, self.max_pos_, self.max_vel_ )


        path_size = self.positions.shape[0]

        while self.index < path_size:
            # we calculate the segment between our two next waypoints
            start = self.positions[self.index]
            end = self.positions[self.index + 1]

            segment = end - start

            # check if we have passed the current waypoint
            # by verifying our progression by projecting our pos
            # against the segment between our two next waypoints
            fraction = np.dot(position - start, segment) / np.dot(segment, segment)
            if (
                fraction < 1.0
                or self.index == path_size - 2
            ):
                break
            # if we pass the segment, then we are at the next waypoint
            # so we update our index
            self.index += 1

        # the path is completed
        if self.index == path_size:
            # get out of the function and be ready to receive a new path
            self.has_path = False
            # and leave the drone motionless
            return MotionReference(
                target=position,
                velocity=np.zeros(2),
                heading=None,
            )

        ### Now we need to figure out the desired velocity and pos###

        #  find the closest point on our segment
        projection = start + np.clip(fraction, 0.0, 1.0) * segment
        target = self._lookahead_point(projection)

        # calculate the euclidean distance bewteen
        # the drone's current pos and the current target
        displacement = target - position
        distance = np.linalg.norm(displacement)

        # get the target speed
        # cap speed at the assigned value
        # and slow down near the target
        progress = np.clip(fraction, 0.0, 1.0)

        start_speed = self.path_[self.index].velocity
        if self.index == path_size:
            end_speed = self.path_[self.index].velocity
            next_waypoint = self.path_[self.index]
        else:
            end_speed = self.path_[self.index + 1].velocity
            next_waypoint = self.path_[self.index + 1]

        # we differenriate when the next target speed is 0
        # normal solution would overshoot or too slow
        if next_waypoint.velocity == 0:
            target = self.positions[self.index + 1]
            displacement = target - position
            distance = np.linalg.norm(displacement)

            speed = min(start_speed, self.position_gain_ * distance)
        else:
            # normal speed interpolation and lookahead target
            speed = (1.0 - progress) * start_speed + progress * end_speed

        # derive an actual velocity vector
        velocity = np.zeros(2)
        if distance > 0:
            velocity = speed * displacement / distance

        # return for controller
        return MotionReference(
            target=target,
            velocity=velocity,
            heading=None,
        )

    def _lookahead_point(self, projection):
        remaining = self.lookahead_
        start = projection

        # Walk forward along segments until the lookahead distance is used.
        for index in range(self.index, len(self.positions) - 1):
            end = self.positions[index + 1]
            segment = end - start
            length = np.linalg.norm(segment)

            if length > remaining:
                return start + remaining * segment / length

            remaining -= length
            start = end

        return self.positions[-1].copy()
