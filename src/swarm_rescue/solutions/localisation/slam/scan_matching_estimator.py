"""Track the pose and reference scan used for LiDAR localization."""

import numpy as np

from ...common import config
from ...common.data_types import StateEstimate
from ..estimator import MeasuredState
from ..localisation import EstimationContext
from .scan_matching import (
    ReferenceScan,
    correct_world_pose_with_scan,
    lidar_hits_in_drone_frame,
)
from .slam_odometry import predict_pose_from_odometry
from .slam_geometry import wrap_angle

class ScanMatchingEstimator:
    def __init__(self):
        self._measured_state = MeasuredState()
        self._pose_in_world: np.ndarray | None = None
        self._reference_points: np.ndarray | None = None
        self._reference_pose_in_world: np.ndarray | None = None
        self._reference_scan: ReferenceScan | None = None
        self._ticks_without_scan_match = 0


    def update(self, drone: EstimationContext) -> StateEstimate | None:
        readings = drone.tick_observations
        scan_points = lidar_hits_in_drone_frame(readings.ranges, readings.bearings)
        absolute_estimate = self._measured_state.update(drone)

        estimate = self._track_with_lidar(readings.odometry, scan_points)
        if estimate is None:
            if (
                absolute_estimate is None
                or readings.position is None
                or not np.isfinite(readings.position).all()
            ):
                return None

            estimate = absolute_estimate
            self._pose_in_world = np.array([
                estimate.position[0], estimate.position[1], estimate.yaw,
            ])
            self._ticks_without_scan_match = 0
            self._reference_points = None
            self._reference_pose_in_world = None
            self._reference_scan = None

        if self._reference_points is None and len(scan_points) >= config.ICP_MIN_POINTS:
            self._reference_points = scan_points
            self._reference_pose_in_world = self._pose_in_world.copy()

        return estimate


    def _track_with_lidar(self, odometry: np.ndarray | None, scan_points: np.ndarray
                                      ) -> StateEstimate | None:
        """ Function if drone in no GPS zone."""
        previous_pose = self._pose_in_world
        
        if previous_pose is None:
            return None

        # predict our pose with raw odometry
        # no prior obs and corr as with kalman
        predicted_pose = predict_pose_from_odometry(previous_pose, odometry)
        if predicted_pose is None:
            self._pose_in_world = None
            return None

        # we apply ICP to this basic predicted pose
        corrected_pose = None
        if (
            len(scan_points) >= config.ICP_MIN_POINTS
            and self._reference_points is not None
            and self._reference_pose_in_world is not None
        ):
            if self._reference_scan is None:
                self._reference_scan = ReferenceScan(self._reference_points)

            corrected_pose = correct_world_pose_with_scan(
                scan_points,
                self._reference_scan,
                self._reference_pose_in_world,
                predicted_pose,
                max_distance_px=config.ICP_MATCH_DISTANCE_PX,
                huber_threshold_px=config.ICP_HUBER_THRESHOLD_PX,
            )

        if corrected_pose is None:
            self._ticks_without_scan_match += 1
            # Keep the odometry seed so ICP can retry while control has no pose
            # gives a longer lifetime in case of no ICP matches
            self._pose_in_world = predicted_pose

            if self._ticks_without_scan_match > config.ICP_MAX_ODOMETRY_TICKS:
                return None
        else:
            self._ticks_without_scan_match = 0
            self._pose_in_world = corrected_pose
            distance_from_reference = np.linalg.norm(corrected_pose[:2] - self._reference_pose_in_world[:2])
            turn_from_reference = abs(wrap_angle(corrected_pose[2] - self._reference_pose_in_world[2]))

            if (distance_from_reference >= config.ICP_REFERENCE_DISTANCE_PX
                    or turn_from_reference >= np.deg2rad(config.ICP_REFERENCE_TURN_DEG)):
                self._reference_points = scan_points
                self._reference_pose_in_world = corrected_pose.copy()
                self._reference_scan = None

        velocity = predicted_pose[:2] - previous_pose[:2]
        return StateEstimate(
            self._pose_in_world[:2].copy(),
            self._pose_in_world[2],
            velocity,
        )
