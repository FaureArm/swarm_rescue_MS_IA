"""Track the pose and reference scan used for LiDAR localization."""

import numpy as np
from typing import NamedTuple


from .scan_matching import (
    ReferenceScan,
    correct_world_pose_with_scan,
    lidar_hits_in_drone_frame,
)
from .slam_geometry import wrap_angle
from .slam_odometry import predict_pose_from_odometry

class StateEstimate(NamedTuple):
    """World-frame position and yaw, with velocity.
    I know this is already kinda in the measured state class
    kinda, but its to simplify interfacing with this branch"""

    position: np.ndarray
    yaw: float
    velocity: np.ndarray

class ScanMatchingEstimator:
    def __init__(self):
        self._pose_in_world: np.ndarray | None = None
        self._reference_points: np.ndarray | None = None
        self._reference_pose_in_world: np.ndarray | None = None
        self._reference_scan: ReferenceScan | None = None
        self._ticks_without_scan_match = 0 # we track this but no proper fall back yet


    def update(
            self,
            *,
            ranges: np.ndarray | None,
            angles: np.ndarray | None,
            odometry: np.ndarray | None,
            position_estimate: StateEstimate | None = None,
        ) -> StateEstimate | None:
        "Track with lidar and odom, using a pose to re-anchor"

        scan_points = lidar_hits_in_drone_frame(ranges, angles)
        estimate = self._track_with_lidar(odometry, scan_points)

        if estimate is None:
            if position_estimate is None:
                return None

            # return to our init estimate
            # which in our case is kf
            estimate = position_estimate
            self._pose_in_world = np.array([estimate.position[0], estimate.position[1], estimate.yaw])
            self._ticks_without_scan_match = 0
            self._reference_points = None
            self._reference_pose_in_world = None
            self._reference_scan = None

        # we check for a minimum of 12 scanned points
        # bit arbitrary value, but seems ok, might wanna test later
        if self._reference_points is None and len(scan_points) >= 12:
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
            len(scan_points) >= 12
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
                max_distance_px=12.0,
                huber_threshold_px=3.0,
            )

        if corrected_pose is None:
            self._ticks_without_scan_match += 1
            # Keep the odometry seed so ICP can retry while control has no pose
            # gives a longer lifetime in case of no ICP matches
            self._pose_in_world = predicted_pose

            if self._ticks_without_scan_match > 10:
                return None
        else:
            self._ticks_without_scan_match = 0
            self._pose_in_world = corrected_pose
            distance_from_reference = np.linalg.norm(corrected_pose[:2] - self._reference_pose_in_world[:2])
            turn_from_reference = abs(wrap_angle(corrected_pose[2] - self._reference_pose_in_world[2]))

            if distance_from_reference >= 20.0 or turn_from_reference >= np.deg2rad(10):
                self._reference_points = scan_points
                self._reference_pose_in_world = corrected_pose.copy()
                self._reference_scan = None

        velocity = predicted_pose[:2] - previous_pose[:2]
        return StateEstimate(
            self._pose_in_world[:2].copy(),
            self._pose_in_world[2],
            velocity,
        )