"""Predict a planar pose from the simulator's odometer."""

import numpy as np

from .slam_geometry import local_pose_to_world


def predict_pose_from_odometry(
    previous_pose_in_world: np.ndarray,
    odometry: np.ndarray | None,
) -> np.ndarray | None:
    """Apply one odometer reading to the previous world pose."""
    if odometry is None or not np.isfinite(odometry).all():
        return None

    distance_px, movement_bearing, heading_change = odometry
    distance_px = max(0.0, distance_px)

    motion_in_previous_frame = np.array([
        distance_px * np.cos(movement_bearing),
        distance_px * np.sin(movement_bearing),
        heading_change,
    ])
    return local_pose_to_world(previous_pose_in_world, motion_in_previous_frame)