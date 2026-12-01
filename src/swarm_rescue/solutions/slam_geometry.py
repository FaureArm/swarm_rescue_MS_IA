"""Geometry for planar poses [x, y, heading], in pixels and radians.
Source: https://github.com/vansh0906/lidar-slam-2d/
"""

import numpy as np


def wrap_angle(angle):
    """Normalize an angle or array of angles to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def local_pose_to_world(reference_pose, local_pose):
    """Calcualte new world frame pose, based on previous frame in world coords.
    reference_pose is the pose of the drone's frame in the world frame,
    before its movement in our current tick; local_pose is where the drone is after its move
    still in the drone's frame"""
    reference_pose = np.asarray(reference_pose, dtype=float)
    local_pose = np.asarray(local_pose, dtype=float)

    heading = reference_pose[..., 2]
    cosine, sine = np.cos(heading), np.sin(heading)

    return np.stack(
        [
            reference_pose[..., 0]
            + cosine * local_pose[..., 0]
            - sine * local_pose[..., 1],
            reference_pose[..., 1]
            + sine * local_pose[..., 0]
            + cosine * local_pose[..., 1],
            wrap_angle(heading + local_pose[..., 2]),
        ],
        axis=-1,
    )


def world_pose_to_local(reference_pose, world_pose):
    """Calculate in drone's frame world_pose.
    Similar to previous function, but other way round. From
    two world frame pose, we return second pose in the coords
    of the frame of the first pose."""
    reference_pose = np.asarray(reference_pose, dtype=float)
    world_pose = np.asarray(world_pose, dtype=float)

    heading = reference_pose[..., 2]
    cosine, sine = np.cos(heading), np.sin(heading)
    displacement_x = world_pose[..., 0] - reference_pose[..., 0]
    displacement_y = world_pose[..., 1] - reference_pose[..., 1]

    return np.stack(
        [
            cosine * displacement_x + sine * displacement_y,
            -sine * displacement_x + cosine * displacement_y,
            wrap_angle(world_pose[..., 2] - heading),
        ],
        axis=-1,
    )