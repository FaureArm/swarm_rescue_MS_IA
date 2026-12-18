"""Prepare and align 2D LiDAR scans.
Source: https://github.com/vansh0906/lidar-slam-2d/"""

import numpy as np
from scipy.spatial import cKDTree

from ...common import config
from .slam_geometry import local_pose_to_world, world_pose_to_local, wrap_angle

def lidar_hits_in_drone_frame(
    ranges: np.ndarray | None,
    bearings: np.ndarray | None,
    *,
    max_hit_range_px: float = config.LIDAR_HIT_RANGE_PX,
) -> np.ndarray:
    """Return an (N, 2) array of LiDAR hit positions in drone-frame pixels."""
    #TODO: very similar to another function used to get pos lidar hits, see lidar mapper
    if ranges is None or bearings is None:
        return np.empty((0, 2), dtype=float)

    valid_hits = (
        np.isfinite(ranges)
        & np.isfinite(bearings)
        & (ranges > 0)
        & (ranges <= max_hit_range_px)
    )
    hit_ranges = ranges[valid_hits]
    hit_bearings = bearings[valid_hits]

    return np.column_stack((
        hit_ranges * np.cos(hit_bearings),
        hit_ranges * np.sin(hit_bearings),
    ))

class ReferenceScan:
    """Prepare a LiDAR point cloud for point-to-line matching.
    NB: although we already have a lidar mapper, the previous one already
    places its hits in the world frame using the drone's estimated pose.
    This version does immediately do that, allowing us to test multiple poses."""

    def __init__(self, points: np.ndarray, neighbours: int = config.ICP_SURFACE_NEIGHBOURS):
        self.points = np.array(points, dtype=float, copy=True)
        self.tree = cKDTree(self.points) # data structure to quickly find nearest points
        self.normals = np.zeros_like(self.points)
        self.has_surface = np.zeros(len(self.points), dtype=bool)

        neighbour_count = min(neighbours, len(self.points))

        # need at least 3 neighbours bc otherwise
        # always defines a perfect line
        if neighbour_count < 3:
            return

        # get the nearest neighbours using KDtree
        _, indices = self.tree.query(self.points, k=neighbour_count)
        nearby = self.points[indices]

        # measure the spread of each groupe to figure out
        # if looks like a wall and which way its facing
        centered = nearby - nearby.mean(axis=1, keepdims=True)
        scatter = centered.transpose(0, 2, 1) @ centered
        eigenvalues, eigenvectors = np.linalg.eigh(scatter)

        self.normals = eigenvectors[:, :, 0]
        self.has_surface = (
            (eigenvalues[:, 1] > 0)
            & (eigenvalues[:, 0] < config.ICP_MAX_SURFACE_EIGENVALUE_RATIO * eigenvalues[:, 1])
        )



def match_scan_points(
        scan_points: np.ndarray,
        reference: ReferenceScan,
        pose_in_reference: np.ndarray,
        *,
        max_distance_px: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    """Take a pose guess and measure how well the new scan lines up with reference scan."""

    # pose and frame transformation vals
    offset_x, offset_y, heading = pose_in_reference
    cosine, sine = np.cos(heading), np.sin(heading)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    
    # put our new scan points in the reference frame
    points_in_reference = scan_points @ rotation.T + [offset_x, offset_y]

    # find nearest reference hitS
    distances, indices = reference.tree.query(
        points_in_reference, distance_upper_bound=max_distance_px
    )
    found = np.isfinite(distances)
    reference_indices = indices[found]

    # check if reference hit belongs to a clear surface
    on_surface = reference.has_surface[reference_indices]

    matched_points = points_in_reference[found][on_surface]
    reference_indices = reference_indices[on_surface]
    matched_normals = reference.normals[reference_indices]

    # measure the error to the wall (perpendicularly)
    offsets = matched_points - reference.points[reference_indices]
    residuals = (offsets * matched_normals).sum(axis=1)

    # thus we return the matched points, their wall normals and their errors
    return matched_points, matched_normals, residuals


def refine_scan_pose_once(
        scan_points: np.ndarray,
        reference: ReferenceScan,
        pose_in_reference: np.ndarray,
        *,
        max_distance_px: float,
        huber_threshold_px: float,
    ) -> np.ndarray | None:
    """Return an updated pose if the matches constrain all three axes.
    NB: single Iterative Closest Point algo iteration"""
    
    # retrieve our matched points and associated values from new
    # scans and reference scan
    matched_points, normals, residuals = match_scan_points(scan_points, reference, pose_in_reference, max_distance_px=max_distance_px)
    
    if len(residuals) < 3:
        return None

    point_x, point_y = matched_points.T
    normal_x, normal_y = normals.T

    # measures the errors change if we changed the pose
    jacobian = np.column_stack((
        normal_x,
        normal_y,
        -point_y * normal_x + point_x * normal_y,
    ))

    # find the corrections that reduces errors 
    # the most altogether (aka best fit) using least squares
    weights = huber_threshold_px / np.maximum(huber_threshold_px, np.abs(residuals))
    sqrt_weights = np.sqrt(weights)
    correction, _, rank, _ = np.linalg.lstsq(
        jacobian * sqrt_weights[:, None],
        -residuals * sqrt_weights,
        rcond=None,
    )
    if rank < 3:
        return None

    # apply correction in the reference frame
    return local_pose_to_world(correction, pose_in_reference)

def align_scan_icp(
        scan_points: np.ndarray,
        reference: ReferenceScan,
        initial_pose_in_reference: np.ndarray,
        *,
        max_distance_px: float,
        huber_threshold_px: float,
        max_iterations: int = config.ICP_MAX_ITERATIONS,
    ) -> np.ndarray | None:
    """Iterative Closest Point algo"""

    # we start with our current estimated scan pose, 
    # which remains for now just a 'guess'
    pose = np.asarray(initial_pose_in_reference, dtype=float)

    # start ICP
    for _ in range(max_iterations):
        updated_pose = refine_scan_pose_once(
            scan_points,
            reference,
            pose,
            max_distance_px=max_distance_px,
            huber_threshold_px=huber_threshold_px,
        )
        if updated_pose is None:
            return None

        # we check by how much our iterations change
        # to exit earlier if possible
        translation_change = np.linalg.norm(updated_pose[:2] - pose[:2])
        heading_change = abs(wrap_angle(updated_pose[2] - pose[2]))
        pose = updated_pose

        if (translation_change < config.ICP_TRANSLATION_TOLERANCE_PX
                and heading_change < config.ICP_HEADING_TOLERANCE_RAD):
            if scan_alignment_is_usable(scan_points, reference, pose, max_distance_px=max_distance_px):
                return pose
            return None

    return None

def scan_alignment_is_usable(
        scan_points: np.ndarray,
        reference: ReferenceScan,
        pose_in_reference: np.ndarray,
        *,
        max_distance_px: float,
        min_overlap: float = config.ICP_MIN_OVERLAP,
        max_wall_rmse_px: float = config.ICP_MAX_WALL_RMSE_PX,
    ) -> bool:
    """Check overlap and perpendicular wall error at the final pose."""

    # Require enough matches to evaluate the alignment
    _, _, residuals = match_scan_points(scan_points, reference, pose_in_reference, max_distance_px=max_distance_px)
    if len(residuals) < config.ICP_MIN_POINTS:
        return False

    # check the nbr of new scans points that found a usable match
    overlap = len(residuals) / len(scan_points)

    # check wall error as well, how much we deviate from teh wall
    wall_rmse = np.sqrt(np.mean(residuals**2))
    return bool(overlap >= min_overlap and wall_rmse <= max_wall_rmse_px)


def correct_world_pose_with_scan(
            scan_points: np.ndarray,
            reference_scan: ReferenceScan,
            reference_pose_in_world: np.ndarray,
            predicted_pose_in_world: np.ndarray,
            *,
            max_distance_px: float,
            huber_threshold_px: float,
        ) -> np.ndarray | None:
    """Use ICP to correct a predicted world pose."""

    initial_pose_in_reference = world_pose_to_local(reference_pose_in_world, predicted_pose_in_world)
    corrected_pose_in_reference = align_scan_icp(scan_points, reference_scan, initial_pose_in_reference, max_distance_px=max_distance_px, huber_threshold_px=huber_threshold_px)
    
    if corrected_pose_in_reference is None:
        return None

    return local_pose_to_world(reference_pose_in_world,corrected_pose_in_reference)
