import numpy as np
from .occupancyGrid import OccupancyGrid
from skimage.draw import line

from ..common import config

class LidarMapper:

    def __init__(self, map_size=config.DEFAULT_MAP_SIZE,
                 frontier_update_interval=config.FRONTIER_UPDATE_INTERVAL):
        self.lidar_map_= set() # map holding hard pixels. Set to easily handle duplicates
        self.occupancy_grid_ = OccupancyGrid(*map_size)
        self.max_lidar_range_ = config.LIDAR_HIT_RANGE_PX
        self.map_size_ = map_size
        self.frontier_mask_ = None
        self.frontier_waypoints_ = np.empty((0, 2), dtype=float)
        self.frontier_update_interval_ = frontier_update_interval
        self.frontier_revision = 0
        self.drone_spawn_position = None
        self.lidar_free_bearings = None

    def set_map_size(self, map_size):
        """Set the playground dimensions and recreate the grid before mapping starts."""
        self.map_size_ = map_size
        self.occupancy_grid_ = OccupancyGrid(
            *map_size,
            pos_hit_increment=self.occupancy_grid_.log_odd_plus,
            neg_hit_increment=self.occupancy_grid_.log_odd_minus,
        )
        self.frontier_mask_ = None
        self.frontier_waypoints_ = np.empty((0, 2), dtype=float)

    def get_lidar_hits(self, drone_position, yaw, ranges, angles):
        """get the lidar hits, as pixels. Only returns positive hits !
        """
        if ranges is None:
            return np.empty((0, 2), dtype=int)

        ranges = np.asarray(ranges)
        angles = np.asarray(angles)
        # for now we set a max range, as recommended by the readme because
        # of noisy values. Later on, with kalman filtering, we can increase this range and filter out the noise
        valid = np.isfinite(ranges) & (ranges > 0) & (ranges <= self.max_lidar_range_)

        bearings = yaw + angles[valid]
        directions = np.column_stack((np.cos(bearings), np.sin(bearings)))
        hits = drone_position + ranges[valid, None] * directions
        pixels = np.rint(hits).astype(int)

        return pixels

    def get_lidar_empties(self, drone_position, yaw, ranges, angles):
        if ranges is None:
            return np.empty((0, 2), dtype=int)

        ranges = np.asarray(ranges)
        angles = np.asarray(angles)
        # we get rays that are of beyond the max range
        valid = np.isfinite(ranges) & (ranges > self.max_lidar_range_)


        bearings = yaw + angles[valid]
        directions = np.column_stack((np.cos(bearings), np.sin(bearings)))
        empties = drone_position + self.max_lidar_range_ * directions

        self.lidar_free_bearings = bearings

        return np.rint(empties).astype(int)


    def update_lidar_map(self, drone_position, yaw, ranges, angles, *, hit_pixels=None):
        """updates the drone's internal map by adding pixels and their immediate
        surrounding pixels as hard pixels in the drone's map. Uses the configured hit range.
        NB: could make a better version where rays calculate map-frame coords, drones share these
        which allows us to kalman the shit out of each hard pixel hit to have high confidence in hard px

        Args:
            drone_position (_type_): drone position in worl frame
            yaw (_type_): drone heading in world frame, in radian
        """
        # PM : store rescue center position at first shot
        if (self.drone_spawn_position is None and
            drone_position is not None):
            self.drone_spawn_position = np.asarray(drone_position)

        if hit_pixels is None:
            hit_pixels = self.get_lidar_hits(drone_position, yaw, ranges, angles)
        
        for x, y in hit_pixels:
            # add immediate neighbours to our positive pixel hit
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    self.lidar_map_.add((x + dx, y + dy)) #adds coords of pixel. Set auto handles dupes

    def update_occupancy_grid(self, drone_position, yaw, ranges, angles, timestep, *, hit_pixels=None):
        """Update ray evidence and record the simulation timestep for observed cells."""

        drone_x, drone_y = np.rint(drone_position).astype(int)

        # we know positive hits
        if hit_pixels is None:
            hit_pixels = self.get_lidar_hits(drone_position, yaw, ranges, angles)
        empty_endpoints = self.get_lidar_empties(drone_position, yaw, ranges, angles)
        # however, we also want to use the fact that in-between pixels
        # were empty, so we need to calculate a line between our drone and the
        # pixels positive hits

        if not self.occupancy_grid_.update_scan_rays(drone_x, drone_y, hit_pixels, empty_endpoints, timestep):
            free_rays = []
            for end_x, end_y in hit_pixels:
                rows, cols = line(drone_y, drone_x, end_y, end_x)
                free_rays.append((cols[:-1], rows[:-1]))

            for end_x, end_y in empty_endpoints:
                rows, cols = line(drone_y, drone_x, end_y, end_x)
                free_rays.append((cols, rows))

            # if the compiled numba function is not available, 
            # we fallback to the python version
            # update the occupancy grid with the new evidence
            self.occupancy_grid_.update_scan_log_odds(free_rays, hit_pixels, timestep)


        # update the occupancy grid with the new evidence
        self.occupancy_grid_.refresh_classification()

        # update frontier mask
        if self.frontier_mask_ is None or timestep % self.frontier_update_interval_ == 0:
            self.frontier_mask_ = self.occupancy_grid_.frontier_mask()
            self.frontier_revision += 1


    def apply_wounded_positions(self, hit_pixels, wounded_positions, timestep):
        centers = np.asarray(wounded_positions, dtype=float).reshape(-1, 2)
        radius = config.WOUNDED_FREE_RADIUS_PX
        limit = int(np.ceil(radius))
        for center in centers:
            distances = np.linalg.norm(hit_pixels - center, axis=1)
            hit_pixels = hit_pixels[distances > radius]
            self.occupancy_grid_.mark_free(center, radius, timestep)
            x, y = np.rint(center).astype(int)
            for dx in range(-limit, limit + 1):
                for dy in range(-limit, limit + 1):
                    if dx * dx + dy * dy <= radius ** 2:
                        self.lidar_map_.discard((x + dx, y + dy))
        return hit_pixels

    def integrate(self, pose, ranges, angles, timestep, *, wounded_positions=()):
        hit_pixels = self.get_lidar_hits(pose.position, pose.yaw, ranges, angles)
        hit_pixels = self.apply_wounded_positions(hit_pixels, wounded_positions, timestep)
        self.update_lidar_map(pose.position, pose.yaw, ranges, angles, hit_pixels=hit_pixels)
        self.update_occupancy_grid(pose.position, pose.yaw, ranges, angles, timestep, hit_pixels=hit_pixels)

    @property
    def grid(self) -> OccupancyGrid:
        return self.occupancy_grid_

    @property
    def frontiers(self) -> np.ndarray | None:
        return self.frontier_mask_
