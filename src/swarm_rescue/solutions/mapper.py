import numpy as np
from swarm_rescue.solutions import data_types as dt
from swarm_rescue.solutions.localisation import MeasuredState, SemanticState
from skimage.draw import line

class LidarMapper:

    FRONTIER_UPDATE_INTERVAL = 100
    WOUNDED_CLASSIFICATION_THRESHOLD = 10

    def __init__(self, map_size = (2000, 2000), frontier_update_interval = FRONTIER_UPDATE_INTERVAL):
        self.lidar_map_= set() # map holding hard pixels. Set to easily handle duplicates
        self.occupancy_grid_ = dt.OccupancyGrid(*map_size)
        self.max_lidar_range_ = 275 # max lidar range in pixelsS
        self.map_size_ = map_size
        self.frontier_mask_ = None
        self.frontier_waypoints_ = np.empty((0, 2), dtype=float)
        self.frontier_update_interval_ = frontier_update_interval
        self.drone_spawn_position = None
        self.lidar_free_bearings = None

    def set_map_size(self, map_size):
        """Set the playground dimensions and recreate the grid before mapping starts."""
        self.map_size_ = map_size
        self.occupancy_grid_ = dt.OccupancyGrid(
            *map_size,
            pos_hit_increment=self.occupancy_grid_.log_odd_plus,
            neg_hit_increment=self.occupancy_grid_.log_odd_minus,
        )
        self.frontier_mask_ = None
        self.frontier_waypoints_ = np.empty((0, 2), dtype=float)

    def get_lidar_hits(self, estimator:MeasuredState, semantic_state:SemanticState, ranges, angles):
        """get the lidar hits, as pixels. Only returns positive hits !
        """
        if ranges is None:
            return np.empty((0, 2), dtype=int)

        ranges = np.asarray(ranges)
        angles = np.asarray(angles)
        # for now we set a max range, as recommended by the readme because
        # of noisy values. Later on, with kalman filtering, we can increase this range and filter out the noise
        valid = np.isfinite(ranges) & (ranges > 0) & (ranges <= self.max_lidar_range_)

        bearings = estimator.yaw_ + angles[valid]
        directions = np.column_stack((np.cos(bearings), np.sin(bearings)))
        hits = estimator.position_ + ranges[valid, None] * directions

        # PM TODO : compare with wounded person detection to avoid
        # classify victim as obstacle
        if len(semantic_state.wounded_position_list) > 0:
            for wounded_position in semantic_state.wounded_position_list:
                hits = [hit for hit in hits if np.linalg.norm(wounded_position - hit) > self.WOUNDED_CLASSIFICATION_THRESHOLD]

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


    def update_lidar_map(self, estimator:MeasuredState, semantic_state:SemanticState, ranges, angles):
        """updates the drone's internal map by adding pixels and their immediate
        surrounding pixels as hard pixels in the drone's map. Hard limit of 275 px rays
        NB: could make a better version where rays calculate map-frame coords, drones share these
        which allows us to kalman the shit out of each hard pixel hit to have high confidence in hard px

        Args:
            drone_position (_type_): drone position in worl frame
            yaw (_type_): drone heading in world frame, in radian
        """
        # PM : store rescue center position at first shot
        if (self.drone_spawn_position is None and 
            estimator.position_ is not None):
            self.drone_spawn_position = np.asarray(estimator.position_)

        pixels = self.get_lidar_hits(estimator, semantic_state, ranges, angles)

        for x, y in pixels:
            # add immediate neighbours to our positive pixel hit
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    self.lidar_map_.add((x + dx, y + dy)) #adds coords of pixel. Set auto handles dupes

    def update_occupancy_grid(self, estimator:MeasuredState, semantic_state:SemanticState, ranges, angles, timestep):
        """Update ray evidence and record the simulation timestep for observed cells."""

        drone_x, drone_y = np.rint(estimator.position_).astype(int)

        # we know positive hits
        # PM TODO : as lidar hits now remove victim detection from list of obstacle to avoid
        pixels = self.get_lidar_hits(estimator, semantic_state, ranges, angles)
        # however, we also want to use the fact that in-between pixels
        # were empty, so we need to calculate a line between our drone and the
        # pixels positive hits

        for pixel in pixels:
            # calculate pixels composing the line between drone
            # and pixel hit
            # TODO: uses a very basic line drawing algo, can be upgraded, but see if necessary
            
            rows, cols = line(drone_y, drone_x, pixel[1], pixel[0])

            # Free pixels: exclude the endpoint
            self.occupancy_grid_.update_log_odds(
                cols[:-1], rows[:-1], pos_hit=False, timestep=timestep,
            )

            # Occupied pixel: endpoint only
            self.occupancy_grid_.update_log_odds(
                cols[-1], rows[-1], pos_hit=True, timestep=timestep,
            )
        

        # we also need to check empty spaces
        empty_endpoints = self.get_lidar_empties(estimator.position_, estimator.yaw_, ranges, angles)
        for end_x, end_y in empty_endpoints:
            rows, cols = line(drone_y, drone_x, end_y, end_x)

            self.occupancy_grid_.update_log_odds(
                cols, rows, pos_hit=False, timestep=timestep,
            )

        # update frontier mask
        if self.frontier_mask_ is None or timestep % self.frontier_update_interval_ == 0:
            self.frontier_mask_ = self.occupancy_grid_.frontier_mask()

