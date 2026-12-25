import numpy as np
from typing import NamedTuple
from functools import cache
import warnings

from ..common import config

try:
    from .scan_integration import integrate_scan_rays
except ImportError as error:
    integrate_scan_rays = None
    warnings.warn(
        f"Could not load Numba scan integration ({error}). Using the NumPy LiDAR mapper.",
        RuntimeWarning,
        stacklevel=1,
    )

class ClassificationChanges(NamedTuple):
    cells: np.ndarray
    previous_states: np.ndarray
    current_states: np.ndarray

class OccupancyGrid:
    """class to hold grid occupancy probabilistic map.
    probability are loggits, so a value of 0 for the log_odds att means 50% proba
    TODO: Initialise with max map size.
    add getters and setters ?
    """

    MIN_LOG_ODDS = config.MIN_LOG_ODDS
    MAX_LOG_ODDS = config.MAX_LOG_ODDS

    UNKNOWN = 0
    FREE = 1
    OCCUPIED = 2
    UNCERTAIN = 3

    FREE_THRESHOLD = config.FREE_LOG_ODDS_THRESHOLD
    OCCUPIED_THRESHOLD = config.OCCUPIED_LOG_ODDS_THRESHOLD

    HIT_INFLATION_CELLS = config.HIT_INFLATION_CELLS

    def __init__(
        self, width=config.DEFAULT_MAP_SIZE[0], height=config.DEFAULT_MAP_SIZE[1],
        pos_hit_increment=config.OCCUPIED_LOG_ODDS_INCREMENT,
        neg_hit_increment=config.FREE_LOG_ODDS_DECREMENT,
    ):
        self.width = width + config.GRID_PADDING_PX
        self.height = height + config.GRID_PADDING_PX

        # arrays holding our values
        self.log_odds = np.zeros((self.width, self.height), dtype=np.float32)
        self.last_observed = np.full((self.width, self.height), -np.inf, dtype=np.float64)

        self.log_odd_plus = pos_hit_increment
        self.log_odd_minus = neg_hit_increment

        # we use these masks to avoid recomputing the
        # classification of cells every time we need it
        self.free_mask = np.zeros(self.log_odds.shape, dtype=bool)
        self.occupied_mask = np.zeros(self.log_odds.shape, dtype=bool)
        self.unknown_mask = np.ones(self.log_odds.shape, dtype=bool)
        # attribute to track if the classification masks 
        # need to be recomputed
        self.classification_needs_refresh = False

        # map revision counters to track changes in classification and planning
        # basically just a boolean that tells us what evidence changed 
        # since last refresh
        self._cells_to_refresh = np.zeros(self.log_odds.shape, dtype=bool)
        # rest are helpers
        self.classification_revision = 0
        self.planning_revision = 0 # attribute to track changes in classification that affect planning (i.e. free vs occupied)
        self._empty_classification_changes = ClassificationChanges(
            np.empty((0, 2), dtype=np.intp),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint8),
        )
        self.last_classification_changes = self._empty_classification_changes

    def update_log_odds(self, x, y, pos_hit, timestep):
        """Update evidence and observation time for valid cells."""
        if not np.isfinite(timestep) or timestep < 0:
            raise ValueError("Observation timestep must be finite and nonnegative")

        if pos_hit:
            x, y = self._inflate_hits(x, y)
        grid_x, grid_y, in_bounds = self.world_to_grid(x, y)

        if not np.any(in_bounds):
            return False

        indices = grid_x[in_bounds], grid_y[in_bounds]
        increment = self.log_odd_plus if pos_hit else -self.log_odd_minus
        self._apply_log_odds(indices, increment)
        self._mark_observed(indices, timestep)
        return True

    def update_scan_rays(self, drone_x, drone_y, hit_pixels, empty_endpoints, timestep):
        """Try Numba integration for the verified log-odds settings."""
        if integrate_scan_rays is None or (
            self.log_odd_plus, self.log_odd_minus, self.MIN_LOG_ODDS, self.MAX_LOG_ODDS,
        ) != (0.5, 0.5, -5.0, 5.0):
            return False
        if not len(hit_pixels) and not len(empty_endpoints):
            return True

        # Keep unusual coordinates on the existing NumPy path
        coordinate_limit = 1 << 31
        if not (
            -coordinate_limit <= drone_x < coordinate_limit
            and -coordinate_limit <= drone_y < coordinate_limit
        ):
            return False
        for pixels in (hit_pixels, empty_endpoints):
            if pixels.dtype != np.intp or np.any(
                (pixels < -coordinate_limit) | (pixels >= coordinate_limit)
            ):
                return False

        if not np.isfinite(timestep) or timestep < 0:
            raise ValueError("Observation timestep must be finite and nonnegative")

        offsets_x, offsets_y = self._hit_inflation_offsets(self.HIT_INFLATION_CELLS)
        if integrate_scan_rays(
            self.log_odds, self.last_observed, self._cells_to_refresh,
            drone_x, drone_y, hit_pixels, empty_endpoints, offsets_x, offsets_y,
            timestep, self.log_odd_plus, self.log_odd_minus,
            self.MIN_LOG_ODDS, self.MAX_LOG_ODDS,
        ):
            self.classification_needs_refresh = True
        return True

    def update_scan_log_odds(self, free_rays, hit_pixels, timestep):
        """Apply one scan. Hit rays come first in free_rays."""
        if not free_rays:
            return
        if not np.isfinite(timestep) or timestep < 0:
            raise ValueError("Observation timestep must be finite and nonnegative")

        free_x = np.concatenate([x for x, _ in free_rays])
        free_y = np.concatenate([y for _, y in free_rays])
        free_x, free_y, free_in_bounds = self.world_to_grid(free_x, free_y)

        hit_x, hit_y = self._inflate_hits(hit_pixels[:, 0], hit_pixels[:, 1])
        hit_x, hit_y, hit_in_bounds = self.world_to_grid(hit_x, hit_y)

        # Keep each hit ray's free segment and inflated endpoint in order
        hit_ray_ends = np.cumsum([x.size for x, _ in free_rays[:len(hit_pixels)]])
        start = 0
        for ray, stop in enumerate(hit_ray_ends):
            valid = free_in_bounds[start:stop]
            indices = free_x[start:stop][valid], free_y[start:stop][valid]
            self._apply_log_odds(indices, -self.log_odd_minus)

            valid = hit_in_bounds[ray]
            indices = hit_x[ray, valid], hit_y[ray, valid]
            self._apply_log_odds(indices, self.log_odd_plus)
            start = stop

        # remaining rays all contribute free evidence, so clip once
        valid = free_in_bounds[start:]
        indices = free_x[start:][valid], free_y[start:][valid]
        self._apply_log_odds(indices, -self.log_odd_minus)

        for x, y, in_bounds in (
            (free_x, free_y, free_in_bounds),
            (hit_x, hit_y, hit_in_bounds),
        ):
            if in_bounds.any():
                self._mark_observed((x[in_bounds], y[in_bounds]), timestep)
    
    def mark_free(self, center, radius, timestep):
        """Mark cells within radius of a world position as observed free space."""
        if not np.isfinite(timestep) or timestep < 0:
            raise ValueError("Observation timestep must be finite and nonnegative")

        center_x, center_y, in_bounds = self.world_to_grid(center[0], center[1])
        if not in_bounds:
            return
        center_x, center_y = int(center_x), int(center_y)
        span = int(np.ceil(radius))
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                if dx * dx + dy * dy > radius ** 2:
                    continue
                x, y = center_x + dx, center_y + dy
                if 0 <= x < self.width and 0 <= y < self.height:
                    self.log_odds[x, y] = self.MIN_LOG_ODDS
                    self._mark_observed((x, y), timestep)

    @staticmethod
    @cache
    def _hit_inflation_offsets(radius):
        offsets = np.arange(-radius, radius + 1)
        offsets_x, offsets_y = np.meshgrid(offsets, offsets)
        return offsets_x.ravel(), offsets_y.ravel()

    def _inflate_hits(self, x, y):
        """Inflate hits by a set radius, for more robust obstacle detection."""
        offsets_x, offsets_y = self._hit_inflation_offsets(self.HIT_INFLATION_CELLS)
        return (
            np.asarray(x)[..., None] + offsets_x,
            np.asarray(y)[..., None] + offsets_y,
        )

    def _apply_log_odds(self, indices, increment):
        """Apply log-odds increment to the specified indices."""
        # NB we have a max and min log odds to avoid numerical issues
        np.add.at(self.log_odds, indices, increment)
        self.log_odds[indices] = np.clip(
            self.log_odds[indices],
            self.MIN_LOG_ODDS,
            self.MAX_LOG_ODDS,
        )

    def _mark_observed(self, indices, timestep):
        self.last_observed[indices] = timestep # keep track of last change time
        self._cells_to_refresh[indices] = True # keep track of changed cells
        self.classification_needs_refresh = True # same: NB we differentiate them for better time calling
                
    def world_to_grid(self, x, y):
        """Convert world coordinates to grid indices and an in-bounds mask.

        Invalid entries receive placeholder indices (0, 0).
        """
        world_x, world_y = np.broadcast_arrays(
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
        )

        grid_x = np.rint(world_x) + self.width // 2
        grid_y = np.rint(world_y) + self.height // 2

        in_bounds = (
            np.isfinite(grid_x)
            & np.isfinite(grid_y)
            & (grid_x >= 0)
            & (grid_x < self.width)
            & (grid_y >= 0)
            & (grid_y < self.height)
        )

        grid_x = np.where(in_bounds, grid_x, 0).astype(np.intp)
        grid_y = np.where(in_bounds, grid_y, 0).astype(np.intp)

        return grid_x, grid_y, in_bounds

    def refresh_classification(self):
        """Refresh touched cells and report their net changes since the last refresh"""
        # reset the last classification changes to empty
        self.last_classification_changes = self._empty_classification_changes
        if not self.classification_needs_refresh:
            return

        # find marked cells that need to be refreshed
        flat_indices = np.flatnonzero(self._cells_to_refresh)
        indices = np.unravel_index(flat_indices, self.log_odds.shape)
        
        # get their current classification
        log_odds = self.log_odds[indices]
        observed = np.isfinite(self.last_observed[indices])
        free = observed & (log_odds < self.FREE_THRESHOLD)
        occupied = observed & (log_odds > self.OCCUPIED_THRESHOLD)
        unknown = ~observed

        # get previous classification
        previous_free = self.free_mask[indices]
        previous_occupied = self.occupied_mask[indices]
        previous_unknown = self.unknown_mask[indices]
        
        # compare previous and current classification 
        # to determine if any changes occurred
        planning_changed = (previous_free != free) | (previous_occupied != occupied)
        changed = planning_changed | (previous_unknown != unknown)

        # handle our changes and update the revision 
        # counters and last classification changes
        if changed.any():
            self.classification_revision += 1
            self.last_classification_changes = ClassificationChanges(
                np.column_stack((indices[0][changed], indices[1][changed])),
                self.get_states_from_masks(previous_free[changed], previous_occupied[changed], previous_unknown[changed]),
                self.get_states_from_masks(free[changed], occupied[changed], unknown[changed]),
            )

        if planning_changed.any():
            self.planning_revision += 1

        # update
        self.free_mask[indices] = free
        self.occupied_mask[indices] = occupied
        self.unknown_mask[indices] = unknown
        self._cells_to_refresh[indices] = False
        self.classification_needs_refresh = False

    def classification_masks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return read-only views of the free, occupied and unknown masks."""
        if self.classification_needs_refresh:
            self.refresh_classification()

        masks = self.free_mask.view(), self.occupied_mask.view(), self.unknown_mask.view()
        for mask in masks:
            mask.flags.writeable = False
        return masks

    def classify_cells(self):
        """Label unseen cells UNKNOWN and observed, ambiguous cells UNCERTAIN."""
        return self.get_states_from_masks(*self.classification_masks())

    def get_states_from_masks(self, free, occupied, unknown):
        states = np.full(free.shape, self.UNCERTAIN, dtype=np.uint8)
        states[free] = self.FREE
        states[occupied] = self.OCCUPIED
        states[unknown] = self.UNKNOWN
        return states

    def frontier_mask(self):
        """Return unknown cells adjacent to free space using four neighbors."""

        # create boolean arrays of same size as occupancy grid
        free, _, unknown = self.classification_masks()

        # create an all-False boolean array with the same shape as the grid
        has_free_neighbor = np.zeros_like(free)

        # boolean mask of neighbors along x
        has_free_neighbor[1:, :] |= free[:-1, :] # x+1
        has_free_neighbor[:-1, :] |= free[1:, :] # x-1

        #  boolean mask of neighbors along y
        has_free_neighbor[:, 1:] |= free[:, :-1] #y+1
        has_free_neighbor[:, :-1] |= free[:, 1:] #y-1

        # rreturn a boolean mask where true means frontier cell
        return unknown & has_free_neighbor
