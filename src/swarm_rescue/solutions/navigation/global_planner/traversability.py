import numpy as np
from skimage.draw import line
from skimage.morphology import isotropic_dilation

from ...common import config
from ...mapping.occupancyGrid import OccupancyGrid


# assign a cost to traversable cells
# blocked cells are not traversable
# for now we keep a clearance zone to
# which we set a fix heavy cost
#later we should apply a gradual cost based on distance to walls
def build_traversal_costs(
    grid: OccupancyGrid, *, clearance_px: float, clearance_cost: int,
) -> np.ndarray:
    if clearance_cost < 1:
        raise ValueError("clearance_cost must be at least 1")
    
    # find free cells and apply our 
    # clearance  zone to those concerned
    free, _, _ = grid.classification_masks()
    outside_clearance = build_traversable_mask(grid, clearance_px=clearance_px)
    return np.where(free, np.where(outside_clearance, 1, clearance_cost), 0)


def build_traversable_mask(
    grid: OccupancyGrid, *, clearance_px: float = config.TRAVERSABLE_MASK_CLEARANCE_PX,
) -> np.ndarray:
    """Return a boolean [x, y] mask of free cells with obstacle clearance."""

    if not np.isfinite(clearance_px) or clearance_px < 0:
        raise ValueError("clearance_px must be finite and nonnegative")

    # we check only free cells to avoid 
    # useless computation
    free, occupied_mask, _ = grid.classification_masks()
    free = free.copy()

    # check if there are any free cells
    free_x = np.flatnonzero(free.any(axis=1))
    if free_x.size == 0:
        return free
    free_y = np.flatnonzero(free.any(axis=0))

    # find the smallest rectangle that contains every 
    # known-free cell in the occupancy grid
    # this cropping allows us to massively save on computation time when the map is large and the free space is small
    halo = int(np.ceil(clearance_px))
    width, height = free.shape
    x_start = max(0, int(free_x[0]) - halo)
    x_stop = min(width, int(free_x[-1]) + halo + 1)
    y_start = max(0, int(free_y[0]) - halo)
    y_stop = min(height, int(free_y[-1]) + halo + 1)
    crop = np.s_[x_start:x_stop, y_start:y_stop]

    # now we can check the occupancy of the cropped area 
    # and apply the clearance zone
    occupied = occupied_mask[crop]

    # add the clearance to make sure the drone doesnt hit walls
    padded_obstacles = np.pad(occupied, 1, constant_values=True)
    # we use an already existing library for this, makes things simpler
    inflated_obstacles = isotropic_dilation(padded_obstacles, radius=clearance_px)
    free[crop] &= ~inflated_obstacles[1:-1, 1:-1] #remove padding and flip booleans

    # return cells that are free and touside clearance zone
    return free


def segment_is_traversable(grid, mask, start, goal) -> bool:
    x, y, valid = grid.world_to_grid(*start)
    end_x, end_y, end_valid = grid.world_to_grid(*goal)
    if not (valid and end_valid):
        return False
    xs, ys = line(int(x), int(y), int(end_x), int(end_y))
    # A diagonal must not squeeze between blocked orthogonal neighbors.
    return bool(
        mask[xs, ys].all()
        and mask[xs[1:], ys[:-1]].all()
        and mask[xs[:-1], ys[1:]].all()
    )

