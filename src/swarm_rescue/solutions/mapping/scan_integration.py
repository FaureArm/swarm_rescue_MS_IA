"""Optimisation file. Uses numba to speed up the scan integration process.
Works by compiling numeric functions into machine code, which is much faster 
than running them in python repeatedly."""

from numba import njit


@njit(inline="always")
def _record_evidence(
    log_odds, last_observed, cells_to_refresh, x, y, increment, timestep,
    min_log_odds, max_log_odds,
):
    if 0 <= x < log_odds.shape[0] and 0 <= y < log_odds.shape[1]:
        value = log_odds[x, y] + increment
        log_odds[x, y] = min(max(value, min_log_odds), max_log_odds)
        last_observed[x, y] = timestep
        cells_to_refresh[x, y] = True
        return True
    return False


@njit
def integrate_scan_rays(
    log_odds, last_observed, cells_to_refresh, drone_x, drone_y,
    hit_pixels, empty_endpoints, offsets_x, offsets_y, timestep,
    log_odd_plus, log_odd_minus, min_log_odds, max_log_odds,
):
    """
    Integrates the scan rays into the log odds map. Updates the last observed
    map and the cells to refresh map. Returns True if any cell was updated, False otherwise.
    Uses the numba library to speed up the process by compiling the function into machine code.
    """
    origin_x, origin_y = log_odds.shape[0] // 2, log_odds.shape[1] // 2
    updated = False

    for endpoints, pos_hit in ((hit_pixels, True), (empty_endpoints, False)):
        for end_x, end_y in endpoints:
            x, y = drone_x + origin_x, drone_y + origin_y
            end_x, end_y = end_x + origin_x, end_y + origin_y
            delta_x, delta_y = abs(end_x - x), abs(end_y - y)
            step_x = 1 if x < end_x else -1
            step_y = 1 if y < end_y else -1

            x_major = delta_x > delta_y
            major = delta_x if x_major else delta_y
            minor = delta_y if x_major else delta_x
            # Match skimage.draw.line at half-pixel ties.
            error = major // 2

            for _ in range(major):
                updated |= _record_evidence(
                    log_odds, last_observed, cells_to_refresh, x, y,
                    -log_odd_minus, timestep, min_log_odds, max_log_odds,
                )
                if x_major:
                    x += step_x
                else:
                    y += step_y
                error += minor
                if error >= major:
                    error -= major
                    if x_major:
                        y += step_y
                    else:
                        x += step_x

            if pos_hit:
                for offset_x, offset_y in zip(offsets_x, offsets_y):
                    updated |= _record_evidence(
                        log_odds, last_observed, cells_to_refresh,
                        end_x + offset_x, end_y + offset_y,
                        log_odd_plus, timestep, min_log_odds, max_log_odds,
                    )
            else:
                updated |= _record_evidence(
                    log_odds, last_observed, cells_to_refresh, end_x, end_y,
                    -log_odd_minus, timestep, min_log_odds, max_log_odds,
                )

    return updated