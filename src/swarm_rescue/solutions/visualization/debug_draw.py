import arcade
import matplotlib.pyplot as plt
import numpy as np

from .. import config
from .interface import DebugContext


class DebugDraw:
    def __init__(self, *, interval: int = config.DEBUG_PLOT_INTERVAL_TICKS):
        self._interval = interval

    def update(self, drone: DebugContext) -> None:
        if drone.tick_observations.timestep % self._interval == 0:
            self.plot_occupancy_grid(drone)

    def plot_occupancy_grid(self, drone: DebugContext):
        """Show occupancy, traversal costs and the assigned waypoint speeds.

        Unknown cells are gray, uncertain cells light gray, free cells white,
        and occupied cells black. Cached frontier cells are green.
        Orange circles mark candidate waypoints; a magenta star marks the goal.
        Axes show grid indices.
        """

        # OccupancyGrid currently stores its values as [x, y]; imshow uses [y, x].
        grid = drone.world.grid
        states = grid.classify_cells().T
        navigation = drone.navigation_result
        costs = navigation.cell_costs
        cost_pixels = (
            np.ma.array(np.zeros_like(states), mask=True) if costs is None
            else np.ma.masked_less_equal(costs.T, 0, copy=False)
        )
        height, width = states.shape
        pixels = np.full((height, width, 3), 0.5, dtype=np.float32)
        pixels[states == grid.UNCERTAIN] = 0.75
        pixels[states == grid.FREE] = 1.0
        pixels[states == grid.OCCUPIED] = 0.0

        frontiers = drone.world.frontiers
        if frontiers is not None:
            # A cached frontier may have been observed since its last refresh.
            visible_frontiers = frontiers.T & (states == grid.UNKNOWN)
            pixels[visible_frontiers] = (0.0, 1.0, 0.0)

        extent = (-0.5, width - 0.5, -0.5, height - 0.5)

        if not hasattr(self, "_occupancy_plot") or not plt.fignum_exists(
            self._occupancy_plot[0].number
        ):
            plt.ion()
            fig, (ax, cost_ax) = plt.subplots(
                1, 2, figsize=(14, 6), sharex=True, sharey=True, layout="constrained",
            )
            image = ax.imshow(
                pixels, origin="lower",
                interpolation="nearest", extent=extent,
            )
            ax.set_aspect("equal")
            ax.set_xlabel("Grid x (cells)")
            ax.set_ylabel("Grid y (cells)")
            ax.set_title(
                "Occupancy grid (gray: unknown, light gray: uncertain,\n"
                "white: free, black: occupied, green: frontiers)"
            )
            candidates = ax.scatter(
                [], [], s=40, marker="o", facecolors="none",
                edgecolors="darkorange", linewidths=1.5,
                label="Candidate waypoints", zorder=3,
            )
            selected = ax.scatter(
                [], [], s=100, marker="*", color="magenta",
                edgecolors="black", linewidths=0.5,
                label="Selected waypoint", zorder=4,
            )
            ax.legend(loc="upper right")

            cost_image = cost_ax.imshow(
                cost_pixels, origin="lower", interpolation="nearest", extent=extent,
                cmap=plt.get_cmap("YlOrRd").with_extremes(bad="#222222"),
                vmin=1, vmax=2,
            )
            cost_ax.set_aspect("equal")
            cost_ax.set_xlabel("Grid x (cells)")
            fig.colorbar(cost_image, ax=cost_ax, label="Traversal cost")
            start_marker = cost_ax.scatter(
                [], [], c="deepskyblue", edgecolors="black", zorder=4, label="Drone estimate",
            )
            goal_marker = cost_ax.scatter(
                [], [], c="magenta", edgecolors="black", marker="*", s=100,
                zorder=4, label="Requested destination",
            )
            route_line, = cost_ax.plot(
                [], [], color="#153552", linewidth=1.5, label="Planned route",
            )
            waypoint_markers = cost_ax.scatter(
                [], [], c=[], cmap="viridis", vmin=0, vmax=max(1, config.MAX_PATH_SPEED),
                s=24, edgecolors="white", linewidths=0.6, zorder=3, label="Speed waypoints",
            )
            fig.colorbar(
                waypoint_markers, ax=cost_ax, location="top", shrink=0.85,
                label="Assigned waypoint speed (px/tick)",
            )
            cost_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2)
            self._occupancy_plot = (
                fig, ax, image, candidates, selected, cost_image, start_marker, goal_marker,
                route_line, waypoint_markers,
            )
            plt.show(block=False)

        (
            fig, ax, image, candidates, selected, cost_image, start_marker, goal_marker,
            route_line, waypoint_markers,
        ) = self._occupancy_plot
        image.set_data(pixels)
        image.set_extent(extent)
        cost_image.set_data(cost_pixels)
        cost_image.set_extent(extent)
        cost_image.set_clim(1, max(2, float(costs.max())) if costs is not None else 2)
        cost_image.axes.set_title(
            "Latest traversal costs (dark cells blocked)" if costs is not None else "Waiting for a route request"
        )
        start = None if drone.pose is None else drone.pose.position
        goal = drone.intent.destination
        for marker, point in ((start_marker, start), (goal_marker, goal)):
            offsets = np.empty((0, 2))
            if point is not None:
                x, y, in_bounds = grid.world_to_grid(*point)
                if in_bounds:
                    offsets = [[x, y]]
            marker.set_offsets(offsets)

        origin = np.array([grid.width // 2, grid.height // 2])
        cell_size_px = getattr(grid, "cell_size_px", 1)
        route = navigation.route
        if route is None:
            route_line.set_data([], [])
        else:
            route_line.set_data(*(route / cell_size_px + origin).T)

        if navigation.waypoints:
            positions = np.array([(waypoint.x, waypoint.y) for waypoint in navigation.waypoints])
            speeds = np.array([waypoint.velocity for waypoint in navigation.waypoints])
            waypoint_markers.set_offsets(positions / cell_size_px + origin)
            waypoint_markers.set_array(speeds)
            waypoint_markers.set_clim(0, max(1, config.MAX_PATH_SPEED, float(speeds.max())))
        else:
            waypoint_markers.set_offsets(np.empty((0, 2)))
            waypoint_markers.set_array(np.empty(0))

        points = drone.intent.candidates
        candidates.set_offsets(np.empty((0, 2)) if points is None else points / cell_size_px + origin)
        selected.set_offsets(
            np.empty((0, 2)) if goal is None
            else np.asarray(goal, dtype=float).reshape(1, 2) / cell_size_px + origin
        )
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        return fig

