import math

import numpy as np
import pytest

from swarm_rescue.simulation.utils.misc_data import MiscData
from swarm_rescue.solutions.drone_compet import Drone_de_test


@pytest.mark.parametrize(
    ("heading", "vertical", "expected"),
    [(0.3, True, math.pi - 0.3), (1.1, False, -1.1)],
)
def test_reflects_off_wall(heading, vertical, expected):
    angles = np.linspace(-math.pi, math.pi, 181)
    distances = []
    for angle in angles + heading:
        component = math.cos(angle) if vertical else math.sin(angle)
        distances.append(min(300.0, 30.0 / component) if component > 0 else 300.0)
    hazard = Drone_de_test._hazard_index(distances, angles)
    assert hazard is not None
    result = Drone_de_test._reflected_heading(heading, distances, angles, hazard)
    assert math.isclose(result, expected, abs_tol=0.01)


def test_bounce_stops_forward_motion_and_turns(monkeypatch):
    drone = Drone_de_test()
    angles = np.linspace(-math.pi, math.pi, 181)
    distances = [min(300.0, 30.0 / math.cos(a)) if math.cos(a) > 0 else 300.0
                 for a in angles]
    monkeypatch.setattr(drone, "measured_gps_position", lambda: np.array([0.0, 0.0]))
    monkeypatch.setattr(drone, "measured_compass_angle", lambda: 0.0)
    monkeypatch.setattr(drone, "odometer_values", lambda: None)
    monkeypatch.setattr(drone, "lidar_values", lambda: distances)
    monkeypatch.setattr(drone, "lidar_rays_angles", lambda: angles)
    drone._home = (0.0, 0.0)
    drone._bounce_heading = 0.0
    drone._bounce_until = 90
    command = drone.control()
    assert command["forward"] == 0
    assert command["rotation"] != 0
    assert abs(drone._bounce_heading) > 3.0


def test_lidar_detects_obstacle_at_edge_of_drone():
    angles = np.linspace(-math.pi, math.pi, 181)
    distances = np.full(181, 300.0)
    distances[110] = 22.0
    assert Drone_de_test._hazard_index(distances, angles) == 110


def test_does_not_mark_cells_across_wall_as_visited():
    drone = Drone_de_test()
    drone._free = {(0, 0), (2, 0)}
    drone._obstacles = {(1, 0)}
    drone.VISIT_RADIUS = 60.0
    drone._mark_visited((12.5, 12.5))
    assert (0, 0) in drone._visited
    assert (2, 0) not in drone._visited


@pytest.mark.parametrize(("rooms", "limit"), [(2, 4000), (3, 9000)])
def test_explore_rooms_and_return(monkeypatch, rooms, limit):
    drone = Drone_de_test(misc_data=MiscData(max_timestep_limit=limit))
    position = [75.0, 100.0]
    heading = [0.0]
    angles = np.linspace(-math.pi, math.pi, 181)
    width = rooms * 200
    walls = [(0, 0, 0, 200), (width, 0, width, 200),
             (0, 0, width, 0), (0, 200, width, 200)]
    for wall_x in range(200, width, 200):
        walls.extend([(wall_x, 0, wall_x, 55), (wall_x, 145, wall_x, 200)])

    def lidar():
        result = []
        for angle in angles + heading[0]:
            dx, dy = math.cos(angle), math.sin(angle)
            distance = 300.0
            for x1, y1, x2, y2 in walls:
                if x1 == x2 and abs(dx) > 1e-9:
                    d = (x1 - position[0]) / dx
                    if d > 0 and y1 <= position[1] + d * dy <= y2:
                        distance = min(distance, d)
                elif y1 == y2 and abs(dy) > 1e-9:
                    d = (y1 - position[1]) / dy
                    if d > 0 and x1 <= position[0] + d * dx <= x2:
                        distance = min(distance, d)
            result.append(distance)
        return np.array(result)

    monkeypatch.setattr(drone, "measured_gps_position", lambda: np.array(position))
    monkeypatch.setattr(drone, "measured_compass_angle", lambda: heading[0])
    monkeypatch.setattr(drone, "odometer_values", lambda: None)
    monkeypatch.setattr(drone, "lidar_values", lidar)
    monkeypatch.setattr(drone, "lidar_rays_angles", lambda: angles)
    entered_rooms = {0}
    for timestep in range(limit):
        drone.elapsed_timestep = timestep
        command = drone.control()
        previous_x = position[0]
        heading[0] += 0.06 * command["rotation"]
        position[0] += 3.0 * command["forward"] * math.cos(heading[0])
        position[1] += 3.0 * command["forward"] * math.sin(heading[0])
        assert 10 < position[0] < width - 10 and 10 < position[1] < 190
        for wall_x in range(200, width, 200):
            if (previous_x - wall_x) * (position[0] - wall_x) <= 0:
                assert 65 < position[1] < 135
        entered_rooms.add(int(position[0] // 200))
        if drone._finished:
            break
    assert entered_rooms == set(range(rooms)), (timestep, position, drone._returning)
    assert drone._finished, (position, heading, drone._route)
    assert math.dist(position, (75, 100)) <= drone.WAYPOINT_RADIUS


@pytest.mark.parametrize("finished_exploring", [False, True])
def test_starts_return_when_time_runs_out_or_exploration_is_complete(
        monkeypatch, finished_exploring):
    drone = Drone_de_test(misc_data=MiscData(max_timestep_limit=100))
    drone._home = (12.5, 12.5)
    drone._free = {(x, 0) for x in range(8)}
    drone._visited = set(drone._free) if finished_exploring else set()
    drone.elapsed_timestep = 15 if finished_exploring else 65
    if not finished_exploring:
        drone._route = [(5, 0), (6, 0)]
    monkeypatch.setattr(drone, "measured_gps_position", lambda: np.array([112.5, 12.5]))
    monkeypatch.setattr(drone, "measured_compass_angle", lambda: math.pi)
    monkeypatch.setattr(drone, "odometer_values", lambda: None)
    monkeypatch.setattr(drone, "lidar_values", lambda: np.full(181, 300.0))
    monkeypatch.setattr(drone, "lidar_rays_angles", lambda: np.linspace(-math.pi, math.pi, 181))
    command = drone.control()
    assert drone._returning
    assert drone._route[-1] == (0, 0)
    assert command["forward"] > 0


def test_stops_when_lidar_unavailable(monkeypatch, caplog):
    drone = Drone_de_test()
    monkeypatch.setattr(drone, "measured_gps_position", lambda: np.array([0.0, 0.0]))
    monkeypatch.setattr(drone, "measured_compass_angle", lambda: 0.0)
    monkeypatch.setattr(drone, "odometer_values", lambda: None)
    monkeypatch.setattr(drone, "lidar_values", lambda: None)
    assert drone.control()["forward"] == 0
    assert "lidar indisponible" in caplog.text


def test_odometry_fallback_and_unavailable_pose(monkeypatch):
    drone = Drone_de_test()
    gps = [np.array([10.0, 20.0])]
    compass = [0.0]
    monkeypatch.setattr(drone, "measured_gps_position", lambda: gps[0])
    monkeypatch.setattr(drone, "measured_compass_angle", lambda: compass[0])
    monkeypatch.setattr(drone, "odometer_values", lambda: np.array([5.0, 0.0, 0.2]))
    assert drone._update_pose()
    gps[0] = None
    compass[0] = None
    assert drone._update_pose()
    assert drone._position == (15.0, 20.0)
    assert math.isclose(drone._heading, 0.2)
    monkeypatch.setattr(drone, "odometer_values", lambda: None)
    assert not drone._update_pose()
