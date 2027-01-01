"""Exercise planner substitution through RescueDrone.control with a known map."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.solutions.assembly import build_components, build_mission_manager
from swarm_rescue.solutions.common.data_types import (
    Detection, MissionIntent, MissionType, MovementMode, NavigationResult, NavigationStatus, ObjectKind, Observations,
    StateEstimate, WorldView,
)
from swarm_rescue.solutions.coordination.drone_coordination import DroneCoordination
from swarm_rescue.solutions.drone import RescueDrone
from swarm_rescue.solutions.manager.missionManager import FixedGoalMission, MissionManager
from swarm_rescue.solutions.navigation.global_planner.straight_line import StraightLinePlanner
from swarm_rescue.solutions.visualisation.debug_draw import DebugDraw
from swarm_rescue.solutions.mapping.occupancyGrid import OccupancyGrid


START = np.array([-60.0, 0.0])
GOAL = np.array([60.0, 0.0])
SIZE = (220, 180)


class KnownWorld:
    def __init__(self, *, wall=False, half_observed=False):
        self.grid = OccupancyGrid(*SIZE, pos_hit_increment=1.0)
        observed_width = self.grid.width // 2 if half_observed else self.grid.width
        x = np.arange(observed_width)[:, None] - self.grid.width // 2
        y = np.arange(self.grid.height) - self.grid.height // 2
        self.grid.update_log_odds(x, y, pos_hit=False, timestep=0)
        if wall:
            self.grid.update_log_odds(0, np.arange(-35, 36), pos_hit=True, timestep=0)
        self.wounded = ()
        self.rescue_center = None

    def update(self, drone):
        return WorldView(self.grid, wounded=self.wounded, rescue_center=self.rescue_center)


class CountingStraightLinePlanner(StraightLinePlanner):
    def __init__(self):
        self.calls = 0

    def plan_path(self, grid, start, goal, *, traversable):
        self.calls += 1
        return super().plan_path(grid, start, goal, traversable=traversable)


def init_drone_without_simulator(drone, **kwargs):
    drone.size_area = SIZE
    drone.communicator = SimpleNamespace(received_messages=[])


@pytest.fixture
def flight(monkeypatch):
    monkeypatch.setattr(DroneAbstract, "__init__", init_drone_without_simulator)

    def launch(world, *, planner=None, mission=None, localisation=None, debug_plot=False):
        def factory(map_size):
            components = build_components(map_size, planner=planner, mission=mission, debug_plot=debug_plot)
            return replace(
                components, world_model=world,
                localisation=localisation if localisation is not None else components.localisation,
            )

        drone = RescueDrone(build_components=factory)

        def tick(timestep, *, position=START, holding=False, yaw=0.0, detections=()):
            drone.read_observations = lambda: Observations(
                timestep, position, yaw, np.zeros(2), None, None, detections,
                holding_wounded=holding,
            )
            return drone.control()

        return drone, tick

    return launch


def test_coordination_runs_before_mission_and_is_recreated_on_reset(flight, monkeypatch):
    drone, tick = flight(KnownWorld())
    other_drone, _ = flight(KnownWorld())
    initial_coordination = drone.parts.coordination
    assert other_drone.parts.coordination is not initial_coordination

    calls = []
    update_mission = MissionManager.update

    def record_coordination(component, world, timestep):
        assert component is drone.parts.coordination
        assert world is drone.world
        calls.append(("coordination", timestep))

    def record_mission(manager, context):
        calls.append(("mission", context.tick_observations.timestep))
        return update_mission(manager, context)

    monkeypatch.setattr(DroneCoordination, "update", record_coordination)
    monkeypatch.setattr(MissionManager, "update", record_mission)
    monkeypatch.setattr(DroneAbstract, "reset", lambda self: None)

    tick(17)
    assert calls == [("coordination", 17), ("mission", 17)]

    drone.reset()
    assert drone.parts.coordination is not initial_coordination
    calls.clear()
    tick(0)
    assert calls == [("coordination", 0), ("mission", 0)]


@pytest.mark.parametrize("wall", [False, True])
def test_planner_swap_in_same_control_loop(flight, wall):
    world = KnownWorld(wall=wall)
    mission = FixedGoalMission(GOAL, MovementMode.PLANNED)
    astar, tick_astar = flight(world, mission=mission)
    straight, tick_straight = flight(world, planner=StraightLinePlanner(), mission=mission)
    commands = tick_astar(0)
    straight_commands = tick_straight(0)

    assert astar.navigation_result.status is NavigationStatus.FOLLOWING
    np.testing.assert_array_equal(astar.navigation_result.route[[0, -1]], [START, GOAL])
    state = astar.define_message_for_all()
    assert state.goal == tuple(GOAL)
    assert state.navigation_status is NavigationStatus.FOLLOWING
    assert state.navigation_target == tuple(astar.navigation_result.motion.target)
    assert commands["forward"] > 0
    if wall:
        assert abs(astar.navigation_result.route[:, 1]).max() > 35
        assert straight.navigation_result.status is NavigationStatus.BLOCKED
        assert straight.navigation_result.route is None
        assert straight_commands == dict(forward=0.0, lateral=0.0, rotation=0.0, grasper=0)
    else:
        assert straight.navigation_result.status is NavigationStatus.FOLLOWING
        np.testing.assert_array_equal(straight.navigation_result.route, [START, GOAL])
        assert straight_commands["forward"] > 0


def test_route_reused_then_replanned_on_new_goal(flight):
    planner = CountingStraightLinePlanner()
    class ChangingMission:
        goal = GOAL

        def update(self, drone):
            return MissionIntent(self.goal, MovementMode.PLANNED)

    mission = ChangingMission()
    drone, tick = flight(KnownWorld(), mission=mission, planner=planner)
    tick(0)
    initial_route = drone.navigation_result.route
    tick(1, position=np.array([-50.0, 0.0]))
    assert drone.navigation_result.route is initial_route
    assert planner.calls == 1

    new_goal = np.array([30.0, 40.0])
    mission.goal = new_goal
    tick(2)
    assert planner.calls == 2
    np.testing.assert_array_equal(drone.navigation_result.route[-1], new_goal)


def test_pickup_blocked_return_and_release(flight):
    planner = CountingStraightLinePlanner()
    world = KnownWorld(wall=True)
    world.wounded = (np.array([-52.0, 0.0]),)

    class ExactPose:
        def update(self, drone):
            sample = drone.tick_observations
            if sample.yaw is None:
                return None
            return StateEstimate(sample.position, sample.yaw, sample.velocity)

    drone, tick = flight(world, planner=planner, localisation=ExactPose())

    assert tick(0)["grasper"] == 1
    assert drone.parts.mission.active_mission is MissionType.VICTIM_PICKUP
    assert planner.calls == 0  # Close approach requests direct movement.

    commands = tick(1, position=GOAL, holding=True)
    assert drone.parts.mission.active_mission is MissionType.VICTIM_RESCUE
    assert drone.intent.mode is MovementMode.PLANNED
    assert drone.navigation_result.status is NavigationStatus.BLOCKED
    assert commands == dict(forward=0.0, lateral=0.0, rotation=0.0, grasper=1)
    assert tick(2, position=GOAL, holding=True)["grasper"] == 1
    assert planner.calls == 1

    assert tick(3, position=GOAL, holding=True, yaw=None)["grasper"] == 1
    assert drone.pose is None
    detections = (Detection(ObjectKind.RESCUE_CENTER, 15.0, 0.0),)
    assert tick(4, position=GOAL, holding=True, detections=detections)["grasper"] == 1
    assert drone.parts.mission.active_mission is MissionType.VICTIM_RESCUE
    assert drone.intent.mode is MovementMode.DIRECT

    world.wounded = ()
    assert tick(5, position=GOAL)["grasper"] == 0
    assert drone.parts.mission.active_mission is MissionType.RETURN_TO_BASE
    np.testing.assert_array_equal(drone.intent.destination, START)


def test_pickup_retains_target_and_resumes_exploration_on_release(flight):
    class Explorer:
        def candidates(self, world, drone_position):
            return np.array([GOAL])

    world = KnownWorld()
    manager = build_mission_manager(Explorer())
    drone, tick = flight(world, mission=manager, planner=StraightLinePlanner())
    victim = np.array([-45.0, 0.0])
    world.wounded = (victim,)
    tick(0)
    world.wounded = ()
    assert tick(1)["grasper"] == 1
    np.testing.assert_array_equal(drone.intent.destination, victim)
    tick(2, holding=True)
    assert manager.active_mission is MissionType.VICTIM_RESCUE
    assert tick(3)["grasper"] == 0
    assert manager.active_mission is MissionType.EXPLORATION
    np.testing.assert_array_equal(drone.intent.destination, GOAL)


def test_victim_preempts_return_and_another_can_be_picked_up_on_release(flight):
    world = KnownWorld()
    drone, tick = flight(world)
    tick(0)
    np.testing.assert_array_equal(drone.intent.destination, START)
    assert drone.parts.mission.active_mission is MissionType.RETURN_TO_BASE
    world.wounded = (GOAL,)
    tick(1)
    assert drone.parts.mission.active_mission is MissionType.VICTIM_PICKUP
    tick(2, holding=True)
    world.wounded = (START,)
    assert tick(3)["grasper"] == 1
    assert drone.parts.mission.active_mission is MissionType.VICTIM_PICKUP
    np.testing.assert_array_equal(drone.intent.destination, START)


@pytest.mark.parametrize("at_home", [False, True])
def test_return_without_victims_rechecks_once_per_frontier_revision(flight, at_home):
    class RefreshingWorld(KnownWorld):
        revision = 1

        def update(self, drone):
            return WorldView(self.grid, frontier_revision=self.revision)

    class Explorer:
        def __init__(self):
            self.checks = []

        def candidates(self, world, drone_position):
            self.checks.append(world.frontier_revision)
            if world.frontier_revision == 1:
                return np.array([GOAL])
            if world.frontier_revision == 4:
                return np.array([[0.0, 60.0]])
            return np.empty((0, 2))

    class ExactPose:
        def update(self, drone):
            return StateEstimate(drone.tick_observations.position, 0.0, np.zeros(2))

    world, explorer = RefreshingWorld(), Explorer()
    manager = build_mission_manager(explorer)
    drone, tick = flight(world, mission=manager, localisation=ExactPose(), planner=StraightLinePlanner())
    tick(0)
    np.testing.assert_array_equal(drone.intent.destination, GOAL)
    world.revision = 2
    tick(1, position=GOAL)
    assert manager.active_mission is MissionType.RETURN_TO_BASE
    np.testing.assert_array_equal(drone.intent.destination, START)

    position = START if at_home else GOAL
    tick(2, position=position)
    world.revision = 3
    tick(3, position=position)
    tick(4, position=position)
    assert manager.active_mission is MissionType.RETURN_TO_BASE
    assert explorer.checks == [1, 2, 3]
    np.testing.assert_array_equal(drone.intent.destination, START)

    world.revision = 4
    tick(5, position=position)
    assert manager.active_mission is MissionType.EXPLORATION
    assert explorer.checks == [1, 2, 3, 4]
    np.testing.assert_array_equal(drone.intent.destination, [0.0, 60.0])


def test_selection_policy_can_override_victim_priority(flight):
    class StayHome:
        def select(self, context, active, status=None):
            return MissionType.RETURN_TO_BASE

    class UnusedExplorer:
        def candidates(self, world, drone_position):
            pytest.fail("The selected mission should not request frontiers")

    world = KnownWorld()
    world.wounded = (GOAL,)
    manager = build_mission_manager(UnusedExplorer(), selection_policy=StayHome())
    drone, tick = flight(world, mission=manager)
    assert tick(0)["grasper"] == 0
    tick(1)
    assert manager.active_mission is MissionType.RETURN_TO_BASE
    np.testing.assert_array_equal(drone.intent.destination, START)


def test_real_world_and_estimator_handle_missing_and_valid_observations(monkeypatch):
    monkeypatch.setattr(DroneAbstract, "__init__", init_drone_without_simulator)
    drone = RescueDrone(build_components=lambda size: build_components(size, debug_plot=False))
    drone.read_observations = lambda: Observations(0, None, None, None, None, None)
    assert drone.control()["forward"] == 0.0
    assert drone.pose is None
    assert drone.world.frontiers is None

    drone.read_observations = lambda: Observations(
        1, START, 0.0, np.zeros(2), np.array([10.0]), np.array([0.0]),
        (Detection(ObjectKind.WOUNDED, 10.0, 0.0),),
    )
    assert drone.control()["grasper"] == 1
    x, y, _ = drone.world.grid.world_to_grid(-50.0, 0.0)
    assert drone.world.grid.classify_cells()[x, y] == OccupancyGrid.OCCUPIED
    np.testing.assert_allclose(drone.intent.destination, [-50.0, 0.0])
    state = drone.define_message_for_all()
    assert state.mission is MissionType.VICTIM_PICKUP
    np.testing.assert_allclose(state.wounded, [[-50.0, 0.0]])


def test_visualization_consumes_results_from_straight_line_planner(flight, monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda **kwargs: None)
    drone, tick = flight(
        KnownWorld(), planner=StraightLinePlanner(),
        mission=FixedGoalMission(GOAL, MovementMode.PLANNED),
    )
    tick(0)
    debug = DebugDraw()
    figure = debug.plot_occupancy_grid(drone)
    try:
        cost_axes = figure.axes[1]
        route_plot = cost_axes.lines[0]
        offset = np.array([drone.world.grid.width // 2, drone.world.grid.height // 2])
        np.testing.assert_array_equal(np.column_stack(route_plot.get_data()), [START + offset, GOAL + offset])

        result = drone.navigation_result
        cost_image = cost_axes.images[0]
        np.testing.assert_array_equal(cost_image.get_array(), result.cell_costs.T)
        speed_markers = cost_axes.collections[-1]
        np.testing.assert_array_equal(speed_markers.get_array(), [w.velocity for w in result.waypoints])
        np.testing.assert_array_equal(
            speed_markers.get_offsets(),
            np.asarray([(w.x, w.y) for w in result.waypoints]) + offset,
        )
        assert speed_markers.get_array()[-1] == 0

        graded_costs = result.cell_costs.copy()
        graded_costs[:3, 0] = [0, 5, 13]
        drone.navigation_result = replace(result, cell_costs=graded_costs)
        assert debug.plot_occupancy_grid(drone) is figure
        assert cost_image.get_array().mask[0, 0]
        np.testing.assert_array_equal(cost_image.get_array()[0, 1:3], [5, 13])
        assert cost_image.get_clim() == (1, 13)

        drone.navigation_result = NavigationResult()
        debug.plot_occupancy_grid(drone)
        assert cost_image.get_array().mask.all()
        assert len(speed_markers.get_offsets()) == 0
    finally:
        plt.close(figure)


def test_frontier_mission_requests_planned_movement(flight):
    class FrontierWorld(KnownWorld):
        def update(self, drone):
            return WorldView(self.grid, self.grid.frontier_mask(), 1)

    frontier_world = FrontierWorld(half_observed=True)
    planner = CountingStraightLinePlanner()
    drone, tick = flight(frontier_world, planner=planner)
    tick(0)

    assert drone.intent.mode is MovementMode.PLANNED
    assert drone.intent.destination is not None
    assert drone.intent.candidates.shape == (1, 2)
    assert planner.calls == 1
    assert drone.navigation_result.status is NavigationStatus.FOLLOWING
