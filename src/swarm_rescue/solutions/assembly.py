from collections.abc import Callable
from dataclasses import dataclass, field

from .common import config
from .common.data_types import MissionType
from .communication.communication import Communication
from .communication.drone_communication import DroneCommunication
from .control.controller import Control
from .control.pd import PDController
from .coordination.coordination import DroneCoordination
from .coordination.interface import Coordination
from .localisation.localisation import Localisation
from .localisation.slam.scan_matching_estimator import ScanMatchingEstimator
from .manager.manager import Manager
from .manager.missionManager import MissionManager
from .manager.missionSelection import GeneralistPolicy, MissionSelectionPolicy
from .manager.missions.exploration.exploration import ExplorationMission
from .manager.missions.exploration.explorationPolicy import ExplorationPolicy
from .manager.missions.returnToBase.returnToBase import ReturnToBaseMission
from .manager.missions.victimPickup.victimPickup import VictimPickupMission
from .manager.missions.victimRescue.victimRescue import VictimRescueMission
from .manager.missions.exploration.FrontierExploration import FrontierExplorer
from .mapping.lidarMapper import LidarMapper
from .navigation.global_planner.global_planner import PathPlanner
from .navigation.global_planner.weighted_astar import WeightedAStarPlanner
from .navigation.navigator import Navigation
from .navigation.path_follower.waypoint_follower import PathFollower
from .navigation.path_follower.waypoints import WaypointProfile
from .navigation.route_navigation import Navigator
from .perception.semanticDetection import SemanticTracker
from .visualisation.debug_draw import DebugDraw
from .visualisation.visualisation import Visualization
from .worldModel.interface import World
from .worldModel.worldModel import WorldModel

# Alternative components for manual experiments.
# from .localisation.estimator import MeasuredState
# from .manager.missions.exploration.RoomExplorer import RoomExplorer
# from .navigation.global_planner.Astar import AStarPlanner
# from .navigation.global_planner.grid_astar import GridAStarPlanner
# from .navigation.global_planner.straight_line import StraightLinePlanner


@dataclass(frozen=True)
class DroneComponents:
    localisation: Localisation
    world_model: World
    mission: Manager
    navigator: Navigation
    controller: Control
    visualization: Visualization | None
    communication: Communication = field(default_factory=DroneCommunication)
    coordination: Coordination = field(
        default_factory=lambda: DroneCoordination(config.TASK_MATCH_DISTANCE_PX),
    )


ComponentFactory = Callable[[tuple[int, int] | None], DroneComponents]


def build_mission_manager(
    explorer: ExplorationPolicy, *, selection_policy: MissionSelectionPolicy | None = None,
) -> MissionManager:
    """Create fresh missions for one drone, independently of its selection policy."""
    return MissionManager(
        missions={
            MissionType.EXPLORATION: ExplorationMission(explorer, config.FRONTIER_ARRIVAL_PX),
            MissionType.VICTIM_PICKUP: VictimPickupMission(),
            MissionType.VICTIM_RESCUE: VictimRescueMission(),
            MissionType.RETURN_TO_BASE: ReturnToBaseMission(),
        },
        selection_policy=GeneralistPolicy() if selection_policy is None else selection_policy,
    )


def build_components(
    map_size: tuple[int, int] | None, *, planner: PathPlanner | None = None,
    mission: Manager | None = None, debug_plot: bool = config.DEBUG_PLOT_ENABLED,
    heading_goal: float | None = None,
) -> DroneComponents:
    
    """Build fresh per-drone components after map dimensions are available."""

    ## Planner ##
    if planner is None:
        planner = WeightedAStarPlanner()


    if mission is None:
        explorer = FrontierExplorer(config.MINIMUM_CLUSTER_SIZE, config.MINIMUM_DISTANCE_PX)
        mission = build_mission_manager(explorer)

    ## Localiser ##
    localisation = ScanMatchingEstimator()

    ## Mapper ##
    mapper = LidarMapper(
        map_size=map_size if map_size is not None else config.DEFAULT_MAP_SIZE,
        frontier_update_interval=config.FRONTIER_UPDATE_INTERVAL,
    )

    ## Semantic ##
    tracker = SemanticTracker()

    ## World ##
    world_model = WorldModel(mapper, tracker)

    ## Path follower ##
    path_follower = PathFollower()

    ## Waypoints structure ##
    waypoint_profile = WaypointProfile(
        min_speed=config.MIN_PATH_SPEED,
        max_speed=config.MAX_PATH_SPEED,
    )

    ## Navigator ##
    navigator = Navigator(planner, path_follower, waypoint_profile, clearance_px=config.CLEARANCE_PX)

    ## Controller ##
    controller = PDController(heading_goal=heading_goal)
    
    ## Plotting (debug) ##
    visualization = DebugDraw() if debug_plot else None


    ## FINISH ##
    return DroneComponents(
        localisation=localisation,
        world_model=world_model,
        mission=mission,
        navigator=navigator,
        controller=controller,
        visualization=visualization,
    )
