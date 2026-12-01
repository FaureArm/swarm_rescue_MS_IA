import numpy as np

from swarm_rescue.solutions.data_types import MissionDecision, Activity, Waypoint, MotionReference

# PM TODO : Armand's algorithm 
from swarm_rescue.solutions.mapper import LidarMapper
from swarm_rescue.solutions.explorer import Explorer

# PM TODO : Aristide's algorithm 
from swarm_rescue.solutions.mapper_aristide import Mapper_Aristide
from swarm_rescue.solutions.explorer_aristide import Explorer_Aristide

from swarm_rescue.solutions.path_follower import PathFollower
from swarm_rescue.solutions.navigation import Navigator
from swarm_rescue.solutions.localisation import MeasuredState, SemanticState

# PM TODO : Armand's algorithm 
EXPLORATION_THRESHOLD = 35.0 # exploration threshold
APPROACHING_THRESHOLD = 200.0 # approaching rescue center threshold
DROPPING_THRESHOLD = 75.0 # dropping wounded person threshold
MIN_CLUSTER_SIZE = 50
MIN_DISTANCE = 50.0

class Mission:
    def __init__(self, goal = None):
        self.goal = goal

class GlobalPlanner:
    def __init__(self):
        # Always init in exploration mode
        self.mission = ExplorationMission()

    # PM TODO : add missions and args with new configurations
    # such as : EscortMission(Mission) - drones exploring by pair (1 Explore and 1 Escort) to identify kill zone for example
    # has_received_leader_ping: bool - get keep-alive signal from the escort leader (monitor kill-zone)

    def update_mission(self, 
                       rescue_center_position: tuple,
                       semantic_state: SemanticState,
                       has_graspered_wounded: bool):
        """Compute the current drone task regarding some informations from the drone,
         and the current mission
        """
        # PM TODO : Update with further mission types
        if isinstance(self.mission, ExplorationMission) and semantic_state.has_found_wounded and not has_graspered_wounded:
            self.mission = RescueMission(semantic_state.wounded_position_list[0])

        elif isinstance(self.mission, RescueMission) and has_graspered_wounded:
            self.mission = DropMission(rescue_center_position)

        elif isinstance(self.mission, DropMission) and not has_graspered_wounded:
            self.mission = ExplorationMission()

        # elif isinstance(self.mission, ResumingExplorationMission) and self.mission.is_resume:
        #     self.mission = ExplorationMission()

        return True

    def decide(self, 
               estimator:MeasuredState, 
               semantic_state:SemanticState, 

               # PM TODO : Armand's mapper algorithm 
               mapper:LidarMapper,
               explorer:Explorer,
               navigator:Navigator,

               # PM TODO : Aristide's algorithm 
               mapper_aristide:Mapper_Aristide,
               explorer_aristide:Explorer_Aristide,

               path_follower:PathFollower,
               distances, angles) -> MissionDecision:
        
        """Call child method, depending on the affected mission
        """
        
        return self.mission.decide(estimator, 
                                   semantic_state, 

                                   # PM TODO : Armand's mapper algorithm 
                                   mapper,
                                   explorer,
                                   navigator,

                                   # PM TODO : Aristide's algorithm 
                                   mapper_aristide,
                                   explorer_aristide,

                                   path_follower, 
                                   distances, angles)



class ExplorationMission(Mission):
    """Refresh exploration goals when frontiers change or the goal is reached."""
    def __init__(self):
        self.goal = None
        self.motion_reference = None

    def update_goal(self, 
                    estimator:MeasuredState, 
                    path_follower:PathFollower) -> MotionReference:
        
        return path_follower.update(estimator)

    
    def decide(self, 
               estimator:MeasuredState, 
               semantic_state:SemanticState, # useless here

               # PM TODO : Armand's mapper algorithm 
               mapper:LidarMapper,
               explorer:Explorer,
               navigator:Navigator,

                # PM TODO : Aristide's algorithm 
                mapper_aristide:Mapper_Aristide,
                explorer_aristide:Explorer_Aristide,

                path_follower:PathFollower,
                distances, angles) -> MissionDecision:

        if estimator.position_ is None or path_follower is None:
            return MissionDecision(None, 0, Activity.EXPLORING)

        if explorer_aristide._track_progress(estimator.position_, estimator.yaw_):
            return MissionDecision(None, 0, Activity.EXPLORING)
        
        next_point = None
        next_point_list = explorer_aristide.select_exploration_waypoint(distances, angles)

        if len(next_point_list) > 0:
            next_point = next_point_list[0]

            path_follower.set_path(path=[Waypoint(next_point[0], next_point[1], 20, None),],
                                    lookahead=80.0,
                                    gain=0.05,
                                    max_pos=5.0,
                                    max_vel=5,)
            
            self.motion_reference = self.update_goal(estimator, path_follower)

        return MissionDecision(self.motion_reference, 0, Activity.EXPLORING)


    
class RescueMission(Mission):
    """Initialized with a wounded position."""
    def __init__(self, goal = None):
        self.goal = goal 

    def update_goal(self, 
                    semantic_state:SemanticState) -> MotionReference:
        """Update goal for a moving wounded
        """
        
        if(len(semantic_state.wounded_position_list) > 0):
            semantic_state.saved_wounded_position = semantic_state.wounded_position_list.pop(-1)
            self.goal = semantic_state.saved_wounded_position

        # PM TODO : set speed to None when approaching wounded
        # to use the previous PD controller method
        motion_reference = MotionReference(self.goal, None, None)
        
        return motion_reference
            
    def decide(self, 
               estimator:MeasuredState, # useless here
               semantic_state:SemanticState, 

               # PM TODO : Armand's mapper algorithm 
               mapper:LidarMapper,
               explorer:Explorer,
               navigator:Navigator,
        
               # PM TODO : Aristide's algorithm 
               mapper_aristide:Mapper_Aristide,
               explorer_aristide:Explorer_Aristide,
               path_follower:PathFollower, # useless here
               distances, angles) -> MissionDecision:

        """Always set grasper to 1 when rescuing
        """
        motion_reference = self.update_goal(semantic_state)
            
        return MissionDecision(motion_reference, 1, Activity.GRASPING_WOUNDED)


    
class DropMission(Mission):
    """Initialized with the rescue center position."""
    def __init__(self, goal = None):
        self.goal = goal
        self.is_first_mission = True
        self.route_requested = False
        self.approach_target = None
    
    def decide(self, 
               estimator:MeasuredState, # useless here
               semantic_state:SemanticState, 

               # PM TODO : Armand's mapper algorithm 
               mapper:LidarMapper,
               explorer:Explorer,
               navigator:Navigator,
        
               # PM TODO : Aristide's algorithm 
               mapper_aristide:Mapper_Aristide,
               explorer_aristide:Explorer_Aristide,
               path_follower:PathFollower, # useless here
               distances, angles) -> MissionDecision:

        """_summary_

        Args:
            estimator (MeasuredState): _description_
            semantic_state (SemanticState): _description_
            mapper (LidarMapper): _description_

        Returns:
            MissionDecision: _description_
        """
        if self.goal is None:
            self.goal = semantic_state.rescue_center_position

        position = estimator.position_

        if position is None or self.goal is None:
            return MissionDecision(None, 1, Activity.SEARCHING_RESCUE_CENTER)

        distance = np.linalg.norm(self.goal - position)

        # PM TODO : Once approaching the rescue zone, disable A* path planner
        # fly directly to the rescue center in the basic way
        # first contact with rescue center
        if self.approach_target is not None or distance < APPROACHING_THRESHOLD:
            if self.approach_target is None:
                navigator.clear()
                # bug fix: we apply an offset of 15 pxl
                # in the direction the drone is taking
                # we calculate the vector and multiply it
                offset = 15.0 * (self.goal - position) / max(distance, 1.0)
                self.approach_target = self.goal + offset
            return MissionDecision(MotionReference(self.approach_target, None, None),1,Activity.DROPPING_AT_RESCUE_CENTER)

        elif distance < DROPPING_THRESHOLD:
            navigator.clear()
            return MissionDecision(MotionReference(self.goal, None, None), 0, Activity.DROPPING_AT_RESCUE_CENTER)
        
        if not self.route_requested:
            
            # PM TODO : get back to the spawn position through A* path
            # not rescue center to avoid out of cleared bounds position for A*
            loaded = navigator.set_goal(mapper.occupancy_grid_, position, estimator.spawn_position)            
            self.route_requested = True

            if not loaded:
                print("No A* route to the rescue center")
                self.route_requested = False
                # PM TODO : if fail to compute path, back to exploring to fall back again in RescueMode
                return MissionDecision(MotionReference(position, None, None), 1, Activity.EXPLORING)

        return MissionDecision(navigator.update(estimator), 1, Activity.SEARCHING_RESCUE_CENTER)



class StandBy(Mission):
    """Stop the drone at its last position."""

    def decide(self, 
               estimator:MeasuredState,
               semantic_state:SemanticState, 

               # PM TODO : Armand's mapper algorithm 
               mapper:LidarMapper,
               explorer:Explorer,
               navigator:Navigator,
        
               # PM TODO : Aristide's algorithm 
               mapper_aristide:Mapper_Aristide,
               explorer_aristide:Explorer_Aristide,
               path_follower:PathFollower,
               distances, angles) -> MissionDecision:
        """Always set grasper to 1 when rescuing
        """
        return MissionDecision(MotionReference(estimator.position_, None, None), 0, Activity.STAND_BY)


class ResumingExplorationMission(Mission):
    """Refresh exploration goals when frontiers change or the goal is reached."""
    def __init__(self):
        self.goal = None
        self.motion_reference = None
        self.route_requested = False
        self.is_resume = False

    def update_goal(self, 
                    estimator:MeasuredState, 
                    path_follower:PathFollower) -> MotionReference:
        
        return path_follower.update(estimator)

    def decide(self, 
               estimator:MeasuredState, 
               semantic_state:SemanticState, # useless here

               # PM TODO : Armand's mapper algorithm 
               mapper:LidarMapper,
               explorer:Explorer,
               navigator:Navigator,

                # PM TODO : Aristide's algorithm 
                mapper_aristide:Mapper_Aristide,
                explorer_aristide:Explorer_Aristide,

                path_follower:PathFollower,
                distances, angles) -> MissionDecision:

        if estimator.position_ is None or path_follower is None:
            return MissionDecision(None, 0, Activity.EXPLORING)

        # PM TODO : Aristide's algorithm 
        # Retour d'un secours : l'explorateur reprend là où il s'était arrêté.
        if not self.is_resume:
            explorer_aristide.resume()

        # PM TODO : to remove when drone cooperation will be implemented
        if semantic_state.saved_wounded_position is not None:
            position_to_reach = semantic_state.saved_wounded_position

            # PM TODO : flag to swtich from resuming to exploration in planner./update_mission
            self.is_resume = np.linalg.norm(position_to_reach - estimator.position_) < EXPLORATION_THRESHOLD

            if not self.route_requested:
                # PM TODO : Armand's algorithm 
                # PM TODO : get back to the last exploring position through A* path
                loaded = navigator.set_goal(mapper.occupancy_grid_, estimator.position_, position_to_reach)            
                self.route_requested = True

                if not loaded:
                    print("No A* route to the rescue center")
                    self.route_requested = False
                    # PM TODO : if fail to compute path, drone is in clearance zone of the rescue center
                    # back to spawn position first and then
                    return MissionDecision(MotionReference(position_to_reach, None, None), 1, Activity.EXPLORING)
                
                #position_to_reach = semantic_state.wounded_position_list.clear()
                
                return MissionDecision(navigator.update(estimator), 1, Activity.EXPLORING)
            
        # PM TODO : default cases
            return MissionDecision(MotionReference(position_to_reach, None, None), 1, Activity.EXPLORING)

        return MissionDecision(MotionReference(estimator.spawn_position, None, None), 1, Activity.EXPLORING)