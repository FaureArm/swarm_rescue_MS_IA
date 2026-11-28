import numpy as np

from swarm_rescue.solutions.data_types import MissionDecision, Activity, Waypoint, MotionReference
        # PM TODO : Armand's algorithm 
from swarm_rescue.solutions.mapper import LidarMapper
from swarm_rescue.solutions.explorer import Explorer
        # PM TODO : Aristide's algorithm 
from swarm_rescue.solutions.mapper_aristide import Mapper_Aristide
from swarm_rescue.solutions.explorer_aristide import Explorer_Aristide
from swarm_rescue.solutions.path_follower import PathFollower
from swarm_rescue.solutions.localisation import MeasuredState, SemanticState

EXPLORATION_THRESHOLD = 35.0 # exploration threshold
APPROACHING_THRESHOLD = 100.0 # exploration threshold
RESCUE_THRESHOLD = 10.0 # rescue threshold
MIN_CLUSTER_SIZE = 50
MIN_DISTANCE = 50.0

class Mission:
    def __init__(self, goal = None):
        self.goal = goal

class GlobalPlanner:
    def __init__(self):
        # PM always init in exploration mode
        self.mission = ExplorationMission()

    # PM : TODO add missions and args with new configurations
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

        return True

    def decide(self, 
               estimator:MeasuredState, 
               semantic_state:SemanticState, 
        # PM TODO : Armand's mapper algorithm 
            #    mapper:LidarMapper,
            #    explorer:Explorer,
        # PM TODO : Aristide's algorithm 
                 mapper:Mapper_Aristide,
                 explorer:Explorer_Aristide,
               path_follower:PathFollower,
               distances, angles) -> MissionDecision:
        """Call child method, depending on the affected mission
        """
        
        return self.mission.decide(estimator, 
                                   semantic_state, 
                                   mapper,
                                   explorer,
                                   path_follower, distances, angles)



class ExplorationMission(Mission):
    """Refresh exploration goals when frontiers change or the goal is reached."""
    def __init__(self):
        self.goal = None
        self.motion_reference = None
        self.resumed = False
        # # PM TODO: to remove once the exploration system is plugged
        # self.exploration_path = [(20, -180),(-50, -180),(-50, 170),(-310, 170),(-310, -180),]
        # self.index = -1

    def update_goal(self, 
                    estimator:MeasuredState, 
                    path_follower:PathFollower) -> MotionReference:
        
        return path_follower.update(estimator)

    
    def decide(self, 
               estimator:MeasuredState, 
               semantic_state:SemanticState, # useless here
        # PM TODO : Armand's mapper algorithm 
            #    mapper:LidarMapper,
            #    explorer:Explorer,
        # PM TODO : Aristide's algorithm 
                 mapper:Mapper_Aristide,
                 explorer:Explorer_Aristide,
               path_follower:PathFollower,
               distances, angles) -> MissionDecision:

        if estimator.position_ is None or path_follower is None:
            return MissionDecision(None, 0, Activity.EXPLORING)

        if not self.resumed:
            # Retour d'un secours : l'explorateur reprend là où il s'était arrêté.
            explorer.resume()
            self.resumed = True

        # PM TODO : Aristide's algorithm 
        if explorer._track_progress(estimator.position_, estimator.yaw_):
            return MissionDecision(None, 0, Activity.EXPLORING)
        

        next_point = None
        next_point_list = explorer.select_exploration_waypoint(distances, angles)

            # PM TODO : explorer entry point - switch mapper to explorer


        # # PM TODO : Armand's algorithm 
        # need_waypoint_update = (
        #     self.goal is not None
        #     and np.linalg.norm(self.goal - estimator.position_) < EXPLORATION_THRESHOLD
        # )
        # 
        # if self.goal is None or need_waypoint_update:
        #     next_point = explorer.select_exploration_waypoint(estimator.position_)




        # PM TODO : Aristide's algorithm 
        if len(next_point_list) > 0:
            # print("tutu", next_point_list)
            next_point = next_point_list[0]

        if len(next_point_list) > 0:
            path_follower.set_path(path=[Waypoint(next_point[0], next_point[1], 20, None),],
                                    lookahead=80.0,
                                    gain=0.05,
                                    max_pos=5.0,
                                    max_vel=10,)

        # # # PM TODO : Armand's algorithm 
        #     self.motion_reference = self.update_goal(estimator, path_follower)

            self.motion_reference = self.update_goal(estimator, path_follower)

            # self.goal = self.motion_reference.target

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
            self.goal = semantic_state.wounded_position_list[-1]

        # PM TODO : set speed to None when approaching wounded
        # to use the previous PD controller method
        motion_reference = MotionReference(self.goal, None, None)
        
        return motion_reference
            
    def decide(self, 
               estimator:MeasuredState, # useless here
               semantic_state:SemanticState, 
        # PM TODO : Armand's mapper algorithm 
            #    mapper:LidarMapper,
            #    explorer:Explorer,
        # PM TODO : Aristide's algorithm 
                 mapper:Mapper_Aristide,
                 explorer:Explorer_Aristide,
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

    def update_goal(self, estimator:MeasuredState, 
        # PM TODO : Armand's mapper algorithm 
                #    mapper:LidarMapper,
                #    explorer:Explorer,
        # PM TODO : Aristide's algorithm 
                    mapper:Mapper_Aristide,
                    explorer:Explorer_Aristide,
                    path_follower:PathFollower) -> tuple:
        """_summary_

        Args:
            position (_type_): _description_
            mapper (LidarMapper): _description_

        Returns:
            tuple: _description_
        """
        # PM TODO: to remove once the navigation system is plugged
        
        # check if a path has been given
        if not path_follower.has_path:
            # follow the past journey in reverse mode 
            # to come back to the spawn point
            path = []
            for waypoint in explorer.journey[::-1]:
                path.append(Waypoint(waypoint[0], waypoint[1], 20, None))

                path_follower.set_path(path=path,
                                    lookahead=80.0,
                                    gain=0.05,
                                    max_pos=5.0,
                                    max_vel=10,)
        
        return path_follower.update(estimator)
    
    
    def decide(self, 
               estimator:MeasuredState,
               semantic_state:SemanticState, # useless here
    # PM TODO : Armand's mapper algorithm 
            #    mapper:LidarMapper,
            #    explorer:Explorer,
    # PM TODO : Aristide's algorithm 
                mapper:Mapper_Aristide,
                explorer:Explorer_Aristide,
                path_follower:PathFollower,
                distances, angles) -> MissionDecision:
        """_summary_

        Args:
            estimator (MeasuredState): _description_
            semantic_state (SemanticState): _description_
            mapper (LidarMapper): _description_

        Returns:
            MissionDecision: _description_
        """
        # PM TODO : trick to set a new path
        # there must be a better way
        if self.is_first_mission:
            path_follower.has_path = False
            self.is_first_mission = False

        if estimator.position_ is None:
            return MissionDecision(None, 1, Activity.SEARCHING_RESCUE_CENTER)
    
        motion_reference = self.update_goal(estimator, mapper, explorer, path_follower)

        # PM: different reaching thresholds between waypoints and rescue center
        approaching_rescue_center = (
            self.goal is not None
            and np.linalg.norm(self.goal - estimator.position_) < APPROACHING_THRESHOLD
        )

        rescue_center_reached = (
            self.goal is not None
            and np.linalg.norm(self.goal - estimator.position_) < EXPLORATION_THRESHOLD
        )

        # first contact with rescue center
        if approaching_rescue_center:
            return MissionDecision(motion_reference, 1, Activity.DROPPING_AT_RESCUE_CENTER)

        elif rescue_center_reached:
            return MissionDecision(motion_reference, 0, Activity.DROPPING_AT_RESCUE_CENTER)
        
        return MissionDecision(motion_reference, 1, Activity.SEARCHING_RESCUE_CENTER)



        
class StandBy(Mission):
    """Stop the drone at its last position."""

    def decide(self, 
               estimator:MeasuredState,
               semantic_state:SemanticState, # useless here
    # PM TODO : Armand's mapper algorithm 
            #    mapper:LidarMapper,
            #    explorer:Explorer,
    # PM TODO : Aristide's algorithm 
                mapper:Mapper_Aristide,
                explorer:Explorer_Aristide,
                path_follower:PathFollower,
                distances, angles) -> MissionDecision:
        """Always set grasper to 1 when rescuing
        """
        return MissionDecision(MotionReference(estimator.position_, None, None), 0, Activity.STAND_BY)

