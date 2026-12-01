import numpy as np
from swarm_rescue.solutions.kalman import KalmanFusion
from swarm_rescue.simulation.ray_sensors.drone_semantic_sensor import DroneSemanticSensor
from .scan_matching_estimator import ScanMatchingEstimator, StateEstimate


class MeasuredState:
    def __init__(self):
        self._kf = KalmanFusion()
        self._scan_matching = ScanMatchingEstimator()
        self.spawn_position = None
        self.position_ = None
        self.yaw_ = None
        self.velocity_ = np.zeros(2)
        # PM TODO: dead-reckoning
        self.next_goal = None
        self.last_command = None


    # PM TODO: dead-reckoning
    def update_kinematics_with_command(self, last_command):
        forward = last_command["forward"]
        lateral = last_command["lateral"]

        cosine, sine = np.cos(self.yaw_), np.sin(self.yaw_)

        ux = forward * cosine - lateral * sine
        uy = forward * sine + lateral * cosine

        self.position_[0] = self.position_[0] + ux
        self.position_[1] = self.position_[1] + uy


    # PM TODO: dead-reckoning
    def dead_reckoning(self, time_step):
        # print(self.last_command)
        self.update_kinematics_with_command(self.last_command)
        # self.position_ = self.position_ + self.yaw_ * self.velocity_ * time_step


    def update_estimate( self, time_step, position, yaw, velocity, ranges, angles, *, odometry):
        """Store the GPS, compass and velocity readings for this tick."""

        # estimate position purely based on latest thrusts commands
        # to be used in case we genuinely have nothing around us (walls/GPS)
        if position is None and yaw is None and velocity is None:
            self.dead_reckoning(time_step)
            position_estimate = None
        else:
            # estimate pos with kf
            kalman_position = self._kf.step(position, velocity)
            position_estimate = None

            # checks
            # we do this to avoid wrongfull re-anchoring
            # of our scan matching in case of loss of GPS
            if (
                kalman_position is not None
                and position is not None
                and np.shape(position) == (2,)
                and np.isfinite(position).all()
                and yaw is not None
                and np.isfinite(yaw)
            ):
                # hold our important info in a simple data struct
                # pose is initially set as our kalmanf estimator as a fallback
                position_estimate = StateEstimate(kalman_position, float(yaw), self._kf.velocity())

        # we try scan matching
        # if we dont have a pos_estimate, 
        # it simply returns none
        estimate = self._scan_matching.update(
                                ranges=ranges,
                                angles=angles,
                                odometry=odometry,
                                position_estimate=position_estimate,
                            )

        # fallback if couldnt apply scan matching
        # fallback to kf if GPS available
        if estimate is None:
            self.position_ = self.yaw_ = self.velocity_ = None
            return False
        self.position_, self.yaw_, self.velocity_ = estimate

        # keep in memory spawn position at init
        # to be able to easily come back to finish point
        if self.spawn_position is None:
            self.spawn_position = self.position_
        return True


class SemanticState:
    def __init__(self):
        self.has_found_wounded = False
        self.wounded_position_list = []
        self.rescue_center_position = None
        self.rescue_center_distance = None
        self.saved_wounded_position = None

        self.WOUNDED_DETECTION_THRESHOLD = 160

    def compute_POI_position(self, estimator:MeasuredState, semantic_data) -> tuple:
        """_summary_

        Args:
            estimator (MeasuredState): _description_
            semantic_data (_type_): _description_

        Returns:
            tuple: _description_
        """
        
        POI_position = np.array([estimator.position_[0] + semantic_data.distance * np.cos(estimator.yaw_ + semantic_data.angle), 
                                estimator.position_[1] + semantic_data.distance * np.sin(estimator.yaw_ + semantic_data.angle)])
        
        return POI_position

    def update_semantic(self, estimator:MeasuredState, semantic_data_table, has_grasped_wounded:bool):
        """
        According to his state, the Drone will move
        toward a wounded person or the rescue center
        """
        self.wounded_position_list = []

        if semantic_data_table is not None:
            for semantic_data in semantic_data_table:

                # If a wounded person is detected
                if (semantic_data.entity_type == DroneSemanticSensor.TypeEntity.WOUNDED_PERSON):

                    # if that's the first time this victim is discovered
                    if not self.has_found_wounded and semantic_data.distance < self.WOUNDED_DETECTION_THRESHOLD:
                        self.has_found_wounded = True

                    wounded_position = self.compute_POI_position(estimator, semantic_data)

                    # PM TODO: IN CASE OF MANY DETECTED VICTIMS
                    # compute a score to affect a spcific victim to a drone 
                    # in case of multiple drone and multiple victim
                    self.wounded_position_list.append(wounded_position)

                elif (semantic_data.entity_type == DroneSemanticSensor.TypeEntity.RESCUE_CENTER and
                      (self.rescue_center_position is None or 
                       semantic_data.distance < self.rescue_center_distance)):
                    self.rescue_center_distance = semantic_data.distance
                    self.rescue_center_position = self.compute_POI_position(estimator, semantic_data)

        # PM: no more wounded identified - back to exploration
        if len(self.wounded_position_list) == 0:
            self.has_found_wounded = False

        return True