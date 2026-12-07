from typing import Optional, Type

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.elements.rescue_center import RescueCenter
from swarm_rescue.simulation.elements.return_area import ReturnArea
from swarm_rescue.simulation.elements.wounded_person import WoundedPerson
from swarm_rescue.simulation.gui_map.closed_playground import ClosedPlayground
from swarm_rescue.simulation.gui_map.map_abstract import MapAbstract
from swarm_rescue.simulation.reporting.evaluation import ZonesConfig
from swarm_rescue.simulation.utils.misc_data import MiscData


class MapTestExploration(MapAbstract):
    """An open room with a shared starting area and two distant victims."""

    def __init__(
        self,
        drone_type: Type[DroneAbstract],
        zones_config: ZonesConfig = (),
        use_shaders: Optional[bool] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(drone_type, zones_config, seed=seed)
        self._size_area = (1000, 600)
        self._max_timestep_limit = 2700
        self._max_walltime_limit = 270

        drone_positions = ((-325, -65), (-325, 0), (-325, 65))
        wounded_positions = ((285, -175), (365, 170))
        self._number_drones = len(drone_positions)
        self._number_wounded_persons = len(wounded_positions)

        playground = ClosedPlayground(
            size=self._size_area,
            use_shaders=use_shaders,
            seed=seed,
        )
        self._playground = playground

        self._return_area = ReturnArea(size=(170, 220))
        playground.add(self._return_area, ((-325, 0), 0))

        rescue_center = RescueCenter(size=(70, 180))
        playground.add(rescue_center, ((-450, 0), 0))

        for position in wounded_positions:
            wounded_person = WoundedPerson(rescue_center=rescue_center)
            playground.add(wounded_person, (position, 0))

        misc_data = MiscData(
            size_area=self._size_area,
            number_drones=self._number_drones,
            max_timestep_limit=self._max_timestep_limit,
            max_walltime_limit=self._max_walltime_limit,
        )
        for identifier, position in enumerate(drone_positions):
            drone = drone_type(identifier=identifier, misc_data=misc_data)
            self._drones.append(drone)
            playground.add(drone, (position, 0))
