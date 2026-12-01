"""map_open_arena : arene ouverte 1500 x 700 pour l'experience « lignes droites ».

Carte d'experience, sans score d'exploration : elle met en scene UN
seul drone (le harness ``MyDroneZoneWaypoints`` ou une sous-classe
comme ``MyDroneKalmanZone``) au centre d'une grande arene ouverte,
sans AUCUN mur. Le drone vole de waypoint en waypoint et ne risque
donc aucune collision de bord : ce sont des lignes droites pures, la
MSE en mouvement peut y etre mesuree.

Deux classes :

``OpenPlayground``
    Hérite de ``ClosedPlayground`` en neutralisant ``_walls_creation``
    (methode qui, normalement, ajoute les 4 murs de bordure). C'est le
    pattern officiel pour une carte sans murs : on garde tout le reste
    de ``ClosedPlayground`` (fond, interactions/collisions, UIDs
    reproductibles via ``seed``).

``MapOpenArena``
    Une ``MapAbstract`` minimale : une seule arene, un seul drone au
    centre ((0, 0)), pas de rescue center, de return area ni de
    personne a secourir. Le parametre ``drone_kwargs`` transmet la
    configuration du harness (waypoints, zone_half_size, nb_laps).

Pour enrichir la carte (meme logique que map_test_special_zones.py /
map_intermediate_01.py) :
- remettre les 4 murs de bordure : remplacer ``OpenPlayground`` par
  ``ClosedPlayground`` dans ``__init__`` ;
- murs interieurs : cf. ``walls_intermediate_map_1.py``
  (``add_walls`` / ``add_boxes``) puis
  ``self._playground.add(le_mur, ((x, y), angle))`` ;
- zone sans GPS : ``from swarm_rescue.simulation.elements.sensor_disablers
  import NoGpsZone`` puis ``self._playground.add(NoGpsZone(size=(l, h)),
  ((x, y), 0))``. Sur cette carte de test on l'ajoute
  inconditionnellement, pas via ``zones_config`` (mecanisme reserve
  au mode evaluation).
"""

import sys
import pathlib
from typing import Optional, Type

# Idem cartes officielles : permet aussi le lancement direct depuis la racine.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.gui_map.closed_playground import ClosedPlayground
from swarm_rescue.simulation.gui_map.map_abstract import MapAbstract
from swarm_rescue.simulation.utils.misc_data import MiscData
from swarm_rescue.simulation.elements.normal_wall import NormalWall
from swarm_rescue.simulation.elements.sensor_disablers import NoGpsZone


class OpenPlayground(ClosedPlayground):
    """Un ClosedPlayground sans ses 4 murs de bordure.

    ``_walls_creation`` est neutralise (aucun mur) ; tout le reste
    (fond, interactions, seed/UIDs) vient de ClosedPlayground.
    """

    def _walls_creation(self, border_thickness: int) -> None:
        """Neutralise la creation des murs de bordure : arene ouverte."""


class MapOpenArena(MapAbstract):
    """Grande arene ouverte 1500 x 700, un drone au centre, zero mur.

    Parametres :
        drone_type : classe du drone (harness waypoints ou sous-classe
            Kalman) ;
        zones_config : conserve pour l'API MapAbstract (inutilise ici) ;
        use_shaders : rendu OpenGL, autodetecte si None ;
        seed : rend le bruit des capteurs ET les UIDs du playground
            reproductibles (meme trajet entre deux variantes de filtre) ;
        drone_kwargs : kwargs transmis au drone (ex. waypoints,
            zone_half_size, nb_laps).

    Limites : MAX_TIMESTEP_LIMIT pas de simulation max et
    MAX_WALLTIME_LIMIT secondes max. En console (Q) la carte ne rend
    pas la main avant une limite ; en headless c'est toujours le cas.
    Un run de 2 tours du rectangle par defaut prend ~1000 pas.
    """

    SIZE_AREA = (1500, 700)  # arene ouverte de l'experience
    MAX_TIMESTEP_LIMIT = 1500  # pas de simulation max (2 tours ~ 1000 pas)
    MAX_WALLTIME_LIMIT = 300  # secondes max

    DRONE_START_POS = ((-500, 0.0), 0.0)  # centre de la carte, cap fixe

    def __init__(
        self,
        drone_type: Type[DroneAbstract],
        zones_config: tuple = (),
        use_shaders: Optional[bool] = None,
        seed: Optional[int] = None,
        drone_kwargs: Optional[dict] = None,
    ):
        super().__init__(drone_type, zones_config, seed=seed)
        self._drone_kwargs = dict(drone_kwargs) if drone_kwargs else {}

        # PARAMETRES CARTE
        self._size_area = self.SIZE_AREA
        self._max_timestep_limit = self.MAX_TIMESTEP_LIMIT
        self._max_walltime_limit = self.MAX_WALLTIME_LIMIT

        self._number_drones = 1
        self._drones = []
        # position de depart FIXE (pas de rng) : la trajectoire depend
        # uniquement du bruit des capteurs, et reste comparable entre
        # deux variantes de filtre au meme seed
        self._drones_pos = [self.DRONE_START_POS]

        # arene OUVERTE : OpenPlayground (aucun mur, pas de bordure)
        self._playground = ClosedPlayground(
            size=self._size_area,
            use_shaders=use_shaders,
            seed=self.seed,
        )

        self._no_gps_zone = NoGpsZone(size=(200, 140))
        self._playground.add(self._no_gps_zone, ((0.0, -270.0), 0))

        # PAS de rescue center / return area / wounded persons ici :
        # carte d'experience, le drone ne fait que voler son circuit.

        # POSITION DU DRONE
        misc_data = MiscData(
            size_area=self._size_area,
            number_drones=self._number_drones,
            max_timestep_limit=self._max_timestep_limit,
            max_walltime_limit=self._max_walltime_limit,
        )
        drone = drone_type(identifier=0, misc_data=misc_data, **self._drone_kwargs)
        self._drones.append(drone)
        self._playground.add(drone, self._drones_pos[0])


def main():
    """Lancement direct (carte seule, harness waypoints par defaut)."""
    from swarm_rescue.simulation.gui_map.gui_sr import GuiSR
    from swarm_rescue.solutions.my_drone_zone_waypoints import MyDroneZoneWaypoints

    the_map = MapOpenArena(
        drone_type=MyDroneZoneWaypoints,
        seed=42,
        drone_kwargs={
            "waypoints": [
                (-600.0, -270.0),
                (600.0, -270.0),
                (600.0, 270.0),
                (-600.0, 270.0),
            ],
            "zone_half_size": 60.0,
            "nb_laps": 2,
        },
    )
    gui = GuiSR(the_map=the_map, use_mouse_measure=True)
    gui.set_caption("MapOpenArena : experience lignes droites")
    gui.run()


if __name__ == "__main__":
    main()
