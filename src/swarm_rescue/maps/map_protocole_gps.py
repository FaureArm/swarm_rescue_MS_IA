"""map_protocole_gps : les trois cartes du protocole « debruiteur GPS ».

Arbitrairement : arene 1500 x 700, origine au centre.

Carte 1 : ``MapRectangleOuvert``
    Arene OUVERTE (aucun mur, pattern OpenPlayground de l'experience
    « lignes droites »). Le drone fait le tour du rectangle defini par
    les waypoints (et les zones carrees autour), definis par
    l'utilisateur via ``drone_kwargs``.

Carte 2 : ``MapCouloir``
    Meme protocole, mais le rectangle est delimite par un mur interieur
    (le pave central, 4 NormalWalls) et un mur exterieur (les murs de
    bordure de ClosedPlayground). Le drone circule dans le couloir
    entre les deux. L'ECART entre les deux murs est defini par un seul
    parametre ``corridor_gap`` : le pave central (bordure - gap), la
    ligne de vol (mediane du couloir) et le point de depart en sont
    deduits. Par defaut : gap 240 px -> pave +/-(510, 110), ligne de
    vol +/-(630, 230).

Carte 3 : ``MapCouloirNoGps``
    Carte 2 + une ``NoGpsZone`` qui couvre la moitie du rectangle. La
    position et la taille de la zone sont reglables par l'utilisateur
    (parametres ``no_gps_center`` et ``no_gps_size``), defaut : la
    moitie gauche de l'arene.

Dans les trois cartes, UN seul drone (le harness ``MyDroneZoneWaypoints``
ou une sous-classe Kalman), position de depart FIXE (pas de rng) pour
que la trajectoire ne depende que du bruit des capteurs au seed donne.
Pas de rescue center, de return area ni de personne a secourir : carte
d'experience, pas de score d'exploration.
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


class _MapProtocoleBase(MapAbstract):
    """Socle commun des trois cartes : une arene, un drone, zero mission.

    Sous-classes : definir ``PLAYGROUND_CLASS`` (OpenPlayground ou
    ClosedPlayground), ``DRONE_START_POS`` et au besoin surcharger
    ``_add_obstacles`` (murs interieurs, NoGpsZone).
    """

    SIZE_AREA = (1500, 700)
    MAX_TIMESTEP_LIMIT = 4000   # 2 tours (stop + fly) ; large marge
    MAX_WALLTIME_LIMIT = 900    # secondes max

    PLAYGROUND_CLASS = ClosedPlayground
    DRONE_START_POS = ((-500.0, 0.0), 0.0)   # ((x, y), cap)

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
        # uniquement du bruit des capteurs, comparable entre variantes
        self._drones_pos = [self.DRONE_START_POS]

        # arene (ouverte ou fermee selon la sous-classe) + obstacles
        self._playground = self.PLAYGROUND_CLASS(
            size=self._size_area,
            use_shaders=use_shaders,
            seed=self.seed,
        )
        self._add_obstacles()

        # PAS de rescue center / return area / wounded persons ici.

        # POSITION DU DRONE
        misc_data = MiscData(
            size_area=self._size_area,
            number_drones=self._number_drones,
            max_timestep_limit=self._max_timestep_limit,
            max_walltime_limit=self._max_walltime_limit,
        )
        drone = drone_type(identifier=0, misc_data=misc_data,
                           **self._drone_kwargs)
        self._drones.append(drone)
        self._playground.add(drone, self._drones_pos[0])

    def _add_obstacles(self):
        """Hook : murs interieurs / zones, a surcharger."""


class MapRectangleOuvert(_MapProtocoleBase):
    """Carte 1 : arene ouverte 1500 x 700, zero mur.

    Le tour de rectangle (waypoints + zones) est defini par
    ``drone_kwargs`` : c'est l'utilisateur qui choisit les coins.
    """

    PLAYGROUND_CLASS = OpenPlayground
    DRONE_START_POS = ((-500.0, 0.0), 0.0)


class MapCouloir(_MapProtocoleBase):
    """Carte 2 : le rectangle est delimite par un mur interieur et exterieur.

    Mur exterieur : les 4 murs de bordure de l'arene (+/-(750, 350)).
    Mur interieur : le pave central (4 NormalWalls). L'ECART entre les
    deux murs est le parametre ``corridor_gap`` ; tout en est deduit :
        pave central : demi-tailles = bordure - corridor_gap
        ligne de vol : mediane du couloir = bordure - corridor_gap / 2
        depart       : sur la mediane du couloir du bas, cote droit
    Defaut gap = 240 px -> pave +/-(510, 110), mediane +/-(630, 230).

    Le depart est cote droit (cote GPS) pour que les filtres
    s'initialisent avant un eventuel blackout (utile pour la carte 3).
    """

    PLAYGROUND_CLASS = ClosedPlayground
    DEFAULT_CORRIDOR_GAP = 240.0   # ecart mur interieur / exterieur (px)

    def __init__(
        self,
        drone_type: Type[DroneAbstract],
        zones_config: tuple = (),
        use_shaders: Optional[bool] = None,
        seed: Optional[int] = None,
        drone_kwargs: Optional[dict] = None,
        corridor_gap: Optional[float] = None,
    ):
        self.corridor_gap = (self.DEFAULT_CORRIDOR_GAP if corridor_gap is None
                             else float(corridor_gap))
        super().__init__(drone_type, zones_config,
                         use_shaders=use_shaders, seed=seed,
                         drone_kwargs=drone_kwargs)

    @property
    def inner_rect(self):
        """Demi-largeur/hauteur du pave central, deduites de l'ecart."""
        half_w = self.SIZE_AREA[0] / 2 - self.corridor_gap
        half_h = self.SIZE_AREA[1] / 2 - self.corridor_gap
        return (half_w, half_h)

    @property
    def DRONE_START_POS(self):
        """Depart sur la mediane du couloir du bas, cote droit (GPS)."""
        med_y = self.SIZE_AREA[1] / 2 - self.corridor_gap / 2
        return ((400.0, -med_y), 0.0)

    def _add_obstacles(self):
        """Mur interieur : le pave central (rectangle ferme de 4 murs)."""
        hx, hy = self.inner_rect
        corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        for (x1, y1), (x2, y2) in zip(corners, corners[1:] + corners[:1]):
            wall = NormalWall(pos_start=(x1, y1), pos_end=(x2, y2))
            self._playground.add(wall, wall.wall_coordinates)


class MapCouloirNoGps(MapCouloir):
    """Carte 3 : carte 2 + NoGpsZone sur la moitie du rectangle.

    Parametres (nommes) :
        corridor_gap  : ecart entre le mur interieur et le mur
            exterieur (px), defaut 240 (cf. ``MapCouloir``).
        no_gps_center : centre (x, y) de la zone sans GPS (px). Defaut :
            (-375, 0), soit la moitie GAUCHE de l'arene.
        no_gps_size   : taille (largeur, hauteur) de la zone (px).
            Defaut : (750, 700).

    La zone coupe la ligne de vol en deux : les coins gauches
    (x negatif) sont dans le blackout, les coins droits ont du GPS.
    Le drone entre et sort du blackout a chaque tour, sur des
    troncons droits : c'est le scenario de test du debruiteur.
    """

    DEFAULT_NO_GPS_CENTER = (-375.0, 0.0)
    DEFAULT_NO_GPS_SIZE = (750.0, 700.0)

    def __init__(
        self,
        drone_type: Type[DroneAbstract],
        zones_config: tuple = (),
        use_shaders: Optional[bool] = None,
        seed: Optional[int] = None,
        drone_kwargs: Optional[dict] = None,
        corridor_gap: Optional[float] = None,
        no_gps_center: Optional[tuple] = None,
        no_gps_size: Optional[tuple] = None,
    ):
        self.no_gps_center = (self.DEFAULT_NO_GPS_CENTER if no_gps_center is None
                              else tuple(float(v) for v in no_gps_center))
        self.no_gps_size = (self.DEFAULT_NO_GPS_SIZE if no_gps_size is None
                            else tuple(float(v) for v in no_gps_size))
        super().__init__(drone_type, zones_config,
                         use_shaders=use_shaders, seed=seed,
                         drone_kwargs=drone_kwargs,
                         corridor_gap=corridor_gap)

    def _add_obstacles(self):
        """Pave central (carte 2) + zone sans GPS (moitie du rectangle)."""
        super()._add_obstacles()
        zone = NoGpsZone(size=self.no_gps_size)
        self._playground.add(zone, ((self.no_gps_center[0], self.no_gps_center[1]), 0))


def main():
    """Lancement direct : les trois cartes a la chaine (drone Kalman)."""
    from swarm_rescue.simulation.gui_map.gui_sr import GuiSR
    from swarm_rescue.solutions.my_drone_kalman_zone import MyDroneKalmanZone

    common = dict(
        zone_half_size=60.0,
        nb_laps=2,
        lap_modes=["stop", "fly"],   # etape 1 (arrets) puis etape 2 (continu)
        v_max=25.0,                  # seuil de vitesse du protocole (px/pas)
    )

    runs = [
        ("Carte 1 : rectangle ouvert", MapRectangleOuvert,
         dict(waypoints=[(-600.0, -270.0), (600.0, -270.0),
                         (600.0, 270.0), (-600.0, 270.0)], **common), {}),
        ("Carte 2 : couloir avec murs", MapCouloir,
         dict(waypoints=[(-630.0, -230.0), (630.0, -230.0),
                         (630.0, 230.0), (-630.0, 230.0)], **common),
         dict(corridor_gap=240.0)),
        ("Carte 3 : couloir + zone sans GPS", MapCouloirNoGps,
         dict(waypoints=[(-630.0, -230.0), (630.0, -230.0),
                         (630.0, 230.0), (-630.0, 230.0)], **common),
         dict(corridor_gap=240.0,
              no_gps_center=(-375.0, 0.0), no_gps_size=(750.0, 700.0))),
    ]

    for title, map_cls, drone_kw, map_kw in runs:
        the_map = map_cls(drone_type=MyDroneKalmanZone, seed=42,
                          drone_kwargs=drone_kw, **map_kw)
        gui = GuiSR(the_map=the_map, use_mouse_measure=True)
        gui.set_caption(f"Protocole debruiteur GPS : {title}")
        gui.run()


if __name__ == "__main__":
    main()
