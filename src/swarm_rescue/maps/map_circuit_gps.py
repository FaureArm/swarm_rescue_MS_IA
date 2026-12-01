"""
Cartes 2 à 5 du protocole (REPERE_PROTOCOLE_6_CARTES,
REPERE_CORPUS_SANS_ARENE : version « 5 cartes », sans l'arène ouverte).

1. MapCarte2Couloir      : couloir entre mur extérieur (bordure) et mur
                           intérieur (îlot), aucune zone sans GPS.
2. MapCouloirSansGps     : couloir (comme la carte 2) plus une ou plusieurs
                           zones sans GPS, positions et tailles réglables.
                           C'est la même classe pour les cartes 3, 4 et 5 :
                           seule la liste des rectangles sans GPS change.

Protocole sur chaque carte : tour 1 avec arrêt réel dans chaque checkpoint,
tour 2 en continu. Le drone est piloté sur sa position réelle (debug
uniquement), donc le chemin ne dépend d'aucun zone sans GPS.
"""

import math
from typing import List, Tuple

from swarm_rescue.simulation.elements.normal_wall import NormalWall
from swarm_rescue.simulation.elements.sensor_disablers import NoGpsZone
from swarm_rescue.simulation.gui_map.closed_playground import ClosedPlayground
from swarm_rescue.simulation.gui_map.map_abstract import MapAbstract
from swarm_rescue.simulation.utils.misc_data import MiscData


class MapCircuitBase(MapAbstract):
    """Base commune : une carte, un drone qui suit un circuit de checkpoints."""

    def __init__(self, drone_type, *, size_area, duree_steps, duree_secondes,
                 zone_taille, protocole, seed=None, use_shaders=None):
        super().__init__(drone_type, seed=seed)
        self._size_area = (int(size_area[0]), int(size_area[1]))
        self._number_drones = 1
        self._number_wounded_persons = 0
        self._max_timestep_limit = int(duree_steps)
        self._max_walltime_limit = float(duree_secondes)
        self._use_shaders = use_shaders

        self.zone_taille = float(zone_taille)
        self.protocole = dict(protocole)
        self.zones: List[Tuple[float, float]] = []
        self.depart: Tuple[float, float] = (0.0, 0.0)
        # rectangles (cx, cy, largeur, hauteur) pour l'affichage matplotlib
        self.rectangles_murs: List[Tuple[float, float, float, float]] = []
        # [((cx, cy), (largeur, hauteur))] des zones sans GPS, si présentes
        self.zones_sans_gps: List[Tuple[Tuple[float, float],
                                        Tuple[float, float]]] = []

    def _creer_playground(self):
        raise NotImplementedError

    def _ajouter_decor(self):
        pass

    def _installer_drone(self):
        c0 = self.zones[0]
        cap = math.atan2(c0[1] - self.depart[1], c0[0] - self.depart[0])
        misc = MiscData(size_area=self._size_area,
                        number_drones=1,
                        max_timestep_limit=self._max_timestep_limit,
                        max_walltime_limit=self._max_walltime_limit)
        drone = self._drone_type(identifier=0, misc_data=misc,
                                 zones=self.zones,
                                 zone_taille=self.zone_taille,
                                 **self.protocole)
        self._drones.append(drone)
        self._playground.add(drone, (self.depart, float(cap)))


class MapCouloirBase(MapCircuitBase):
    """
    Cartes 2 à 5 : couloir entre le mur extérieur (bordure de l'arène) et un
    mur intérieur (îlot rectangulaire). `ecart_murs` fixe l'écart entre les
    deux murs quand `taille_ilot` n'est pas imposée ; `centre_ilot` déplace
    le mur intérieur, ce qui modifie l'agencement du couloir.
    """

    def __init__(self, drone_type, *,
                 size_area=(1400, 800),
                 ecart_murs=150.0,
                 centre_ilot=(0.0, 0.0),
                 taille_ilot=None,
                 epaisseur_mur=10,
                 zone_taille=80.0,
                 duree_steps=2000,
                 duree_secondes=600.0,
                 protocole=None,
                 seed=None,
                 use_shaders=None):
        super().__init__(drone_type, size_area=size_area,
                         duree_steps=duree_steps,
                         duree_secondes=duree_secondes,
                         zone_taille=zone_taille,
                         protocole=protocole or {},
                         seed=seed, use_shaders=use_shaders)

        largeur, hauteur = self._size_area
        t = float(epaisseur_mur)
        e = float(ecart_murs)
        self.epaisseur_mur = t
        # demi-dimensions de la face interne des murs extérieurs
        self.demi_ext = (largeur / 2 - t, hauteur / 2 - t)
        cx, cy = float(centre_ilot[0]), float(centre_ilot[1])
        if taille_ilot is None:
            demi_ilot = (self.demi_ext[0] - e, self.demi_ext[1] - e)
        else:
            demi_ilot = (float(taille_ilot[0]) / 2, float(taille_ilot[1]) / 2)
        self.centre_ilot = (cx, cy)
        self.demi_ilot = demi_ilot
        # écarts effectifs horizontaux / verticaux (faces internes)
        self.ecart_effectif = (self.demi_ext[0] - demi_ilot[0],
                               self.demi_ext[1] - demi_ilot[1])

        # checkpoints : milieux du couloir à chaque coin (moyenne coin ext /
        # coin îlot) : les 4 coins du rectangle, dans l'ordre du parcours
        coins_ext = [(-self.demi_ext[0], -self.demi_ext[1]),
                     (-self.demi_ext[0], self.demi_ext[1]),
                     (self.demi_ext[0], self.demi_ext[1]),
                     (self.demi_ext[0], -self.demi_ext[1])]
        coins_ilot = [(cx - demi_ilot[0], cy - demi_ilot[1]),
                      (cx - demi_ilot[0], cy + demi_ilot[1]),
                      (cx + demi_ilot[0], cy + demi_ilot[1]),
                      (cx + demi_ilot[0], cy - demi_ilot[1])]
        self.zones = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                      for a, b in zip(coins_ext, coins_ilot)]
        # départ : milieu du couloir bas (côté bas du rectangle)
        self.depart = (cx / 2,
                       (coins_ext[0][1] + coins_ilot[0][1]) / 2)

        self._playground = self._creer_playground()
        self._ajouter_decor()
        self._installer_drone()

    def _creer_playground(self):
        return ClosedPlayground(size=self._size_area,
                                border_thickness=int(self.epaisseur_mur),
                                seed=self._seed,
                                use_shaders=self._use_shaders)

    def _ajouter_decor(self):
        # mur intérieur : 4 segments sur le rectangle extérieur de l'îlot
        t = self.epaisseur_mur
        cx, cy = self.centre_ilot
        w, h = self.demi_ilot
        x1 = cx - w + t / 2
        x2 = cx + w - t / 2
        y1 = cy - h + t / 2
        y2 = cy + h - t / 2
        segments = [((x1, y1), (x2, y1)),
                    ((x2, y1), (x2, y2)),
                    ((x2, y2), (x1, y2)),
                    ((x1, y2), (x1, y1))]
        for debut, fin in segments:
            mur = NormalWall(pos_start=debut, pos_end=fin,
                             wall_thickness=int(t))
            self._playground.add(mur, mur.wall_coordinates)

        # pour l'affichage matplotlib : mur extérieur puis îlot
        self.rectangles_murs = [
            (0.0, 0.0,
             2 * (self.demi_ext[0] + t), 2 * (self.demi_ext[1] + t)),
            (cx, cy, 2 * w, 2 * h),
        ]


class MapCarte2Couloir(MapCouloirBase):
    """Carte 2 : couloir entre mur intérieur et mur extérieur, sans zone."""
    pass  # toute la géométrie est dans MapCouloirBase


class MapCouloirSansGps(MapCouloirBase):
    """
    Couloir (comme la carte 2) plus une ou plusieurs zones sans GPS. C'est la
    classe des cartes 3, 4 et 5 ; seule la liste `no_gps` change :

    - carte 3 : une zone couvrant toute la longueur d'un côté du rectangle ;
    - carte 4 : une zone couvrant toute la largeur d'un côté du rectangle ;
    - carte 5 : une longueur + les deux largeurs (le côté du départ garde le
      GPS et le compas : le drone y démarre, puis vole tout le tour du
      rectangle sans GPS).

    `no_gps` : liste de rectangles ((cx, cy), (largeur, hauteur)) ; None ou
    liste vide => aucune zone sans GPS (comportement de la carte 2).
    """

    def __init__(self, drone_type, *, no_gps=None, **kwargs):
        self._no_gps = no_gps
        super().__init__(drone_type, **kwargs)

    def _ajouter_decor(self):
        super()._ajouter_decor()
        for centre, taille in (self._no_gps or []):
            zone = NoGpsZone(size=(int(taille[0]), int(taille[1])))
            position = ((float(centre[0]), float(centre[1])), 0)
            self._playground.add(zone, position)
            self.zones_sans_gps.append(((float(centre[0]), float(centre[1])),
                                        (float(taille[0]), float(taille[1]))))
