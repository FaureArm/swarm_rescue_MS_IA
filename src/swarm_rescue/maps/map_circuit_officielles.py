"""
Carte 6 du protocole « 6 cartes » (REPERE_PROTOCOLE_6_CARTES) : MapMedium02
officielle du corpus, adaptée au circuit de checkpoints.

La carte garde tout son décor officiel : murs posés par les fonctions du
corpus (`walls_medium_02.add_walls` / `add_boxes`), zone de retour, centre
de secours, blessés, et la NoGpsZone officielle (active par défaut, coupe
GPS + compas). Par rapport à la carte officielle :

- un seul drone, qui suit le protocole (checkpoints, arrêts, tours) ;
- les checkpoints sont quelconques : liste `zones` fournie par l'utilisateur
  (positions, nombre et ordre libres) ;
- départ libre, durée de l'expérience réglable.
"""

from typing import List, Tuple

import swarm_rescue.maps.walls_medium_02 as walls_medium_02
from swarm_rescue.maps.map_circuit_gps import MapCircuitBase
from swarm_rescue.simulation.elements.normal_wall import NormalBox, NormalWall
from swarm_rescue.simulation.elements.rescue_center import RescueCenter
from swarm_rescue.simulation.elements.return_area import ReturnArea
from swarm_rescue.simulation.elements.sensor_disablers import NoGpsZone
from swarm_rescue.simulation.elements.wounded_person import WoundedPerson
from swarm_rescue.simulation.gui_map.closed_playground import ClosedPlayground


class MapCircuitMedium02(MapCircuitBase):
    """Carte 6 : MapMedium02 officielle + circuit de checkpoints libre."""

    def __init__(self, drone_type, *,
                 zones=((370.0, -300.0), (370.0, 230.0),
                        (490.0, 230.0), (490.0, -300.0)),
                 zone_taille=60.0,
                 depart=(430.0, -300.0),
                 no_gps_officielle=True,
                 duree_steps=5000,
                 duree_secondes=1000.0,
                 protocole=None,
                 seed=None,
                 use_shaders=None):
        super().__init__(drone_type, size_area=(1113, 750),
                         duree_steps=duree_steps,
                         duree_secondes=duree_secondes,
                         zone_taille=zone_taille,
                         protocole=protocole or {},
                         seed=seed, use_shaders=use_shaders)
        self.zones = [(float(z[0]), float(z[1])) for z in zones]
        self.depart = (float(depart[0]), float(depart[1]))
        self._no_gps_officielle = bool(no_gps_officielle)

        self._playground = self._creer_playground()
        self._ajouter_decor()
        self._installer_drone()

    def _creer_playground(self):
        # bordure officielle (épaisseur par défaut), comme MapMedium02
        return ClosedPlayground(size=self._size_area,
                                seed=self._seed,
                                use_shaders=self._use_shaders)

    def _ajouter_decor(self):
        # zones officielles (retour + secours) -----------------------------
        self._playground.add(ReturnArea(size=(202, 220)), ((442.0, 140.0), 0))
        centre_secours = RescueCenter(size=(202, 101))
        self._playground.add(centre_secours, ((442.0, 306.0), 0))

        # murs officiels : posés par les fonctions du corpus via des sous-
        # classes « espion » de NormalWall / NormalBox qui enregistrent la
        # géométrie pour l'affichage matplotlib (le comportement physique est
        # strictement celui des classes officielles ; les symboles du module
        # sont restaurés dans le bloc finally).
        enregistres: List[Tuple[float, float, float, float]] = []

        class MurEspion(NormalWall):
            def __init__(self, pos_start, pos_end, **kwargs):
                super().__init__(pos_start=pos_start, pos_end=pos_end, **kwargs)
                epaisseur = getattr(self, "wall_thickness", 6)
                enregistres.append(
                    ((pos_start[0] + pos_end[0]) / 2,
                     (pos_start[1] + pos_end[1]) / 2,
                     abs(pos_end[0] - pos_start[0]) + epaisseur,
                     abs(pos_end[1] - pos_start[1]) + epaisseur))

        class CaisseEspion(NormalBox):
            def __init__(self, up_left_point, width, height, **kwargs):
                super().__init__(up_left_point=up_left_point,
                                 width=width, height=height, **kwargs)
                enregistres.append(
                    (up_left_point[0] + width / 2,
                     up_left_point[1] - height / 2,
                     width, height))

        ancien_mur, ancienne_caisse = (walls_medium_02.NormalWall,
                                        walls_medium_02.NormalBox)
        walls_medium_02.NormalWall = MurEspion
        walls_medium_02.NormalBox = CaisseEspion
        try:
            walls_medium_02.add_walls(self._playground)
            walls_medium_02.add_boxes(self._playground)
        finally:
            walls_medium_02.NormalWall = ancien_mur
            walls_medium_02.NormalBox = ancienne_caisse
        self.rectangles_murs = enregistres

        # NoGpsZone officielle de la carte (coupe GPS + compas dedans) ------
        if self._no_gps_officielle:
            self._playground.add(NoGpsZone(size=(240, 339)),
                                 ((-420.0, -56.0), 0))
            self.zones_sans_gps.append(((-420.0, -56.0), (240.0, 339.0)))

        # blessés officiels (décor : le protocole ne les utilise pas) -------
        for pos in [(-253.0, -180.0), (-491.0, -174.0), (-68.0, -173.0),
                    (-477.0, 173.0), (206.0, 306.0), (-68.0, 309.0)]:
            self._playground.add(WoundedPerson(rescue_center=centre_secours),
                                 (pos, 0))
