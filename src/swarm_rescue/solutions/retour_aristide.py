"""Retour en arrière "Aristide" : rejoue à l'envers les points découverts par le drone.

Le drone connaît, pour chaque pièce explorée (``PathNode``), son point d'entrée,
son centre et la porte par laquelle il est entré (``incoming``). Le chemin
d'aller est donc, pièce après pièce :

    centre précédent -> point intérieur -> porte -> point d'entrée -> centre

Le point intérieur et le point d'entrée sont alignés sur l'axe de la porte, de
part et d'autre du mur. Chaque segment a déjà été parcouru, donc il est libre
d'obstacles. Le retour suit ces mêmes points dans l'ordre inverse, en droite
ligne, sans planification A* : les portes étroites (que la carte de navigation
juge infranchissables à cause de sa marge de sécurité) sont traversées par leur
centre, avec une tolérance serrée pour ne pas couper le coin d'un montant.

``Retour_Aristide`` ne pilote pas le drone : ``update`` renvoie la liste des
points restant à parcourir.
"""

import math
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    from swarm_rescue.solutions.explorer_aristide import PathNode

Point = Tuple[float, float]
TaggedPoint = Tuple[Point, float]


class Retour_Aristide:
    ROOM_TOLERANCE = 30.0
    DOOR_TOLERANCE = 15.0
    DOOR_CLEARANCE = 40.0
    MIN_POINT_SPACING = 1.0

    def __init__(self):
        self.points: List[Point] = []
        self.tolerances: List[float] = []

    # ------------------------------------------------------------------
    # Construction des chemins
    # ------------------------------------------------------------------
    @classmethod
    def _forward(cls, node: Optional["PathNode"],
                 stop: Optional["PathNode"] = None) -> List[TaggedPoint]:
        chain: List["PathNode"] = []
        current = node
        while current is not None and current is not stop:
            chain.append(current)
            current = current.previous
        chain.reverse()

        tagged: List[TaggedPoint] = []
        if stop is not None:
            tagged.append((stop.centre if stop.centre is not None else stop.entry,
                           cls.ROOM_TOLERANCE))
        for room in chain:
            if room.incoming is not None:
                door = room.incoming
                inner = (door.centre[0] - door.outward[0] * cls.DOOR_CLEARANCE,
                         door.centre[1] - door.outward[1] * cls.DOOR_CLEARANCE)
                tagged.append((inner, cls.DOOR_TOLERANCE))
                tagged.append((door.centre, cls.DOOR_TOLERANCE))
                tagged.append((room.entry, cls.DOOR_TOLERANCE))
            else:
                tagged.append((room.entry, cls.ROOM_TOLERANCE))
            if room.centre is not None:
                tagged.append((room.centre, cls.ROOM_TOLERANCE))
        return cls._deduplicate(tagged)

    @classmethod
    def _deduplicate(cls, tagged: List[TaggedPoint]) -> List[TaggedPoint]:
        unique: List[TaggedPoint] = []
        for point, tolerance in tagged:
            if not unique or math.dist(point, unique[-1][0]) >= cls.MIN_POINT_SPACING:
                unique.append((point, tolerance))
        return unique

    @classmethod
    def forward_points(cls, node: Optional["PathNode"],
                       stop: Optional["PathNode"] = None) -> List[Point]:
        """Points découverts dans l'ordre de l'aller, du départ (ou du centre de
        ``stop``) jusqu'à la pièce ``node`` incluse."""
        return [point for point, _ in cls._forward(node, stop)]

    @classmethod
    def return_points(cls, node: Optional["PathNode"],
                      stop: Optional["PathNode"] = None) -> List[Point]:
        """Points à parcourir de ``node`` jusqu'au départ, ou jusqu'au centre de
        ``stop`` (pièce ancêtre) si elle est donnée."""
        return cls.forward_points(node, stop)[::-1]

    # ------------------------------------------------------------------
    # Suivi du retour
    # ------------------------------------------------------------------
    def start(self, node: Optional["PathNode"],
              stop: Optional["PathNode"] = None) -> None:
        """Démarre le retour de ``node`` vers le départ (ou le centre de ``stop``)."""
        tagged = self._forward(node, stop)[::-1]
        self.points = [point for point, _ in tagged]
        self.tolerances = [tolerance for _, tolerance in tagged]

    def start_forward(self, node: Optional["PathNode"], position: Point,
                      last_position: Point) -> None:
        """Démarre un aller vers ``last_position`` en suivant les points
        découverts, à partir du point le plus proche de ``position``."""
        tagged = self._forward(node) + [(last_position, self.ROOM_TOLERANCE)]
        nearest = min(range(len(tagged)),
                      key=lambda index: math.dist(position, tagged[index][0]))
        tagged = tagged[nearest:]
        self.points = [point for point, _ in tagged]
        self.tolerances = [tolerance for _, tolerance in tagged]

    def update(self, position: Point) -> List[Point]:
        """Retire les points atteints et renvoie ceux qui restent à parcourir
        (liste vide quand le retour est terminé)."""
        while self.points and math.dist(position, self.points[0]) < self.tolerances[0]:
            self.points.pop(0)
            self.tolerances.pop(0)
        return list(self.points)

    @property
    def is_done(self) -> bool:
        return not self.points
