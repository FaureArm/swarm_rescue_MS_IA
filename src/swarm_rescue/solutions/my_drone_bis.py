"""Drone d'exploration "drone_bis".

Implémente l'algorithme décrit par l'utilisateur, organisé autour d'une
véritable liste chaînée de points de parcours (``PathNode``) :

1. Le point de départ est enregistré comme premier élément de la liste
   chaînée et ``modeexplore`` est activé.
2. Le drone balaie la pièce courante en zigzag pour délimiter un
   rectangle (mêmes capteurs que ``the_greatest_drone_ever.py`` : lidar
   pour les murs, capteur sémantique pour ignorer personnes/drones).
3. Une fois le rectangle défini, le centre est enregistré dans le nœud
   courant de la liste chaînée ; chaque issue détectée est enregistrée
   comme sortie de ce nœud. Si plus d'une issue est trouvée,
   ``multiple_path`` passe à ``True``.
4. Le drone rejoint la première issue non visitée, la franchit : la
   position obtenue devient le nouveau point de départ (nouveau nœud de
   la liste chaînée, chaîné au précédent) et ``visited`` est activé sur
   le nœud quitté.
5. Les étapes 2 à 4 sont répétées jusqu'à ce que la pièce courante n'ait
   plus d'issue non visitée.
6. Si, à la dernière pièce, ``multiple_path`` est resté à ``False``, le
   drone retourne à son point de départ initial en remontant tous les
   points enregistrés dans la liste chaînée.
   sinon, il remonte jusqu'à la dernière pièce ayant des issues non 
   visitées et continue l'exploration à partir de l'issue non visitée.
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import heapq

from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.ray_sensors.drone_semantic_sensor import DroneSemanticSensor
from swarm_rescue.simulation.utils.constants import (
    FOV_SEMANTIC_SENSOR, MAX_RANGE_LIDAR_SENSOR, RESOLUTION_SEMANTIC_SENSOR,
)
from swarm_rescue.simulation.utils.true_state_guard import true_state_is_allowed
from swarm_rescue.simulation.utils.utils import normalize_angle


logger = logging.getLogger(__name__)
Point = Tuple[float, float]
Cell = Tuple[int, int]
Bounds = Tuple[float, float, float, float]


@dataclass
class Issue:
    """Une issue (ouverture) détectée sur le périmètre d'une pièce."""
    centre: Point
    outward: Point
    visited: bool = False


@dataclass
class PathNode:
    """Élément de la liste chaînée des points de parcours du drone."""
    entry: Point
    previous: Optional["PathNode"] = None
    next: Optional["PathNode"] = None
    incoming: Optional[Issue] = None
    centre: Optional[Point] = None
    issues: List[Issue] = field(default_factory=list)
    bounds: Optional[Bounds] = None
    limits: Tuple[Optional[float], Optional[float],
                  Optional[float], Optional[float]] = (None, None, None, None)
    visited: bool = False


class DroneBis(DroneAbstract):
    CELL = 10.0
    WAYPOINT_TOLERANCE = 30.0
    OBSTACLE_DISTANCE = 20.0
    SLOW_DISTANCE = 200.0
    MAX_SPEED = 20.0
    CROSSING_DISTANCE = 40.0
    SURVEY_INTERVAL = 10
    SURVEY_ROW_SPACING = 10
    MIN_WALL_CELLS = 8
    MIN_EXIT_CELLS = 4
    WALL_CLEAR_SCANS = 3
    WALL_CONFIRM_SCANS = 3
    SURVEY_STUCK_LIMIT = 7
    STALL_STEPS = 20
    STALL_DISTANCE = 5.0
    SEMANTIC_ANGLE_TOLERANCE = math.radians(FOV_SEMANTIC_SENSOR) / (
        RESOLUTION_SEMANTIC_SENSOR - 1
    )
    SEMANTIC_DISTANCE_TOLERANCE = 10.0
    RESCUE_WAIT_TICKS = 50
    RESCUE_GO_BACK_STALL_LIMIT = 3

    def __init__(self, identifier=None, misc_data=None, **kw):
        super().__init__(identifier=identifier, misc_data=misc_data,
                         display_lidar_graph=False, **kw)
        self.estimated_position: Optional[Point] = None
        self.heading: Optional[float] = None
        self.map: Dict[Cell, int] = {}
        self.room_map: Dict[Cell, int] = {}
        self.wall_clear_scans: Dict[Cell, int] = {}
        self.wall_confirm_scans: Dict[Cell, int] = {}
        self.contact_walls: Set[Cell] = set()
        self.room_contact_walls: Set[Cell] = set()
        # Étape 1 : liste chaînée des points de parcours.
        self.path_start: Optional[PathNode] = None
        self.current: Optional[PathNode] = None
        self.active_issue: Optional[Issue] = None
        self.backtrack_target: Optional[PathNode] = None
        # Dernière position estimée de la zone de retour (capteur sémantique).
        self.return_area_sight: Optional[Point] = None
        # Mode secours : vrai tant qu'aucun blessé n'est repéré (exploration),
        # faux dès qu'un blessé est repéré et jusqu'à son dépôt au centre de
        # secours puis le retour au point où il a été trouvé.
        self.exploring = True
        self.rescue_target: Optional[Point] = None
        self.rescue_found_position: Optional[Point] = None
        self.rescue_saved_state: Optional[str] = None
        self.rescue_saved_targets: List[Point] = []
        self.rescue_saved_route: List[Point] = []
        self.rescue_wait_ticks = 0
        self.rescue_go_back_stalls = 0
        # Dernière position estimée du centre de secours, et recherche de
        # celui-ci aux alentours du point de départ lors du retour.
        self.rescue_center_sight: Optional[Point] = None
        self.rescue_search_candidates: List[Point] = []
        self.rescue_search_index = 0
        self.modeexplore = True
        self.multiple_path = False
        self.state = "start"
        self.targets: List[Point] = []
        self.route: List[Point] = []
        self.survey_row = 0
        self.survey_origin_row = 0
        self.survey_direction = 1
        self.survey_row_step = 1
        self.survey_next: Optional[Tuple[int, int, int]] = None
        self.survey_shifting = False
        self.survey_failed: Set[Cell] = set()
        self.survey_tick = 0
        self.survey_stuck = 0
        self.warning: Optional[str] = None
        self.semantic_unavailable = False
        self.exact_position_warned = False
        self.forward_active = False
        self.progress_origin: Optional[Point] = None
        self.progress_heading: Optional[float] = None
        self.progress_ticks = 0
        self.progress_pause = 0

    def define_message_for_all(self):
        # Signal diffusé tant qu'un blessé est porté, pour empêcher les
        # autres drones à moins de 10 px d'en saisir un à leur tour.
        if self.grasped_wounded_persons() and self.estimated_position is not None:
            return ("carrying", self.estimated_position)
        return None

    def _peer_carrying_nearby(self, threshold: float = 10.0) -> bool:
        """Vrai si un autre drone, en train de porter un blessé, a signalé
        une position à moins de ``threshold`` pixels de la nôtre."""
        if self.estimated_position is None:
            return False
        for _, message in self.communicator.received_messages:
            if (isinstance(message, tuple) and len(message) == 2
                    and message[0] == "carrying" and message[1] is not None
                    and math.dist(self.estimated_position, message[1]) <= threshold):
                return True
        return False

    def _warn(self, message: str) -> None:
        if self.warning != message:
            logger.warning("Drone %s: %s", self.identifier, message)
            self.warning = message

    @staticmethod
    def _valid(values) -> bool:
        return values is not None and all(math.isfinite(value) for value in values)

    def _update_pose(self) -> bool:
        gps = self.measured_gps_position()
        compass = self.measured_compass_angle()
        odometer = self.odometer_values()
        valid_gps = self._valid(gps)
        valid_compass = compass is not None and math.isfinite(compass)
        valid_odometer = self._valid(odometer)
        old_heading = self.heading

        if valid_gps and gps is not None:
            if true_state_is_allowed():
                gps = self.true_position()
                if not self.exact_position_warned:
                    logger.warning("Drone %s: position exacte utilisée pour le débogage ; "
                                   "ce mode n'est pas autorisé en compétition",
                                   self.identifier)
                    self.exact_position_warned = True
                if not self._valid(gps):
                    self._warn("position exacte indisponible")
                    return False
            else:
                self.exact_position_warned = False
            self.estimated_position = (float(gps[0]), float(gps[1]))
        elif self.estimated_position is not None and old_heading is not None and valid_odometer:
            distance, relative_angle = odometer[:2]
            angle = old_heading + relative_angle
            self.estimated_position = (
                self.estimated_position[0] + distance * math.cos(angle),
                self.estimated_position[1] + distance * math.sin(angle),
            )
        else:
            self.estimated_position = None

        if valid_compass and compass is not None:
            self.heading = float(compass)
        elif old_heading is not None and valid_odometer:
            self.heading = normalize_angle(old_heading + odometer[2])
        else:
            self.heading = None
        return self.estimated_position is not None and self.heading is not None

    def _cell(self, point: Point) -> Cell:
        return math.floor(point[0] / self.CELL), math.floor(point[1] / self.CELL)

    def _cell_centre(self, cell: Cell) -> Point:
        return ((cell[0] + 0.5) * self.CELL, (cell[1] + 0.5) * self.CELL)

    def _scan(self, distances, angles, position: Point, heading: float, detections) -> None:
        free: Set[Cell] = {self._cell(position)}
        occupied: Set[Cell] = set()
        non_walls: Set[Cell] = set()
        entities = []
        wounded_candidates: List[Tuple[float, Point, float]] = []
        drone_sightings: List[Tuple[float, float]] = []
        rescue_center_seen_now = False
        if detections is not None:
            for data in detections:
                if (data.entity_type in (
                        DroneSemanticSensor.TypeEntity.WOUNDED_PERSON,
                        DroneSemanticSensor.TypeEntity.DRONE,
                        DroneSemanticSensor.TypeEntity.RESCUE_CENTER,
                    ) and math.isfinite(data.angle) and math.isfinite(data.distance)
                        and data.distance > 0):
                    entities.append((data.angle, data.distance))
                    sight_angle = heading + data.angle
                    sight_point = (position[0] + data.distance * math.cos(sight_angle),
                                  position[1] + data.distance * math.sin(sight_angle))
                    if data.entity_type == DroneSemanticSensor.TypeEntity.WOUNDED_PERSON:
                        wounded_candidates.append((data.distance, sight_point, data.angle))
                    elif data.entity_type == DroneSemanticSensor.TypeEntity.DRONE:
                        drone_sightings.append((data.angle, data.distance))
                    elif data.entity_type == DroneSemanticSensor.TypeEntity.RESCUE_CENTER:
                        # Dernière position estimée du centre de secours, pour
                        # pouvoir y déposer précisément un blessé secouru.
                        self.rescue_center_sight = sight_point
                        rescue_center_seen_now = True
                elif (data.entity_type == DroneSemanticSensor.TypeEntity.OTHER
                        and math.isfinite(data.angle) and math.isfinite(data.distance)
                        and data.distance > 0):
                    # La zone de retour ("return area") n'est pas classée dans
                    # un type dédié par le capteur sémantique ; elle apparaît
                    # comme ``OTHER``. On garde sa dernière position estimée
                    # pour y entrer précisément à la fin de l'exploration.
                    angle = heading + data.angle
                    self.return_area_sight = (position[0] + data.distance * math.cos(angle),
                                              position[1] + data.distance * math.sin(angle))
        # Un blessé repéré à la même position qu'un autre drone est déjà pris
        # en charge (ou sur le point de l'être) : on ne tente pas de le saisir
        # soi aussi, sinon plusieurs drones se disputent un seul blessé.
        wounded_sightings: List[Tuple[float, Point]] = [
            (distance, point) for distance, point, sight_angle in wounded_candidates
            if not any(abs(normalize_angle(sight_angle - drone_angle))
                       <= self.SEMANTIC_ANGLE_TOLERANCE
                       and abs(distance - drone_distance) <= self.SEMANTIC_DISTANCE_TOLERANCE
                       for drone_angle, drone_distance in drone_sightings)
        ]
        for distance, relative_angle in zip(distances, angles):
            if not math.isfinite(distance) or not math.isfinite(relative_angle) or distance <= 0:
                continue
            distance = min(float(distance), MAX_RANGE_LIDAR_SENSOR)
            angle = heading + relative_angle
            cos_angle, sin_angle = math.cos(angle), math.sin(angle)
            steps = max(1, math.ceil(distance / (self.CELL / 2)))
            for step in range(steps):
                length = distance * step / steps
                free.add(self._cell((position[0] + length * cos_angle,
                                     position[1] + length * sin_angle)))
            # Une mesure bruitée proche de la portée maximale n'est pas un mur fiable.
            if distance < MAX_RANGE_LIDAR_SENSOR - 10:
                cell = self._cell((position[0] + distance * cos_angle,
                                   position[1] + distance * sin_angle))
                occupied.add(cell)
                # Le capteur sémantique a moins de rayons que le lidar.
                if any(abs(normalize_angle(relative_angle - entity_angle))
                       <= self.SEMANTIC_ANGLE_TOLERANCE
                       and abs(distance - entity_distance) <= self.SEMANTIC_DISTANCE_TOLERANCE
                       for entity_angle, entity_distance in entities):
                    non_walls.add(cell)
        for cell in free - occupied:
            self.map[cell] = 1
            if self.room_map.get(cell) == 255:
                count = self.wall_clear_scans.get(cell, 0) + 1
                if count >= self.WALL_CLEAR_SCANS:
                    self.room_map[cell] = 1
                    self.wall_clear_scans.pop(cell, None)
                else:
                    self.wall_clear_scans[cell] = count
            else:
                self.room_map[cell] = 1
        for cell in occupied:
            if detections is not None and cell in non_walls:
                # Entité sémantique mobile (personne, drone, centre de
                # secours) : elle n'est pas figée comme un obstacle permanent
                # dans la carte de navigation, sinon le drone ne pourrait
                # jamais s'en approcher (notamment pour saisir un blessé).
                self.map[cell] = 1
                self.wall_clear_scans.pop(cell, None)
                continue
            self.map[cell] = 255
            self.wall_clear_scans.pop(cell, None)
            if detections is not None:
                self.room_map[cell] = 255
                # Un mur confirmé plusieurs fois sans correspondance d'entité est
                # protégé des futures erreurs de classification (ex : bruit du
                # capteur sémantique près d'une entité comme le centre de secours).
                count = self.wall_confirm_scans.get(cell, 0) + 1
                if count >= self.WALL_CONFIRM_SCANS:
                    self.room_contact_walls.add(cell)
                    self.wall_confirm_scans.pop(cell, None)
                else:
                    self.wall_confirm_scans[cell] = count
            elif self.room_map.get(cell) == 1:
                del self.room_map[cell]
        removed_wall = False
        for cell in non_walls:
            if cell in self.room_contact_walls:
                continue
            self.wall_clear_scans.pop(cell, None)
            self.wall_confirm_scans.pop(cell, None)
            if self.room_map.pop(cell, None) == 255:
                removed_wall = True
        for cell in self.contact_walls:
            self.map[cell] = 255
        for cell in self.room_contact_walls:
            self.room_map[cell] = 255
        if removed_wall and self.state == "survey" and self.current is not None:
            self.current.limits = (None, None, None, None)
            self.route = []

        if wounded_sightings:
            wounded_sightings.sort(key=lambda sighting: sighting[0])
            nearest = wounded_sightings[0][1]
            if (self.exploring and self.current is not None
                    and not self.grasped_wounded_persons()
                    and not self._peer_carrying_nearby()):
                # Un blessé est repéré pendant l'exploration -> mode secours,
                # sauf si un autre drone tout proche est déjà en train d'en
                # porter un (signal reçu par communication).
                self._start_rescue(nearest, position)
            elif (self.state == "rescue_approach"
                    and (self.rescue_target is None
                         or math.dist(nearest, self.rescue_target) > self.WAYPOINT_TOLERANCE)):
                # Le blessé a un peu bougé : on ajuste la cible d'approche.
                self.rescue_target = nearest
                self._set_targets([nearest])

        if (rescue_center_seen_now and self.state in ("rescue_search", "rescue_deliver")
                and (not self.targets
                     or math.dist(self.rescue_center_sight, self.targets[0]) > self.WAYPOINT_TOLERANCE)):
            # Le centre de secours vient d'être repéré (ou affiné) : on y va
            # directement, ou on ajuste la cible si elle avait déjà été visée.
            # Remarque : on ignore ce repérage tant que l'état est encore
            # "rescue_return" -> le drone doit d'abord rejoindre son point de
            # départ avant de chercher/rejoindre la zone de secours.
            self.state = "rescue_deliver"
            self._set_targets([self.rescue_center_sight])

    def _wall_lines(self, vertical: bool) -> List[float]:
        occupied = [cell for cell, value in self.room_map.items() if value == 255]
        if not occupied:
            return []
        groups: Dict[int, Set[int]] = {}
        for x, y in occupied:
            axis, along = (x, y) if vertical else (y, x)
            for offset in (-1, 0, 1):
                groups.setdefault(axis + offset, set()).add(along)

        def longest_run(points: Set[int]) -> int:
            longest = run = 0
            previous = None
            for point in sorted(points):
                run = run + 1 if previous is not None and point == previous + 1 else 1
                longest = max(longest, run)
                previous = point
            return longest

        candidates = sorted(axis for axis, points in groups.items()
                            if longest_run(points) >= self.MIN_WALL_CELLS)
        clusters: List[List[int]] = []
        for axis in candidates:
            if not clusters or axis > clusters[-1][-1] + 1:
                clusters.append([axis])
            else:
                clusters[-1].append(axis)
        counts: Dict[int, int] = {}
        for x, y in occupied:
            axis = x if vertical else y
            counts[axis] = counts.get(axis, 0) + 1
        return [self.CELL * (max(cluster, key=lambda axis: counts.get(axis, 0)) + 0.5)
                for cluster in clusters]

    def _wall_limits(self, entry: Point) -> Tuple[Optional[float], Optional[float],
                                                 Optional[float], Optional[float]]:
        xs = self._wall_lines(vertical=True)
        ys = self._wall_lines(vertical=False)
        margin = self.CELL
        position = self.estimated_position if self.estimated_position is not None else entry
        left = [x for x in xs if x < min(entry[0], position[0]) - margin]
        right = [x for x in xs if x > max(entry[0], position[0]) + margin]
        bottom = [y for y in ys if y < min(entry[1], position[1]) - margin]
        top = [y for y in ys if y > max(entry[1], position[1]) + margin]
        detected = [max(left) if left else None, max(bottom) if bottom else None,
                    min(right) if right else None, min(top) if top else None]
        if self.current is None or self.current.entry != entry:
            return detected[0], detected[1], detected[2], detected[3]
        if self.current.incoming is not None:
            issue = self.current.incoming
            for index, direction in enumerate((issue.outward[0], issue.outward[1],
                                               -issue.outward[0], -issue.outward[1])):
                if direction > 0:
                    boundary = issue.centre[index % 2]
                    current = detected[index]
                    if current is None:
                        detected[index] = boundary
                    elif index < 2:
                        detected[index] = max(current, boundary)
                    else:
                        detected[index] = min(current, boundary)
        self.current.limits = detected[0], detected[1], detected[2], detected[3]
        return self.current.limits

    def _bounds(self, entry: Point) -> Optional[Bounds]:
        left, bottom, right, top = self._wall_limits(entry)
        if left is None or bottom is None or right is None or top is None:
            return None
        return left, bottom, right, top

    def _perimeter(self, bounds: Bounds) -> Tuple[List[Issue], List[Point]]:
        left, bottom, right, top = bounds
        issues: List[Issue] = []
        unobserved: List[Point] = []
        sides = (
            (True, left, bottom, top, (-1.0, 0.0)),
            (True, right, bottom, top, (1.0, 0.0)),
            (False, bottom, left, right, (0.0, -1.0)),
            (False, top, left, right, (0.0, 1.0)),
        )
        for vertical, fixed, lower, upper, normal in sides:
            fixed_cell = math.floor(fixed / self.CELL)
            first = math.floor(lower / self.CELL) + 2
            last = math.floor(upper / self.CELL) - 1
            opening: List[int] = []

            def finish_opening() -> None:
                if len(opening) >= self.MIN_EXIT_CELLS:
                    along = (opening[0] + opening[-1] + 1) * self.CELL / 2
                    centre = (fixed, along) if vertical else (along, fixed)
                    issues.append(Issue(centre, normal))
                opening.clear()

            for along in range(first, last):
                def at(offset: int) -> Cell:
                    return (fixed_cell + offset, along) if vertical else (along, fixed_cell + offset)

                wall = any(self.room_map.get(at(offset)) == 255 for offset in (-1, 0, 1))
                free = (self.room_map.get(at(-2)) == 1
                        and self.room_map.get(at(0)) == 1
                        and self.room_map.get(at(2)) == 1)
                if not wall and free:
                    opening.append(along)
                else:
                    finish_opening()
                    if not wall:
                        coordinate = (along + 0.5) * self.CELL
                        unobserved.append((fixed, coordinate) if vertical else (coordinate, fixed))
            finish_opening()
        return issues, unobserved

    def _route(self, start: Point, target: Point) -> Optional[List[Point]]:
        source, destination = self._cell(start), self._cell(target)
        if not self._clear_cell(destination):
            return None
        limits = None
        if self.state == "survey" and self.current is not None:
            limits = self._wall_limits(self.current.entry)
        queue = [(0, 0, source)]
        costs = {source: 0}
        previous: Dict[Cell, Cell] = {}
        while queue:
            _, cost, cell = heapq.heappop(queue)
            if cost != costs[cell]:
                continue
            if cell == destination:
                cells = []
                while cell != source:
                    cells.append(cell)
                    cell = previous[cell]
                cells.reverse()
                path = []
                last = source
                direction = None
                for next_cell in cells:
                    step = next_cell[0] - last[0], next_cell[1] - last[1]
                    if direction is not None and step != direction:
                        path.append(self._cell_centre(last))
                    direction = step
                    last = next_cell
                if cells:
                    path.append(self._cell_centre(cells[-1]))
                return path + [target]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbour = cell[0] + dx, cell[1] + dy
                next_cost = cost + 1
                if not self._clear_cell(neighbour) or next_cost >= costs.get(neighbour, math.inf):
                    continue
                if limits is not None:
                    x, y = self._cell_centre(neighbour)
                    left, bottom, right, top = limits
                    if ((left is not None and x <= left + 20)
                            or (right is not None and x >= right - 20)
                            or (bottom is not None and y <= bottom + 20)
                            or (top is not None and y >= top - 20)):
                        continue
                costs[neighbour] = next_cost
                previous[neighbour] = cell
                heuristic = abs(neighbour[0] - destination[0]) + abs(neighbour[1] - destination[1])
                heapq.heappush(queue, (next_cost + heuristic, next_cost, neighbour))
        return None

    def _clear_cell(self, cell: Cell) -> bool:
        if self.map.get(cell) != 1:
            return False
        x, y = cell
        return all(self.map.get((x + dx, y + dy)) != 255
                   for dx in range(-2, 3) for dy in range(-2, 3)
                   if dx * dx + dy * dy <= 4)

    def _set_targets(self, targets: List[Point]) -> None:
        self.targets = targets
        self.route = []

    def _start_survey(self, position: Point) -> None:
        self.survey_row = self._cell(position)[1]
        self.survey_origin_row = self.survey_row
        self.survey_direction = 1
        self.survey_row_step = 1
        self.survey_next = None
        self.survey_shifting = False
        self.survey_failed.clear()
        self.survey_stuck = 0
        self.survey_tick = self.SURVEY_INTERVAL

    def _survey_target(self, position: Point) -> Optional[Point]:
        assert self.current is not None
        left, bottom, right, top = self._wall_limits(self.current.entry)

        def eligible(cell: Cell) -> bool:
            x, y = self._cell_centre(cell)
            return (self.room_map.get(cell) == 1 and cell not in self.survey_failed
                    and self._clear_cell(cell)
                    and (left is None or x > left + 20)
                    and (right is None or x < right - 20)
                    and (bottom is None or y > bottom + 20)
                    and (top is None or y < top - 20))

        def reachable(cells: List[Cell]) -> Optional[Point]:
            for cell in cells:
                target = self._cell_centre(cell)
                if self._route(position, target) is not None:
                    return target
            return None

        if not self.survey_shifting:
            row = [cell for cell in self.room_map
                   if cell[1] == self.survey_row and eligible(cell)
                   and self.survey_direction * (self._cell_centre(cell)[0] - position[0])
                   > self.WAYPOINT_TOLERANCE * 2]
            row.sort(key=lambda cell: self.survey_direction * cell[0], reverse=True)
            target = reachable(row)
            if target is not None:
                return target
            self.survey_shifting = True

        for step in (self.survey_row_step, -1) if self.survey_row_step == 1 else (-1,):
            next_row = (self.survey_row + step * self.SURVEY_ROW_SPACING
                        if step == self.survey_row_step
                        else self.survey_origin_row - self.SURVEY_ROW_SPACING)
            cells = [cell for cell in self.room_map
                     if cell[1] == next_row and eligible(cell)]
            cells.sort(key=lambda cell: abs(self._cell_centre(cell)[0] - position[0]))
            target = reachable(cells)
            if target is not None:
                self.survey_next = (next_row, step, -self.survey_direction)
                return target
        return None

    def _track_progress(self, position: Point, heading: float) -> bool:
        moving = self.forward_active
        self.forward_active = False
        if self.progress_origin is None:
            if moving:
                self.progress_origin = position
                self.progress_heading = heading
            return False
        if math.dist(position, self.progress_origin) >= self.STALL_DISTANCE:
            self.progress_origin = position if moving else None
            self.progress_heading = heading if moving else None
            self.progress_ticks = 0
            self.progress_pause = 0
            return False
        if not moving:
            self.progress_pause += 1
            if self.progress_pause >= 10:
                self.progress_origin = None
                self.progress_heading = None
                self.progress_ticks = 0
                self.progress_pause = 0
            return False
        self.progress_pause = 0
        if (self.progress_heading is not None
                and abs(normalize_angle(heading - self.progress_heading)) > 0.5):
            self.progress_origin = position
            self.progress_heading = heading
            self.progress_ticks = 0
            return False
        self.progress_ticks += 1
        if self.progress_ticks < self.STALL_STEPS:
            return False

        if self.state in ("rescue_approach", "rescue_return", "rescue_deliver"):
            # L'obstacle est très probablement le blessé (ou le centre de
            # secours) lui-même : on ne le marque pas comme un mur et on ne
            # coupe pas le grappin, on relance simplement la tentative.
            self.progress_origin = None
            self.progress_heading = None
            self.progress_ticks = 0
            self.route = []
            return False

        if self.state == "rescue_go_back":
            # Le blessé est déjà déposé ; on ne fige pas un obstacle de
            # sortie du centre de secours comme un mur permanent, et on ne
            # reste jamais bloqué là : après quelques tentatives, on abandonne
            # le retour exact au point de découverte et on reprend
            # l'exploration immédiatement.
            self.progress_origin = None
            self.progress_heading = None
            self.progress_ticks = 0
            self.route = []
            self.rescue_go_back_stalls += 1
            if self.rescue_go_back_stalls >= self.RESCUE_GO_BACK_STALL_LIMIT:
                self._warn("retour au point de découverte bloqué ; reprise de l'exploration")
                self._end_rescue()
                return True
            return False

        # Avance sans changement de position : on considère l'endroit comme un mur.
        distance = self.OBSTACLE_DISTANCE + self.CELL / 2
        wall = self._cell((position[0] + distance * math.cos(heading),
                           position[1] + distance * math.sin(heading)))
        self.contact_walls.add(wall)
        self.room_contact_walls.add(wall)
        self.map[wall] = 255
        self.room_map[wall] = 255
        self.progress_origin = None
        self.progress_heading = None
        self.progress_ticks = 0
        self.route = []
        if self.state == "survey":
            if self.targets:
                self.survey_failed.add(self._cell(self.targets[0]))
            self.targets = []
            self.survey_next = None
        self._warn("aucune progression ; obstacle ajouté à la carte")
        return True

    @staticmethod
    def _stop() -> CommandsDict:
        return {"forward": 0.0, "lateral": 0.0, "rotation": 0.0, "grasper": 0}

    def _navigate(self, position: Point, heading: float, distances, angles) -> CommandsDict:
        while self.targets and math.dist(position, self.targets[0]) < self.WAYPOINT_TOLERANCE:
            if self.state == "survey" and self.survey_next is not None:
                self.survey_row, self.survey_row_step, self.survey_direction = self.survey_next
                self.survey_next = None
                self.survey_shifting = False
            self.targets.pop(0)
            self.route = []
        if not self.targets:
            return self._stop()
        if not self.route:
            route = self._route(position, self.targets[0])
            if route is None:
                self._warn("trajet indisponible dans la carte observée")
                if self.state == "survey":
                    self.survey_failed.add(self._cell(self.targets[0]))
                    self.targets = []
                    self.survey_next = None
                elif self.state == "rescue_go_back":
                    # Le blessé est déjà déposé ; inutile de rester bloqué à
                    # chercher un trajet vers le point de découverte, on
                    # reprend l'exploration tout de suite.
                    self._end_rescue()
                return self._stop()
            self.route = route
        while self.route and math.dist(position, self.route[0]) < self.WAYPOINT_TOLERANCE:
            self.route.pop(0)
        if not self.route:
            return self._stop()
        target = self.route[0]
        direction = math.atan2(target[1] - position[1], target[0] - position[0])
        difference = normalize_angle(direction - heading)
        turning = abs(difference) > 0.2
        # Lors de l'approche finale d'un blessé ou du centre de secours, le
        # lidar les détecte comme un obstacle ordinaire ; il ne faut pas
        # s'arrêter avant le contact nécessaire au grappin ou au dépôt.
        approaching_target = (self.state in ("rescue_approach", "rescue_deliver")
                              and self.targets
                              and math.dist(position, self.targets[0])
                              <= self.OBSTACLE_DISTANCE + self.CELL)
        blocked = not turning and not approaching_target and any(
            math.isfinite(distance) and 0 < distance < self.OBSTACLE_DISTANCE
            and abs(normalize_angle(angle)) < 0.25
            for distance, angle in zip(distances, angles)
        )
        if blocked:
            self.route = []
            self._warn("obstacle devant le drone ; recalcul du trajet")

        ahead = [
            distance for distance, angle in zip(distances, angles)
            if math.isfinite(distance) and 0 < distance < self.SLOW_DISTANCE
            and abs(normalize_angle(angle)) < 0.35
        ]
        # Pleine vitesse si rien devant, puis ralentissement proportionnel à l'obstacle.
        cruise = self.MAX_SPEED
        if ahead:
            cruise = max(0.5, self.MAX_SPEED * (min(ahead) - self.OBSTACLE_DISTANCE)
                         / (self.SLOW_DISTANCE - self.OBSTACLE_DISTANCE))
        speed = 0.0 if turning or blocked else min(cruise, 0.15 * math.dist(position, target))

        velocity = self.measured_velocity()
        if velocity is not None and self._valid(velocity):
            forward_speed = velocity[0] * math.cos(heading) + velocity[1] * math.sin(heading)
            lateral_speed = -velocity[0] * math.sin(heading) + velocity[1] * math.cos(heading)
            forward = max(-1.0, min(1.0, 0.3 * (speed - forward_speed)))
            lateral = max(-1.0, min(1.0, -0.3 * lateral_speed))
            if not blocked:
                self.warning = None
        else:
            forward = 0.3 if speed > 0 else 0.0
            lateral = 0.0
            if not blocked:
                self._warn("odomètre indisponible ; navigation à vitesse réduite")
        self.forward_active = not turning and not blocked and forward > 0.05
        return {"forward": forward, "lateral": lateral,
                "rotation": (1.0 if difference > 0 else -1.0) if turning else 0.0,
                "grasper": 0}

    def _start_rescue(self, wounded_position: Point, drone_position: Point) -> None:
        """Bascule en mode secours : sauvegarde l'état d'exploration en cours
        pour pouvoir le reprendre, enregistre le point où le blessé a été
        repéré, puis part vers lui."""
        self.exploring = False
        self.rescue_saved_state = self.state
        self.rescue_saved_targets = list(self.targets)
        self.rescue_saved_route = list(self.route)
        self.rescue_found_position = drone_position
        self.rescue_target = wounded_position
        self.rescue_wait_ticks = 0
        self.state = "rescue_approach"
        self._set_targets([wounded_position])
        logger.info("Drone %s: personne blessée repérée ; passage en mode secours",
                   self.identifier)

    def _end_rescue(self) -> None:
        """Termine le mode secours : réactive l'exploration et restaure
        l'état interrompu au moment où le blessé a été repéré."""
        self.exploring = True
        self.state = self.rescue_saved_state if self.rescue_saved_state is not None else "survey"
        self.targets = list(self.rescue_saved_targets)
        self.route = list(self.rescue_saved_route)
        self.rescue_saved_state = None
        self.rescue_saved_targets = []
        self.rescue_saved_route = []
        self.rescue_target = None
        self.rescue_found_position = None
        self.rescue_wait_ticks = 0
        self.rescue_go_back_stalls = 0

    def _start_rescue_go_back(self) -> None:
        """Étape finale du secours : le blessé est déposé, on retourne au
        point où il a été trouvé avant de reprendre l'exploration."""
        assert self.rescue_found_position is not None
        self.state = "rescue_go_back"
        self.rescue_go_back_stalls = 0
        self._set_targets([self.rescue_found_position])

    def _rescue_search_points(self, origin: Point) -> List[Point]:
        """Points candidats formant des cercles concentriques autour du
        point de départ, pour chercher le centre de secours alentour."""
        points: List[Point] = []
        for radius in (50.0, 100.0, 150.0, 200.0):
            for index in range(8):
                angle = index * math.pi / 4
                points.append((origin[0] + radius * math.cos(angle),
                              origin[1] + radius * math.sin(angle)))
        return points

    def _advance_rescue_search(self, position: Point) -> None:
        """Vise le prochain point de recherche accessible ; à défaut,
        patiente au point de départ, le centre de secours étant introuvable."""
        assert self.path_start is not None
        while self.rescue_search_index < len(self.rescue_search_candidates):
            target = self.rescue_search_candidates[self.rescue_search_index]
            self.rescue_search_index += 1
            if self._route(position, target) is not None:
                self._set_targets([target])
                return
        self._warn("centre de secours introuvable autour du point de départ")
        self._set_targets([self.path_start.entry])

    def _start_rescue_search(self, position: Point) -> None:
        """Lance la recherche du centre de secours aux alentours du point de
        départ, si sa position n'a pas déjà été repérée."""
        assert self.path_start is not None
        if self.state != "rescue_search":
            candidates = self._rescue_search_points(self.path_start.entry)
            candidates.sort(key=lambda point: math.dist(position, point))
            self.rescue_search_candidates = candidates
            self.rescue_search_index = 0
        self.state = "rescue_search"
        self._advance_rescue_search(position)

    def _fallback_bounds(self) -> Optional[Bounds]:
        """Complète les côtés jamais détectés du rectangle par l'étendue
        déjà explorée (cellules libres connues), pour sortir d'un blocage."""
        assert self.current is not None
        left, bottom, right, top = self.current.limits
        free_cells = [cell for cell, value in self.room_map.items() if value == 1]
        if not free_cells:
            return None
        xs = [self._cell_centre(cell)[0] for cell in free_cells]
        ys = [self._cell_centre(cell)[1] for cell in free_cells]
        if left is None:
            left = min(xs) - self.CELL
        if right is None:
            right = max(xs) + self.CELL
        if bottom is None:
            bottom = min(ys) - self.CELL
        if top is None:
            top = max(ys) + self.CELL
        return left, bottom, right, top

    def _finalize_room(self, bounds: Bounds, issues: List[Issue]) -> None:
        """Étape 3 : enregistre le centre et les issues du nœud courant,
        à partir du périmètre connu (complet, ou forcé après blocage)."""
        assert self.current is not None
        self.current.bounds = bounds
        self.current.centre = ((bounds[0] + bounds[2]) / 2,
                               (bounds[1] + bounds[3]) / 2)
        if self.current.incoming is not None:
            issues = [issue for issue in issues
                     if math.dist(issue.centre, self.current.incoming.centre)
                     > self.CROSSING_DISTANCE]
        self.current.issues = issues
        if len(issues) > 1:
            self.multiple_path = True
        self.state = "centre"
        self.survey_next = None
        self._set_targets([self.current.centre])

    def _build_backtrack(self) -> List[Point]:
        """Étape 6 : remonte toutes les coordonnées de la liste chaînée."""
        assert self.current is not None
        chain: List[PathNode] = []
        node: Optional[PathNode] = self.current
        while node is not None:
            chain.append(node)
            node = node.previous
        points: List[Point] = []
        for index, node in enumerate(chain):
            if index > 0:
                points.append(node.centre if node.centre is not None else node.entry)
            points.append(node.entry)
        return points

    def _find_unvisited_ancestor(self) -> Optional[PathNode]:
        """Cherche, en remontant la liste chaînée, la dernière pièce qui a
        encore une issue non visitée (étape 6, cas ``multiple_path``)."""
        node = self.current.previous if self.current is not None else None
        while node is not None:
            if any(not issue.visited for issue in node.issues):
                return node
            node = node.previous
        return None

    def _build_backtrack_to(self, target: "PathNode") -> List[Point]:
        """Remonte la liste chaînée jusqu'au nœud ``target`` (inclus), afin de
        reprendre l'exploration à partir d'une de ses issues non visitées."""
        assert self.current is not None
        chain: List[PathNode] = []
        node: Optional[PathNode] = self.current
        while node is not None and node is not target:
            chain.append(node)
            node = node.previous
        points: List[Point] = []
        for index, node in enumerate(chain):
            if index > 0:
                points.append(node.centre if node.centre is not None else node.entry)
            points.append(node.entry)
        points.append(target.centre if target.centre is not None else target.entry)
        return points

    def control(self) -> CommandsDict:
        if self.state == "done":
            return self._stop()
        pose_available = self._update_pose()
        distances = self.lidar_values()
        angles = self.lidar_rays_angles()
        if (not pose_available or distances is None or angles is None
                or len(distances) != len(angles)
                or not any(math.isfinite(distance) and distance > 0 for distance in distances)):
            self.forward_active = False
            self.progress_origin = None
            self.progress_heading = None
            self.progress_ticks = 0
            self.progress_pause = 0
            self._warn("position, orientation ou lidar indisponible")
            return self._stop()
        assert self.estimated_position is not None and self.heading is not None
        position, heading = self.estimated_position, self.heading
        detections = self.semantic_values()
        if detections is None:
            if not self.semantic_unavailable:
                logger.warning("Drone %s: capteur sémantique indisponible ; "
                               "les nouveaux obstacles ne sont pas enregistrés comme murs",
                               self.identifier)
                self.semantic_unavailable = True
        else:
            self.semantic_unavailable = False
        self._scan(distances, angles, position, heading, detections)
        if self._track_progress(position, heading):
            command = self._stop()
            if self.state in ("rescue_approach", "rescue_return", "rescue_search", "rescue_deliver"):
                command["grasper"] = 1
            return command

        if self.state == "rescue_approach" and self.grasped_wounded_persons():
            # Le blessé est accroché : direction le retour sans attendre
            # d'être arrivé au dernier point visé.
            self.state = "rescue_return"
            self._set_targets(self._build_backtrack())
        elif (self.state in ("rescue_return", "rescue_search", "rescue_deliver")
                and not self.grasped_wounded_persons()):
            # Le blessé vient d'être déposé (contact avec le centre de
            # secours) : on ne reste pas bloqué sur le trajet en cours, on
            # part aussitôt vers le point de découverte pour reprendre
            # l'exploration au plus vite.
            self._start_rescue_go_back()

        # Étape 1 : enregistrement du point de départ.
        if self.state == "start":
            self.path_start = PathNode(entry=position)
            self.current = self.path_start
            self.modeexplore = True
            self.state = "survey"
            self._start_survey(position)

        assert self.current is not None
        # Étape 2 : balayage en zigzag pour délimiter le rectangle de la pièce.
        if self.state == "survey":
            self.survey_tick += 1
            if self.survey_tick >= self.SURVEY_INTERVAL:
                self.survey_tick = 0
                old_limits = self.current.limits
                bounds = self._bounds(self.current.entry)
                if self.current.limits != old_limits:
                    self.route = []
                issues, unobserved = self._perimeter(bounds) if bounds else ([], [])
                if bounds is not None and not unobserved:
                    self.survey_stuck = 0
                    self._finalize_room(bounds, issues)
                elif not self.targets:
                    target = self._survey_target(position)
                    if target is None:
                        self.survey_failed.clear()
                        self.survey_stuck += 1
                        if self.survey_stuck >= self.SURVEY_STUCK_LIMIT:
                            # Le zigzag ne peut plus progresser (ex : mur non
                            # détecté, zone inaccessible) ; on finalise la
                            # pièce avec le meilleur périmètre disponible
                            # plutôt que de rester bloqué indéfiniment.
                            self.survey_stuck = 0
                            forced_bounds = bounds if bounds is not None else self._fallback_bounds()
                            if forced_bounds is not None:
                                forced_issues, _ = self._perimeter(forced_bounds)
                                self._warn("périmètre incomplet ; pièce finalisée "
                                          "avec les données disponibles")
                                self._finalize_room(forced_bounds, forced_issues)
                            else:
                                self._warn("périmètre incomplet ; aucun trajet en zigzag accessible")
                        else:
                            self._warn("périmètre incomplet ; aucun trajet en zigzag accessible")
                    else:
                        self.survey_stuck = 0
                        self._set_targets([target])

        if self.targets:
            command = self._navigate(position, heading, distances, angles)
            if self.state in ("rescue_approach", "rescue_return", "rescue_search", "rescue_deliver"):
                # Le grappin doit rester fermé pendant toute la phase de
                # secours (approche, retour, recherche et dépôt du centre),
                # pour ne pas relâcher le blessé en route.
                command["grasper"] = 1
            return command

        if self.state == "centre":
            remaining = [issue for issue in self.current.issues if not issue.visited]
            if remaining:
                # Étape 4 : direction vers la première issue enregistrée.
                self.active_issue = remaining[0]
                self.state = "exit"
                self._set_targets([self.active_issue.centre])
            else:
                ancestor = self._find_unvisited_ancestor()
                if ancestor is not None:
                    # Étape 6 (chemins multiples) : remonte jusqu'à la dernière
                    # pièce ayant une issue non visitée pour y reprendre
                    # l'exploration à partir de cette issue.
                    self.backtrack_target = ancestor
                    self.state = "backtrack_branch"
                    self._set_targets(self._build_backtrack_to(ancestor))
                else:
                    # Étape 6 : plus aucune issue non visitée nulle part ->
                    # retour au point de départ en remontant la liste chaînée.
                    self.modeexplore = False
                    self.state = "backtrack"
                    self._set_targets(self._build_backtrack())
        elif self.state == "exit":
            assert self.active_issue is not None
            self.active_issue.visited = True
            crossing = (self.active_issue.centre[0] + self.active_issue.outward[0] * self.CROSSING_DISTANCE,
                        self.active_issue.centre[1] + self.active_issue.outward[1] * self.CROSSING_DISTANCE)
            self.state = "cross"
            self._set_targets([crossing])
        elif self.state == "cross":
            assert self.active_issue is not None
            # Étape 4 (suite) : la position courante devient le nouveau point de
            # départ, nouveau nœud chaîné au précédent, qui est marqué visité.
            # Remarque : si la pièce précédente a plusieurs issues, plusieurs
            # nœuds enfants sont créés l'un après l'autre ; ``next`` ne garde
            # alors que le dernier, mais ``previous`` reste correct pour
            # chacun d'eux, ce qui suffit pour tous les retours en arrière.
            new_node = PathNode(entry=position, previous=self.current,
                                incoming=self.active_issue)
            self.current.next = new_node
            self.current.visited = True
            self.current = new_node
            self.room_map = {}
            self.wall_clear_scans.clear()
            self.wall_confirm_scans.clear()
            self.room_contact_walls.clear()
            self.active_issue = None
            self.modeexplore = True
            self.state = "survey"
            self._start_survey(position)
        elif self.state == "backtrack_branch":
            # De retour sur la pièce ancêtre : on reprend la boucle des
            # étapes 2-3-4 à partir de ses issues non visitées.
            assert self.backtrack_target is not None
            self.current = self.backtrack_target
            self.backtrack_target = None
            self.state = "centre"
        elif self.state == "backtrack":
            # Étape 6 (fin) : on a remonté la liste chaînée jusqu'au point de
            # départ. On entre précisément dans la zone de retour repérée au
            # capteur sémantique, plutôt que de se fier uniquement au point
            # GPS enregistré.
            if self.is_inside_return_area:
                self.state = "done"
            elif self.return_area_sight is not None:
                self.state = "enter_return_area"
                self._set_targets([self.return_area_sight])
            else:
                self.state = "done"
        elif self.state == "enter_return_area":
            if self.is_inside_return_area:
                self.state = "done"
            elif self.return_area_sight is not None:
                self._set_targets([self.return_area_sight])
            else:
                self.state = "done"
        elif self.state == "rescue_approach":
            # Les cibles sont vides : on est arrivé au dernier point connu du
            # blessé sans l'avoir attrapé (hors de portée, ou il s'est
            # déplacé hors de vue). On patiente un peu avant d'abandonner.
            self.rescue_wait_ticks += 1
            if self.rescue_wait_ticks >= self.RESCUE_WAIT_TICKS:
                self._warn("blessé introuvable ; reprise de l'exploration")
                self._end_rescue()
            else:
                assert self.rescue_target is not None
                self._set_targets([self.rescue_target])
        elif self.state == "rescue_return":
            if not self.grasped_wounded_persons():
                # Le blessé a été déposé (contact avec le centre de secours
                # pendant le trajet de retour) : retour au point où il avait
                # été trouvé.
                self._warn("blessé déposé ; reprise de l'exploration")
                self._start_rescue_go_back()
            elif self.rescue_center_sight is not None:
                # Le centre de secours a déjà été repéré : on y va directement.
                self._warn("centre de secours repéré")
                self.state = "rescue_deliver"
                self._set_targets([self.rescue_center_sight])
            else:
                # Toujours accroché, centre de secours pas encore repéré :
                # on le cherche aux alentours du point de départ.
                self._start_rescue_search(position)
        elif self.state == "rescue_search":
            if not self.grasped_wounded_persons():
                self._start_rescue_go_back()
            elif self.rescue_center_sight is not None:
                self.state = "rescue_deliver"
                self._set_targets([self.rescue_center_sight])
            else:
                self._advance_rescue_search(position)
        elif self.state == "rescue_deliver":
            if not self.grasped_wounded_persons():
                self._start_rescue_go_back()
            else:
                # Le point visé n'était pas assez précis pour le contact :
                # on relance une recherche depuis la position actuelle.
                self._start_rescue_search(position)
        elif self.state == "rescue_go_back":
            # Étape finale du secours : on est revenu au point où le blessé
            # a été repéré ; on reprend l'exploration interrompue.
            self._end_rescue()
        return self._stop()
