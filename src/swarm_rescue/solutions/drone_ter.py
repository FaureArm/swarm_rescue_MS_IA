"""Drone d'exploration "drone_ter"."""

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
    """Élément de la liste chaînée des points de parcours du drone.

    CORRECTION 1 : suppression du champ ``next`` (inutilisé, tous les
    retours en arrière utilisent ``previous``).
    CORRECTION 2 : ajout de ``room_map_cache`` pour éviter de rebalayer
    une pièce déjà visitée lors d'un backtrack.
    """
    entry: Point
    previous: Optional["PathNode"] = None
    incoming: Optional[Issue] = None
    centre: Optional[Point] = None
    issues: List[Issue] = field(default_factory=list)
    bounds: Optional[Bounds] = None
    limits: Tuple[Optional[float], Optional[float],
                  Optional[float], Optional[float]] = (None, None, None, None)
    visited: bool = False
    # CORRECTION 2 : cache de la carte de la pièce pour les backtracks.
    room_map_cache: Optional[Dict[Cell, int]] = None


class DroneTer(DroneAbstract):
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
    # CORRECTION 3 : marge de routage paramétrée en fonction de CELL.
    ROUTE_WALL_MARGIN = 2 * CELL
    # CORRECTION 4 : timeout global pour l'état survey (en ticks).
    SURVEY_GLOBAL_TIMEOUT = 200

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
        self.path_start: Optional[PathNode] = None
        self.current: Optional[PathNode] = None
        self.active_issue: Optional[Issue] = None
        self.backtrack_target: Optional[PathNode] = None
        self.return_area_sight: Optional[Point] = None
        self.exploring = True
        self.rescue_target: Optional[Point] = None
        self.rescue_found_position: Optional[Point] = None
        self.rescue_saved_state: Optional[str] = None
        self.rescue_saved_targets: List[Point] = []
        self.rescue_saved_route: List[Point] = []
        self.rescue_wait_ticks = 0
        self.rescue_go_back_stalls = 0
        self.rescue_center_sight: Optional[Point] = None
        self.rescue_search_candidates: List[Point] = []
        self.rescue_search_index = 0
        self.modeexplore = True
        # CORRECTION 5 : suppression de multiple_path (redondant).
        # La condition de l'étape 6 est déterminée par _find_unvisited_ancestor().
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
        self.survey_global_ticks = 0  # CORRECTION 4
        self.warning: Optional[str] = None
        self.semantic_unavailable = False
        self.exact_position_warned = False
        self.forward_active = False
        self.progress_origin: Optional[Point] = None
        self.progress_heading: Optional[float] = None
        self.progress_ticks = 0
        self.progress_pause = 0
        self._handlers = {
            "survey": self._handle_survey,
            "centre": self._handle_centre,
            "exit": self._handle_exit,
            "cross": self._handle_cross,
            "backtrack_branch": self._handle_backtrack_branch,
            "backtrack": self._handle_backtrack,
            "enter_return_area": self._handle_enter_return_area,
            "rescue_approach": self._handle_rescue_approach,
            "rescue_return": self._handle_rescue_return,
            "rescue_search": self._handle_rescue_search,
            "rescue_deliver": self._handle_rescue_deliver,
            "rescue_go_back": self._handle_rescue_go_back,
        }

    # ------------------------------------------------------------------
    # Méthodes utilitaires (inchangées)
    # ------------------------------------------------------------------

    def define_message_for_all(self):
        if self.grasped_wounded_persons() and self.estimated_position is not None:
            return ("carrying", self.estimated_position)
        return None

    def _peer_carrying_nearby(self, threshold: float = 10.0) -> bool:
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

    # ------------------------------------------------------------------
    # Scan (inchangé)
    # ------------------------------------------------------------------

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
                        self.rescue_center_sight = sight_point
                        rescue_center_seen_now = True
                elif (data.entity_type == DroneSemanticSensor.TypeEntity.OTHER
                        and math.isfinite(data.angle) and math.isfinite(data.distance)
                        and data.distance > 0):
                    angle = heading + data.angle
                    self.return_area_sight = (position[0] + data.distance * math.cos(angle),
                                              position[1] + data.distance * math.sin(angle))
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
            if distance < MAX_RANGE_LIDAR_SENSOR - 10:
                cell = self._cell((position[0] + distance * cos_angle,
                                   position[1] + distance * sin_angle))
                occupied.add(cell)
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
                self.map[cell] = 1
                self.wall_clear_scans.pop(cell, None)
                continue
            self.map[cell] = 255
            self.wall_clear_scans.pop(cell, None)
            if detections is not None:
                self.room_map[cell] = 255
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
                self._start_rescue(nearest, position)
            elif (self.state == "rescue_approach"
                    and (self.rescue_target is None
                         or math.dist(nearest, self.rescue_target) > self.WAYPOINT_TOLERANCE)):
                self.rescue_target = nearest
                self._set_targets([nearest])

        if (rescue_center_seen_now and self.state in ("rescue_search", "rescue_deliver")
                and (not self.targets
                     or math.dist(self.rescue_center_sight, self.targets[0]) > self.WAYPOINT_TOLERANCE)):
            self.state = "rescue_deliver"
            self._set_targets([self.rescue_center_sight])

    # ------------------------------------------------------------------
    # CORRECTION 6 : _perimeter avec helpers extraits
    # ------------------------------------------------------------------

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
            self._scan_side(vertical, fixed, lower, upper, normal, issues, unobserved)
        return issues, unobserved

    def _scan_side(self, vertical: bool, fixed: float, lower: float, upper: float,
                   normal: Point, issues: List[Issue], unobserved: List[Point]) -> None:
        """CORRECTION 6 : extraction de la logique de balayage d'un côté
        en méthode dédiée (plus lisible, testable, pas de closure imbriquée)."""
        fixed_cell = math.floor(fixed / self.CELL)
        first = math.floor(lower / self.CELL) + 2
        last = math.floor(upper / self.CELL) - 1
        opening: List[int] = []

        def cell_at(along: int, offset: int) -> Cell:
            return (fixed_cell + offset, along) if vertical else (along, fixed_cell + offset)

        for along in range(first, last):
            wall = any(self.room_map.get(cell_at(along, off)) == 255 for off in (-1, 0, 1))
            free = (self.room_map.get(cell_at(along, -2)) == 1
                    and self.room_map.get(cell_at(along, 0)) == 1
                    and self.room_map.get(cell_at(along, 2)) == 1)
            if not wall and free:
                opening.append(along)
            else:
                if len(opening) >= self.MIN_EXIT_CELLS:
                    along_coord = (opening[0] + opening[-1] + 1) * self.CELL / 2
                    centre = (fixed, along_coord) if vertical else (along_coord, fixed)
                    issues.append(Issue(centre, normal))
                opening.clear()
                if not wall:
                    coordinate = (along + 0.5) * self.CELL
                    unobserved.append((fixed, coordinate) if vertical else (coordinate, fixed))
        # Fin de côté
        if len(opening) >= self.MIN_EXIT_CELLS:
            along_coord = (opening[0] + opening[-1] + 1) * self.CELL / 2
            centre = (fixed, along_coord) if vertical else (along_coord, fixed)
            issues.append(Issue(centre, normal))

    # ------------------------------------------------------------------
    # CORRECTION 7 : _wall_limits avec mapping explicite
    # ------------------------------------------------------------------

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
        return [self.CELL * (max(cluster, key=lambda a: counts.get(a, 0)) + 0.5)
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
        # Index : 0=left, 1=bottom, 2=right, 3=top
        detected = [max(left) if left else None, max(bottom) if bottom else None,
                    min(right) if right else None, min(top) if top else None]
        if self.current is None or self.current.entry != entry:
            return detected[0], detected[1], detected[2], detected[3]
        if self.current.incoming is not None:
            issue = self.current.incoming
            # CORRECTION 7 : mapping explicite direction → index de frontière.
            # outward = (ox, oy) ; les 4 directions et leur frontière opposée :
            #   +x → right (idx 2),  -x → left (idx 0)
            #   +y → top   (idx 3),  -y → bottom (idx 1)
            direction_map = {
                (1, 0): 2,   # +x → right
                (-1, 0): 0,  # -x → left
                (0, 1): 3,   # +y → top
                (0, -1): 1,  # -y → bottom
            }
            ox = 1 if issue.outward[0] > 0 else (-1 if issue.outward[0] < 0 else 0)
            oy = 1 if issue.outward[1] > 0 else (-1 if issue.outward[1] < 0 else 0)
            for direction, boundary_idx in direction_map.items():
                if direction == (ox, 0) or direction == (0, oy):
                    boundary = issue.centre[0] if boundary_idx in (0, 2) else issue.centre[1]
                    current = detected[boundary_idx]
                    if current is None:
                        detected[boundary_idx] = boundary
                    elif boundary_idx in (0, 1):
                        detected[boundary_idx] = max(current, boundary)
                    else:
                        detected[boundary_idx] = min(current, boundary)
        self.current.limits = detected[0], detected[1], detected[2], detected[3]
        return self.current.limits

    def _bounds(self, entry: Point) -> Optional[Bounds]:
        left, bottom, right, top = self._wall_limits(entry)
        if left is None or bottom is None or right is None or top is None:
            return None
        return left, bottom, right, top

    # ------------------------------------------------------------------
    # CORRECTION 8 : _route avec marge paramétrée
    # ------------------------------------------------------------------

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
                    step = (next_cell[0] - last[0], next_cell[1] - last[1])
                    if direction is not None and step != direction:
                        path.append(self._cell_centre(last))
                    direction = step
                    last = next_cell
                if cells:
                    path.append(self._cell_centre(cells[-1]))
                return path + [target]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbour = (cell[0] + dx, cell[1] + dy)
                next_cost = cost + 1
                if not self._clear_cell(neighbour) or next_cost >= costs.get(neighbour, math.inf):
                    continue
                if limits is not None:
                    x, y = self._cell_centre(neighbour)
                    left, bottom, right, top = limits
                    margin = self.ROUTE_WALL_MARGIN  # CORRECTION 8
                    if ((left is not None and x <= left + margin)
                            or (right is not None and x >= right - margin)
                            or (bottom is not None and y <= bottom + margin)
                            or (top is not None and y >= top - margin)):
                        continue
                costs[neighbour] = next_cost
                previous[neighbour] = cell
                heuristic = (abs(neighbour[0] - destination[0])
                             + abs(neighbour[1] - destination[1]))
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
        self.survey_global_ticks = 0  # CORRECTION 4

    def _survey_target(self, position: Point) -> Optional[Point]:
        assert self.current is not None
        left, bottom, right, top = self._wall_limits(self.current.entry)

        def eligible(cell: Cell) -> bool:
            x, y = self._cell_centre(cell)
            return (self.room_map.get(cell) == 1 and cell not in self.survey_failed
                    and self._clear_cell(cell)
                    and (left is None or x > left + self.ROUTE_WALL_MARGIN)
                    and (right is None or x < right - self.ROUTE_WALL_MARGIN)
                    and (bottom is None or y > bottom + self.ROUTE_WALL_MARGIN)
                    and (top is None or y < top - self.ROUTE_WALL_MARGIN))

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

        steps = (self.survey_row_step, -1) if self.survey_row_step == 1 else (-1,)
        for step in steps:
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
            self.progress_origin = None
            self.progress_heading = None
            self.progress_ticks = 0
            self.route = []
            return False

        if self.state == "rescue_go_back":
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

    # ------------------------------------------------------------------
    # Secours (inchangé)
    # ------------------------------------------------------------------

    def _start_rescue(self, wounded_position: Point, drone_position: Point) -> None:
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
        assert self.rescue_found_position is not None
        self.state = "rescue_go_back"
        self.rescue_go_back_stalls = 0
        self._set_targets([self.rescue_found_position])

    def _rescue_search_points(self, origin: Point) -> List[Point]:
        points: List[Point] = []
        for radius in (50.0, 100.0, 150.0, 200.0):
            for index in range(8):
                angle = index * math.pi / 4
                points.append((origin[0] + radius * math.cos(angle),
                              origin[1] + radius * math.sin(angle)))
        return points

    def _advance_rescue_search(self, position: Point) -> None:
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
        assert self.path_start is not None
        if self.state != "rescue_search":
            candidates = self._rescue_search_points(self.path_start.entry)
            candidates.sort(key=lambda point: math.dist(position, point))
            self.rescue_search_candidates = candidates
            self.rescue_search_index = 0
        self.state = "rescue_search"
        self._advance_rescue_search(position)

    # ------------------------------------------------------------------
    # Exploration : helpers
    # ------------------------------------------------------------------

    def _fallback_bounds(self) -> Optional[Bounds]:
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
        assert self.current is not None
        self.current.bounds = bounds
        self.current.centre = ((bounds[0] + bounds[2]) / 2,
                               (bounds[1] + bounds[3]) / 2)
        if self.current.incoming is not None:
            issues = [issue for issue in issues
                      if math.dist(issue.centre, self.current.incoming.centre)
                      > self.CROSSING_DISTANCE]
        self.current.issues = issues
        # CORRECTION 5 : plus de multiple_path.
        self.state = "centre"
        self.survey_next = None
        self._set_targets([self.current.centre])

    def _build_backtrack(self) -> List[Point]:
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
        node = self.current.previous if self.current is not None else None
        while node is not None:
            if any(not issue.visited for issue in node.issues):
                return node
            node = node.previous
        return None

    def _build_backtrack_to(self, target: "PathNode") -> List[Point]:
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

    # ------------------------------------------------------------------
    # CORRECTION 9 : _enter_room avec cache de room_map
    # ------------------------------------------------------------------

    def _enter_room(self, position: Point) -> None:
        """Entre dans une nouvelle pièce (ou revient via backtrack).
        CORRECTION 9 : si le nœud a un cache de room_map, on le restaure
        au lieu de rebalayer entièrement."""
        self.room_map = {}
        self.wall_clear_scans.clear()
        self.wall_confirm_scans.clear()
        self.room_contact_walls.clear()
        # Restauration du cache si disponible (backtrack vers pièce déjà visitée)
        if self.current is not None and self.current.room_map_cache is not None:
            self.room_map = dict(self.current.room_map_cache)
        self.active_issue = None
        self.modeexplore = True
        self.state = "survey"
        self._start_survey(position)

    def _save_room_cache(self) -> None:
        """Sauvegarde la room_map courante dans le nœud avant de quitter la pièce."""
        if self.current is not None:
            self.current.room_map_cache = dict(self.room_map)

    # ------------------------------------------------------------------
    # CORRECTION 10 : control() découpée en handlers
    # ------------------------------------------------------------------

    def control(self) -> CommandsDict:
        if self.state == "done":
            return self._stop()
        pose_available = self._update_pose()
        distances = self.lidar_values()
        angles = self.lidar_rays_angles()
        if (not pose_available or distances is None or angles is None
                or len(distances) != len(angles)
                or not any(math.isfinite(d) and d > 0 for d in distances)):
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
                logger.warning("Drone %s: capteur sémantique indisponible",
                               self.identifier)
                self.semantic_unavailable = True
        else:
            self.semantic_unavailable = False
        self._scan(distances, angles, position, heading, detections)
        if self._track_progress(position, heading):
            command = self._stop()
            if self.state in ("rescue_approach", "rescue_return",
                              "rescue_search", "rescue_deliver"):
                command["grasper"] = 1
            return command

        # Gestion des transitions de secours (inchangée)
        if self.state == "rescue_approach" and self.grasped_wounded_persons():
            self.state = "rescue_return"
            self._set_targets(self._build_backtrack())
        elif (self.state in ("rescue_return", "rescue_search", "rescue_deliver")
                and not self.grasped_wounded_persons()):
            self._start_rescue_go_back()

        # Étape 1 : enregistrement du point de départ.
        if self.state == "start":
            self.path_start = PathNode(entry=position)
            self.current = self.path_start
            self.modeexplore = True
            self.state = "survey"
            self._start_survey(position)

        assert self.current is not None

        # CORRECTION 10 : dispatch vers les handlers.
        handler = self._handlers.get(self.state)
        if handler:
            handler(position, heading, distances, angles)

        if self.targets:
            command = self._navigate(position, heading, distances, angles)
            if self.state in ("rescue_approach", "rescue_return",
                              "rescue_search", "rescue_deliver"):
                command["grasper"] = 1
            return command
        return self._stop()

    def _handle_survey(self, position: Point, heading: float, distances, angles) -> None:
        self.survey_tick += 1
        self.survey_global_ticks += 1  # CORRECTION 4
        if self.survey_tick < self.SURVEY_INTERVAL:
            return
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
                # CORRECTION 4 : timeout global en plus du stuck local.
                if (self.survey_stuck >= self.SURVEY_STUCK_LIMIT
                        or self.survey_global_ticks >= self.SURVEY_GLOBAL_TIMEOUT):
                    self.survey_stuck = 0
                    forced_bounds = bounds if bounds is not None else self._fallback_bounds()
                    if forced_bounds is not None:
                        forced_issues, _ = self._perimeter(forced_bounds)
                        self._warn("périmètre incomplet ; pièce finalisée "
                                   "avec les données disponibles")
                        self._finalize_room(forced_bounds, forced_issues)
                    else:
                        self._warn("périmètre incomplet ; aucun trajet accessible")
            else:
                self.survey_stuck = 0
                self._set_targets([target])

    def _handle_centre(self, position: Point, heading: float, distances, angles) -> None:
        remaining = [issue for issue in self.current.issues if not issue.visited]
        if remaining:
            self.active_issue = remaining[0]
            self.state = "exit"
            self._set_targets([self.active_issue.centre])
        else:
            ancestor = self._find_unvisited_ancestor()
            if ancestor is not None:
                self.backtrack_target = ancestor
                self.state = "backtrack_branch"
                self._set_targets(self._build_backtrack_to(ancestor))
            else:
                self.modeexplore = False
                self.state = "backtrack"
                self._set_targets(self._build_backtrack())

    def _handle_exit(self, position: Point, heading: float, distances, angles) -> None:
        assert self.active_issue is not None
        self.active_issue.visited = True
        crossing = (self.active_issue.centre[0] + self.active_issue.outward[0] * self.CROSSING_DISTANCE,
                    self.active_issue.centre[1] + self.active_issue.outward[1] * self.CROSSING_DISTANCE)
        self.state = "cross"
        self._set_targets([crossing])

    def _handle_cross(self, position: Point, heading: float, distances, angles) -> None:
        assert self.active_issue is not None
        # CORRECTION 9 : sauvegarde du cache avant de quitter la pièce.
        self._save_room_cache()
        new_node = PathNode(entry=position, previous=self.current,
                            incoming=self.active_issue)
        self.current.visited = True
        self.current = new_node
        self._enter_room(position)

    def _handle_backtrack_branch(self, position: Point, heading: float, distances, angles) -> None:
        assert self.backtrack_target is not None
        # CORRECTION 9 : restaure le cache de la pièce ancêtre.
        self.current = self.backtrack_target
        self.backtrack_target = None
        self._enter_room(position)
        # Reprend directement en "centre" puisque la pièce est déjà finalisée.
        self.state = "centre"

    def _handle_backtrack(self, position: Point, heading: float, distances, angles) -> None:
        if self.is_inside_return_area:
            self.state = "done"
        elif self.return_area_sight is not None:
            self.state = "enter_return_area"
            self._set_targets([self.return_area_sight])
        else:
            self.state = "done"

    def _handle_enter_return_area(self, position: Point, heading: float, distances, angles) -> None:
        if self.is_inside_return_area:
            self.state = "done"
        elif self.return_area_sight is not None:
            self._set_targets([self.return_area_sight])
        else:
            self.state = "done"

    def _handle_rescue_approach(self, position: Point, heading: float, distances, angles) -> None:
        self.rescue_wait_ticks += 1
        if self.rescue_wait_ticks >= self.RESCUE_WAIT_TICKS:
            self._warn("blessé introuvable ; reprise de l'exploration")
            self._end_rescue()
        else:
            assert self.rescue_target is not None
            self._set_targets([self.rescue_target])

    def _handle_rescue_return(self, position: Point, heading: float, distances, angles) -> None:
        if not self.grasped_wounded_persons():
            self._warn("blessé déposé ; reprise de l'exploration")
            self._start_rescue_go_back()
        elif self.rescue_center_sight is not None:
            self._warn("centre de secours repéré")
            self.state = "rescue_deliver"
            self._set_targets([self.rescue_center_sight])
        else:
            self._start_rescue_search(position)

    def _handle_rescue_search(self, position: Point, heading: float, distances, angles) -> None:
        if not self.grasped_wounded_persons():
            self._start_rescue_go_back()
        elif self.rescue_center_sight is not None:
            self.state = "rescue_deliver"
            self._set_targets([self.rescue_center_sight])
        else:
            self._advance_rescue_search(position)

    def _handle_rescue_deliver(self, position: Point, heading: float, distances, angles) -> None:
        if not self.grasped_wounded_persons():
            self._start_rescue_go_back()
        else:
            self._start_rescue_search(position)

    def _handle_rescue_go_back(self, position: Point, heading: float, distances, angles) -> None:
        self._end_rescue()