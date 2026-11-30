"""Explorateur "Aristide" : découverte des pièces, de leur centre et de leurs issues.

Repris de ``my_drone_bis.py`` en ne gardant que la partie exploration (ni
commandes de vol, ni secours). La classe ``Explorer_Aristide`` ne pilote pas
le drone : à chaque appel de ``select_exploration_waypoint`` elle renvoie la
liste des points à parcourir.

Algorithme, organisé autour d'une liste chaînée de ``PathNode`` :

1. Le point de départ est enregistré comme premier nœud.
2. La pièce courante est balayée en zigzag pour délimiter un rectangle
   (murs détectés au lidar).
3. Le centre du rectangle est enregistré dans le nœud ; chaque ouverture du
   périmètre est enregistrée comme issue. Plus d'une issue -> ``multiple_path``.
4. La première issue non visitée est franchie : la position obtenue devient un
   nouveau nœud chaîné au précédent.
5. Les étapes 2 à 4 sont répétées jusqu'à épuisement des issues de la pièce.
6. Sans issue restante, l'explorateur remonte jusqu'à la dernière pièce ayant
   une issue non visitée ; s'il n'y en a plus, il remonte jusqu'au départ
   (état ``done``).
"""

import heapq
import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from swarm_rescue.simulation.ray_sensors.drone_semantic_sensor import DroneSemanticSensor
from swarm_rescue.simulation.utils.constants import (
    FOV_SEMANTIC_SENSOR, MAX_RANGE_LIDAR_SENSOR, RESOLUTION_SEMANTIC_SENSOR,
)
from swarm_rescue.simulation.utils.utils import normalize_angle
from swarm_rescue.solutions.localisation import MeasuredState
from swarm_rescue.solutions.mapper_aristide import Mapper_Aristide
from swarm_rescue.solutions.retour_aristide import Retour_Aristide

logger = logging.getLogger(__name__)

Point = Tuple[float, float]
Cell = Tuple[int, int]
Bounds = Tuple[float, float, float, float]
Limits = Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]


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
    limits: Limits = (None, None, None, None)
    visited: bool = False


class Explorer_Aristide:
    CELL = 10.0
    CROSSING_DISTANCE = 40.0
    SURVEY_INTERVAL = 5
    SURVEY_ROW_SPACING = 5
    MIN_WALL_CELLS = 8
    MIN_EXIT_CELLS = 4
    STALL_STEPS = 20
    STALL_DISTANCE = 5.0
    SURVEY_STUCK_LIMIT = 1
    WAYPOINT_TOLERANCE = 30.0
    DOOR_TOLERANCE = 10.0
    OBSTACLE_DISTANCE = 50.0
    # PM TODO : set to 1 to avoid false negative and hitting real wall
    WALL_CONFIRM_SCANS = 1
    WALL_CLEAR_SCANS = 2
    WALL_MARGIN = 30.0
    HEADING_TOLERANCE = 0.2
    SEMANTIC_ANGLE_TOLERANCE = math.radians(FOV_SEMANTIC_SENSOR) / (
        RESOLUTION_SEMANTIC_SENSOR - 1
    )
    SEMANTIC_DISTANCE_TOLERANCE = 10.0
    RETURN_STATES = ("backtrack", "backtrack_branch", "resume")

    def __init__(self, mapper: Mapper_Aristide, estimator: MeasuredState):
        self.mapper = mapper
        self.estimator = estimator
        self.retour = Retour_Aristide()

        # Liste chaînée des points de parcours.
        self.path_start: Optional[PathNode] = None
        self.current: Optional[PathNode] = None
        self.active_issue: Optional[Issue] = None
        self.backtrack_target: Optional[PathNode] = None

        self.state = "start"
        self.modeexplore = True
        self.multiple_path = False
        self.targets: List[Point] = []
        self.route: List[Point] = []

        self.forward_active = False
        self.progress_origin: Optional[Point] = None
        self.progress_heading: Optional[float] = None
        self.progress_ticks = 0
        self.progress_pause = 0

        self.survey_row = 0
        self.survey_origin_row = 0
        self.survey_direction = 1
        self.survey_row_step = 1
        self.survey_next: Optional[Tuple[int, int, int]] = None
        self.survey_shifting = False
        self.survey_failed: Set[Cell] = set()
        self.survey_tick = 0
        self.survey_stuck = 0

        # Reprise après une interruption (secours d'un blessé).
        self.last_position: Optional[Point] = None
        self.saved_plan: Optional[Tuple[str, List[Point], List[Point]]] = None

    # ------------------------------------------------------------------
    # Interface publique
    # ------------------------------------------------------------------
    @property
    def is_done(self) -> bool:
        return self.state == "done"

    @property
    def journey(self) -> List[Point]:
        """Points découverts (porte, entrée, centre de chaque pièce) du départ à
        la pièce courante ; à parcourir à l'envers pour revenir au départ."""
        return Retour_Aristide.forward_points(self.current)

    def resume(self) -> None:
        """Reprise après un secours : rejoint le dernier point où l'exploration
        a été interrompue en suivant les points découverts, puis restaure
        l'état (pièce, cibles, trajet) d'alors."""
        if (self.last_position is None or self.estimator.position_ is None
                or self.state in ("start", "done", "resume")):
            return
        position = self._point(self.estimator.position_)
        if math.dist(position, self.last_position) <= self.WAYPOINT_TOLERANCE:
            return
        self.saved_plan = (self.state, list(self.targets), list(self.route))
        self.state = "resume"
        self._set_targets([])
        # PM TODO : prefer reaching last known exploring position with A* path
        # self.retour.start_forward(self.current, position, self.last_position)
        self._reset_progress()
        self.forward_active = False

    def scan(self, distances, angles, position, heading, detections=None) -> None:
        """Met à jour les cartes du ``mapper`` avec le balayage lidar ;
        ``detections`` (capteur sémantique) évite de figer drones, blessés et
        centre de secours comme des murs."""
        """Met à jour les cartes du ``mapper`` avec le balayage lidar."""
        if distances is None or angles is None or position is None or heading is None:
            return
        position = self._point(position)
        if not all(math.isfinite(value) for value in position) or not math.isfinite(heading):
            return

        free: Set[Cell] = {self._cell(position)}
        occupied: Set[Cell] = set()
        non_walls: Set[Cell] = set()
        entities = self._mobile_entities(detections)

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

        mapper = self.mapper
        for cell in free - occupied:
            mapper.map[cell] = 1
            if mapper.room_map.get(cell) == 255:
                count = mapper.wall_clear_scans.get(cell, 0) + 1
                if count >= self.WALL_CLEAR_SCANS:
                    mapper.room_map[cell] = 1
                    mapper.wall_clear_scans.pop(cell, None)
                else:
                    mapper.wall_clear_scans[cell] = count
            else:
                mapper.room_map[cell] = 1

        for cell in occupied:
            if cell in non_walls:
                # Entité mobile (drone, blessé, centre de secours) : pas un mur.
                mapper.map[cell] = 1
                mapper.wall_clear_scans.pop(cell, None)
                continue
            mapper.map[cell] = 255
            mapper.room_map[cell] = 255
            mapper.wall_clear_scans.pop(cell, None)
            # Un mur confirmé plusieurs fois est protégé des erreurs de
            # classification du capteur sémantique.
            count = mapper.wall_confirm_scans.get(cell, 0) + 1
            if count >= self.WALL_CONFIRM_SCANS:
                mapper.room_contact_walls.add(cell)
                mapper.wall_confirm_scans.pop(cell, None)
            else:
                mapper.wall_confirm_scans[cell] = count

        removed_wall = False
        for cell in non_walls:
            if cell in mapper.room_contact_walls:
                continue
            mapper.wall_clear_scans.pop(cell, None)
            mapper.wall_confirm_scans.pop(cell, None)
            if mapper.room_map.pop(cell, None) == 255:
                removed_wall = True

        for cell in mapper.contact_walls:
            mapper.map[cell] = 255
        for cell in mapper.room_contact_walls:
            mapper.room_map[cell] = 255

        if removed_wall and self.state == "survey" and self.current is not None:
            self.current.limits = (None, None, None, None)
            self.route = []

    @staticmethod
    def _mobile_entities(detections) -> List[Tuple[float, float]]:
        """(angle, distance) des entités sémantiques mobiles détectées."""
        entities: List[Tuple[float, float]] = []
        for data in detections or []:
            if (data.entity_type in (DroneSemanticSensor.TypeEntity.WOUNDED_PERSON,
                                     DroneSemanticSensor.TypeEntity.DRONE,
                                     DroneSemanticSensor.TypeEntity.RESCUE_CENTER)
                    and math.isfinite(data.angle) and math.isfinite(data.distance)
                    and data.distance > 0):
                entities.append((data.angle, data.distance))
        return entities

    def select_exploration_waypoint(self, distances=None, angles=None) -> List[Point]:
        """Fait avancer l'exploration et renvoie la liste des points à parcourir
        (vide si rien à faire). ``distances`` et ``angles`` ne sont pas utilisés :
        les obstacles sont déjà dans la carte via ``scan`` ; les paramètres sont
        conservés pour la compatibilité avec ``ExplorationMission``."""
        if self.state == "done" or self.estimator.position_ is None:
            return []
        position = self._point(self.estimator.position_)
        if self.state != "resume":
            self.last_position = position

        if self.state == "start":
            self.path_start = PathNode(entry=position)
            self.current = self.path_start
            self.modeexplore = True
            self.state = "survey"
            self._start_survey(position)

        assert self.current is not None

        if self.state in self.RETURN_STATES:
            points = self.retour.update(position)
            if points:
                self.forward_active = self._facing(position, points[0])
                return points
            self._finish_return()
            if self.state == "done":
                return []

        if self.state == "survey":
            self._survey_step(position)

        if not self.targets:
            self._advance_state(position)

        return self._plan(position)

    def _track_progress(self, position, heading) -> bool:
        """Détecte un blocage (avance sans déplacement) et fige alors l'obstacle
        dans la carte. Renvoie vrai si un obstacle vient d'être ajouté."""
        position = self._point(position)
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
                self._reset_progress()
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

        if self.state in self.RETURN_STATES:
            # Le retour suit des points déjà parcourus : l'obstacle est mobile
            # (autre drone) et ne doit pas être figé comme un mur.
            self._reset_progress()
            return False

        distance = self.OBSTACLE_DISTANCE + self.CELL / 2
        wall = self._cell((position[0] + distance * math.cos(heading),
                           position[1] + distance * math.sin(heading)))
        self.mapper.contact_walls.add(wall)
        self.mapper.room_contact_walls.add(wall)
        self.mapper.map[wall] = 255
        self.mapper.room_map[wall] = 255
        self._reset_progress()
        self.route = []
        if self.state == "survey":
            if self.targets:
                self.survey_failed.add(self._cell(self.targets[0]))
            self.targets = []
            self.survey_next = None
        logger.warning("Explorer: aucune progression ; obstacle ajouté à la carte")
        return True

    # ------------------------------------------------------------------
    # Machine à états
    # ------------------------------------------------------------------
    def _survey_step(self, position: Point) -> None:
        """Étapes 2-3 : zigzag jusqu'à connaître tout le périmètre de la pièce."""
        assert self.current is not None
        self.survey_tick += 1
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
            return
        if self.targets:
            return

        target = self._survey_target(position)
        if target is not None:
            self.survey_stuck = 0
            self._set_targets([target])
            return

        self.survey_failed.clear()
        self.survey_stuck += 1
        if self.survey_stuck >= self.SURVEY_STUCK_LIMIT:
            # Le zigzag ne peut plus progresser (mur non détecté, zone
            # inaccessible) : on finalise avec le meilleur périmètre connu.
            self.survey_stuck = 0
            forced = bounds if bounds is not None else self._fallback_bounds()
            if forced is not None:
                forced_issues, _ = self._perimeter(forced)
                self._finalize_room(forced, forced_issues)

    def _advance_state(self, position: Point) -> None:
        """Transitions déclenchées quand tous les points visés sont atteints."""
        assert self.current is not None

        if self.state == "centre":
            remaining = [issue for issue in self.current.issues if not issue.visited]
            if remaining:
                self.active_issue = remaining[0]
                self.state = "exit"
                self._set_targets([self.active_issue.centre])
                return
            ancestor = self._find_unvisited_ancestor()
            if ancestor is not None:
                self.backtrack_target = ancestor
                self.state = "backtrack_branch"
                self.retour.start(self.current, stop=ancestor)
            else:
                self.modeexplore = False
                self.state = "backtrack"
                self.retour.start(self.current)

        elif self.state == "exit":
            assert self.active_issue is not None
            self.active_issue.visited = True
            issue = self.active_issue
            crossing = (issue.centre[0] + issue.outward[0] * self.CROSSING_DISTANCE,
                        issue.centre[1] + issue.outward[1] * self.CROSSING_DISTANCE)
            self.state = "cross"
            self._set_targets([crossing])

        elif self.state == "cross":
            assert self.active_issue is not None
            # La position courante devient le départ d'une nouvelle pièce.
            new_node = PathNode(entry=position, previous=self.current,
                                incoming=self.active_issue)
            self.current.next = new_node
            self.current.visited = True
            self.current = new_node
            self.mapper.room_map = {}
            self.mapper.wall_clear_scans.clear()
            self.mapper.wall_confirm_scans.clear()
            self.mapper.room_contact_walls.clear()
            self.active_issue = None
            self.modeexplore = True
            self.state = "survey"
            self._start_survey(position)

    def _finish_return(self) -> None:
        """Transitions à l'arrivée d'un retour en arrière."""
        self._set_targets([])
        if self.state == "backtrack":
            self.state = "done"
        elif self.state == "backtrack_branch":
            assert self.backtrack_target is not None
            self.current = self.backtrack_target
            self.backtrack_target = None
            self.state = "centre"
        elif self.state == "resume":
            assert self.saved_plan is not None
            self.state, self.targets, self.route = self.saved_plan
            self.saved_plan = None

    def _facing(self, position: Point, target: Point) -> bool:
        """Vrai si le drone est orienté vers ``target`` (sinon il pivote sur
        place, ce qui ne compte pas comme une avance)."""
        heading = self.estimator.yaw_
        return (heading is not None and abs(normalize_angle(
            math.atan2(target[1] - position[1], target[0] - position[0]) - heading))
            <= self.HEADING_TOLERANCE)

    def _plan(self, position: Point) -> List[Point]:
        """Renvoie les points à parcourir pour atteindre le prochain point visé."""
        # Les portes se franchissent au plus près de leur centre, quelle que soit
        # la tolérance des autres points : sinon l'entrée de la pièce suivante
        # serait enregistrée avant le mur.
        tolerance = (self.DOOR_TOLERANCE if self.state in ("exit", "cross")
                     else self.WAYPOINT_TOLERANCE)
        while self.targets and math.dist(position, self.targets[0]) < tolerance:
            if self.state == "survey" and self.survey_next is not None:
                self.survey_row, self.survey_row_step, self.survey_direction = self.survey_next
                self.survey_next = None
                self.survey_shifting = False
            self.targets.pop(0)
            self.route = []
        if not self.targets:
            return []

        if not self.route:
            route = self._route(position, self.targets[0])
            if route is None:
                if self.state == "survey":
                    self.survey_failed.add(self._cell(self.targets[0]))
                    self.targets = []
                    self.survey_next = None
                elif self.state in ("exit", "cross"):
                    # Le centre d'une issue étroite n'a pas la marge exigée par
                    # la carte de navigation : on y va en ligne droite.
                    self.route = [self.targets[0]]
                else:
                    self.targets.pop(0)
                if not self.route:
                    return []
            else:
                self.route = route

        while self.route and math.dist(position, self.route[0]) < tolerance:
            self.route.pop(0)
        if not self.route:
            return []

        # Comme dans DroneBis, la rotation sur place ne compte pas comme une avance.
        self.forward_active = self._facing(position, self.route[0])
        return list(self.route)

    # ------------------------------------------------------------------
    # Géométrie de la pièce : murs, rectangle, issues
    # ------------------------------------------------------------------
    def _wall_lines(self, vertical: bool) -> List[float]:
        occupied = [cell for cell, value in self.mapper.room_map.items() if value == 255]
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

    def _wall_limits(self, entry: Point) -> Limits:
        """Murs gauche, bas, droite, haut qui entourent l'entrée et le drone."""
        xs = self._wall_lines(vertical=True)
        ys = self._wall_lines(vertical=False)
        margin = self.CELL
        position = self._point(self.estimator.position_) \
            if self.estimator.position_ is not None else entry

        left = [x for x in xs if x < min(entry[0], position[0]) - margin]
        right = [x for x in xs if x > max(entry[0], position[0]) + margin]
        bottom = [y for y in ys if y < min(entry[1], position[1]) - margin]
        top = [y for y in ys if y > max(entry[1], position[1]) + margin]
        detected = [max(left) if left else None, max(bottom) if bottom else None,
                    min(right) if right else None, min(top) if top else None]

        if self.current is None or self.current.entry != entry:
            return detected[0], detected[1], detected[2], detected[3]

        if self.current.incoming is not None:
            # Le mur traversé pour entrer dans la pièce borne le rectangle.
            issue = self.current.incoming
            for index, direction in enumerate((issue.outward[0], issue.outward[1],
                                               -issue.outward[0], -issue.outward[1])):
                if direction > 0:
                    boundary = issue.centre[index % 2]
                    value = detected[index]
                    if value is None:
                        detected[index] = boundary
                    elif index < 2:
                        detected[index] = max(value, boundary)
                    else:
                        detected[index] = min(value, boundary)

        self.current.limits = detected[0], detected[1], detected[2], detected[3]
        return self.current.limits

    def _bounds(self, entry: Point) -> Optional[Bounds]:
        left, bottom, right, top = self._wall_limits(entry)
        if left is None or bottom is None or right is None or top is None:
            return None
        return left, bottom, right, top

    def _perimeter(self, bounds: Bounds) -> Tuple[List[Issue], List[Point]]:
        """Issues du rectangle et points du périmètre encore jamais observés."""
        left, bottom, right, top = bounds
        room_map = self.mapper.room_map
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

            def at(offset: int, along: int) -> Cell:
                return (fixed_cell + offset, along) if vertical else (along, fixed_cell + offset)

            def finish_opening() -> None:
                if len(opening) >= self.MIN_EXIT_CELLS:
                    along = (opening[0] + opening[-1] + 1) * self.CELL / 2
                    centre = (fixed, along) if vertical else (along, fixed)
                    issues.append(Issue(centre, normal))
                opening.clear()

            for along in range(first, last):
                wall = any(room_map.get(at(offset, along)) == 255 for offset in (-1, 0, 1))
                free = all(room_map.get(at(offset, along)) == 1 for offset in (-2, 0, 2))
                if not wall and free:
                    opening.append(along)
                else:
                    finish_opening()
                    if not wall:
                        coordinate = (along + 0.5) * self.CELL
                        unobserved.append((fixed, coordinate) if vertical else (coordinate, fixed))
            finish_opening()
        return issues, unobserved

    def _fallback_bounds(self) -> Optional[Bounds]:
        """Complète les côtés jamais détectés par l'étendue déjà explorée."""
        assert self.current is not None
        left, bottom, right, top = self.current.limits
        free_cells = [cell for cell, value in self.mapper.room_map.items() if value == 1]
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
        """Étape 3 : enregistre le centre et les issues du nœud courant."""
        assert self.current is not None
        self.current.bounds = bounds
        self.current.centre = ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
        if self.current.incoming is not None:
            # L'issue par laquelle on est entré n'est pas une nouvelle issue.
            issues = [issue for issue in issues
                      if math.dist(issue.centre, self.current.incoming.centre)
                      > self.CROSSING_DISTANCE]
        self.current.issues = issues
        if len(issues) > 1:
            self.multiple_path = True
        self.state = "centre"
        self.survey_next = None
        self._set_targets([self.current.centre])

    # ------------------------------------------------------------------
    # Liste chaînée : issues restantes
    # ------------------------------------------------------------------
    def _find_unvisited_ancestor(self) -> Optional[PathNode]:
        node = self.current.previous if self.current is not None else None
        while node is not None:
            if any(not issue.visited for issue in node.issues):
                return node
            node = node.previous
        return None

    # ------------------------------------------------------------------
    # Zigzag et planification de trajet
    # ------------------------------------------------------------------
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
        room_map = self.mapper.room_map
        margin = self.WALL_MARGIN

        def eligible(cell: Cell) -> bool:
            x, y = self._cell_centre(cell)
            return (room_map.get(cell) == 1 and cell not in self.survey_failed
                    and self._clear_cell(cell)
                    and (left is None or x > left + margin)
                    and (right is None or x < right - margin)
                    and (bottom is None or y > bottom + margin)
                    and (top is None or y < top - margin))

        def reachable(cells: List[Cell]) -> Optional[Point]:
            for cell in cells:
                target = self._cell_centre(cell)
                if self._route(position, target) is not None:
                    return target
            return None

        if not self.survey_shifting:
            row = [cell for cell in room_map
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
            cells = [cell for cell in room_map if cell[1] == next_row and eligible(cell)]
            cells.sort(key=lambda cell: abs(self._cell_centre(cell)[0] - position[0]))
            target = reachable(cells)
            if target is not None:
                self.survey_next = (next_row, step, -self.survey_direction)
                return target
        return None

    def _route(self, start: Point, target: Point) -> Optional[List[Point]]:
        """A* sur la carte de navigation ; renvoie les points de virage puis la cible."""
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
                return self._simplify(source, cell, previous) + [target]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbour = cell[0] + dx, cell[1] + dy
                next_cost = cost + 1
                if not self._clear_cell(neighbour) or next_cost >= costs.get(neighbour, math.inf):
                    continue
                if limits is not None and self._outside(neighbour, limits):
                    continue
                costs[neighbour] = next_cost
                previous[neighbour] = cell
                heuristic = abs(neighbour[0] - destination[0]) + abs(neighbour[1] - destination[1])
                heapq.heappush(queue, (next_cost + heuristic, next_cost, neighbour))
        return None

    def _simplify(self, source: Cell, cell: Cell, previous: Dict[Cell, Cell]) -> List[Point]:
        cells: List[Cell] = []
        while cell != source:
            cells.append(cell)
            cell = previous[cell]
        cells.reverse()
        path: List[Point] = []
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
        return path

    def _outside(self, cell: Cell, limits: Limits) -> bool:
        x, y = self._cell_centre(cell)
        left, bottom, right, top = limits
        margin = self.WALL_MARGIN
        return ((left is not None and x <= left + margin)
                or (right is not None and x >= right - margin)
                or (bottom is not None and y <= bottom + margin)
                or (top is not None and y >= top - margin))

    def _clear_cell(self, cell: Cell) -> bool:
        """Cellule libre avec une marge de 2 cellules autour d'elle."""
        if self.mapper.map.get(cell) != 1:
            return False
        x, y = cell
        return all(self.mapper.map.get((x + dx, y + dy)) != 255
                   for dx in range(-2, 3) for dy in range(-2, 3)
                   if dx * dx + dy * dy <= 4)

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------
    @staticmethod
    def _point(value) -> Point:
        return float(value[0]), float(value[1])

    def _cell(self, point: Point) -> Cell:
        return math.floor(point[0] / self.CELL), math.floor(point[1] / self.CELL)

    def _cell_centre(self, cell: Cell) -> Point:
        return (cell[0] + 0.5) * self.CELL, (cell[1] + 0.5) * self.CELL

    def _set_targets(self, targets: List[Point]) -> None:
        self.targets = targets
        self.route = []

    def _reset_progress(self) -> None:
        self.progress_origin = None
        self.progress_heading = None
        self.progress_ticks = 0
        self.progress_pause = 0
