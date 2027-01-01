"""Per-drone coordination and local task discovery."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import dist, isfinite
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from ..common.data_types import WorldView

class DroneCoordination:
    """Own and update the task registry for one drone."""

    def __init__(self, match_distance_px: float) -> None:
        self._task_registry = TaskRegistry(match_distance_px)

    def update(self, world: WorldView, timestep: int) -> None:
        self._task_registry.update_from_world(world, timestep)

class TaskKind(Enum):
    VICTIM_RESCUE = "victim_rescue"
    EXPLORATION = "exploration"


class TaskStatus(Enum):
    AVAILABLE = "available"
    ASSIGNED = "assigned"
    COMPLETED = "completed"
    INVALIDATED = "invalidated"


@dataclass(frozen=True)
class TaskRecord:
    """Snapshot of one swarm objective.
    NB: these only concern SHARED tasks; local drone obj such as "return to base" are not represented here.
    The task ID stays stable across updates. The destination is an (x, y)
    point in world pixels. The assignee is a drone identifier when present.
    last_update is the simulator tick when the record changed, or -1 before initialization.
    """

    task_id: str
    kind: TaskKind
    destination: tuple[float, float]
    status: TaskStatus = TaskStatus.AVAILABLE
    assigned_drone_id: int | None = None
    last_update: int = -1 # lets a drone distinguish a newer task update from an older task record carried in a newer message


class TaskRegistry:
    """Keep tasks discovered by one drone for the duration of a round."""

    def __init__(self, match_distance_px: float) -> None:
        self._match_distance_px = match_distance_px
        self._tasks: dict[str, TaskRecord] = {}

    def snapshot(self) -> tuple[TaskRecord, ...]:
        """Return the known tasks as an immutable snapshot."""
        return tuple(self._tasks.values())

    def find_victim_task(self, destination: tuple[float, float]) -> TaskRecord | None:
        """Find the nearest victim task within the matching distance."""
        closest_task = None
        closest_distance = self._match_distance_px
        for task in self._tasks.values():
            if task.kind is not TaskKind.VICTIM_RESCUE:
                continue
            distance = dist(destination, task.destination)
            if distance <= closest_distance:
                closest_task = task
                closest_distance = distance
        return closest_task

    def update_from_world(self, world: WorldView, timestep: int) -> None:
        """Register visible victims that do not match an existing task."""
        if timestep < 0:
            raise ValueError("A task discovery requires a non-negative simulator tick")

        for x, y in world.wounded:
            if not (isfinite(x) and isfinite(y)):
                continue
            destination = (float(x), float(y))
            if self.find_victim_task(destination) is None:
                task = TaskRecord(
                    task_id=uuid4().hex,
                    kind=TaskKind.VICTIM_RESCUE,
                    destination=destination,
                    last_update=timestep,
                )
                self._tasks[task.task_id] = task
