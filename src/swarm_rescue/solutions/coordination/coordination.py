"""Task records shared by the registry and swarm coordination."""

from dataclasses import dataclass
from enum import Enum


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
    last_update counter starts at -1 to diff bad init, and increases when the record changes.
    """

    task_id: str
    kind: TaskKind
    destination: tuple[float, float]
    status: TaskStatus = TaskStatus.AVAILABLE
    assigned_drone_id: int | None = None
    last_update: int = -1 # lets a drone distinguish a newer task update from an older task record carried in a newer message