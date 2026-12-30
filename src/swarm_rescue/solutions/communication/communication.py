"""Contract and message data for exchanging each drone's latest state.

On each regular simulator tick:
1. The simulator calls `define_message_for_all()` on every drone to collect
   the outgoing state prepared during the previous control tick.
2. Each drone runs `control()`. It reads the previous step's deliveries and
   prepares its next outgoing state with `publish()`.
3. After the physics step, the simulator delivers the messages collected in
   step 1. Receivers can read those messages during the next `control()` call.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from ..common.data_types import MissionType, MovementMode, NavigationStatus

if TYPE_CHECKING:
    from ..mapping.occupancyGrid import OccupancyGrid


Point = tuple[float, float]


@dataclass(frozen=True)
class DroneStateMessage:
    """Data from one completed control tick, with positions in world pixels."""

    timestep: int
    position: Point | None = None
    yaw: float | None = None
    velocity: Point | None = None
    mission: MissionType | None = None
    movement_mode: MovementMode = MovementMode.IDLE
    goal: Point | None = None
    navigation_status: NavigationStatus = NavigationStatus.IDLE
    navigation_target: Point | None = None
    frontier_goals: tuple[Point, ...] = ()
    wounded: tuple[Point, ...] = ()
    rescue_center: Point | None = None
    holding_wounded: bool = False
    local_ogm: OccupancyGrid | None = None


ReceivedState = tuple[int, DroneStateMessage]


class Communication(Protocol):
    """The interface between the drone control loop and its message storage."""

    @property
    def outgoing(self) -> DroneStateMessage | None:
        """Return the state for the next broadcast, if one is ready."""
        ...

    @property
    def received(self) -> tuple[ReceivedState, ...]:
        """Return sender IDs and states delivered in the previous step."""
        ...

    def publish(self, state: DroneStateMessage) -> None:
        """Prepare the state for the next call to `define_message_for_all()`."""
        ...

    def update_received_messages(self, messages: Iterable[tuple[int, object]]) -> None:
        """Replace the inbox with valid deliveries from the previous step."""
        ...
