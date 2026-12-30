from collections.abc import Iterable

from .communication import DroneStateMessage, ReceivedState


class DroneCommunication:
    """Store the latest outgoing state and the previous step's deliveries."""

    def __init__(self) -> None:
        self.outgoing: DroneStateMessage | None = None
        self.received: tuple[ReceivedState, ...] = ()

    def publish(self, state: DroneStateMessage) -> None:
        self.outgoing = state  # Reference version.
        # self.outgoing = deepcopy(state)  # Snapshot version (import deepcopy from copy).

    def update_received_messages(self, messages: Iterable[tuple[int, object]]) -> None:
        self.received = tuple(
            (sender_id, state)
            for sender_id, state in messages
            if isinstance(state, DroneStateMessage)
        )
