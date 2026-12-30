"""Communication interface for drone-to-drone coordination."""

from typing import Protocol
from dataclasses import dataclass


@dataclass(frozen=True)
class DroneStateMessage:
    """State broadcast from a single drone."""
    drone_id: int
    position_x: float
    position_y: float
    heading: float
    mission_type: str  # "EXPLORATION", "VICTIM_PICKUP", etc.
    carrying_victim: bool


@dataclass(frozen=True)
class ReceivedMessages:
    """Container for messages received from other drones."""
    drone_states: list[DroneStateMessage]


class CommunicationContext(Protocol):
    """What the communicator can read from the drone."""
    
    @property
    def pose(self):
        """Current state estimate with position and heading."""
        ...
    
    @property
    def intent(self):
        """Current mission intent."""
        ...
    
    @property
    def tick_observations(self):
        """Current sensor observations."""
        ...


class Communicator(Protocol):
    """Interface for drone communication subsystem.
    
    Implementations must provide methods defined here and return specified values.
    Can be swapped in through assembly.py without changing calling code.
    """
    
    def update(self, drone: CommunicationContext) -> ReceivedMessages | None:
        """Process incoming messages and prepare outgoing broadcast.
        
        Returns received messages from other drones, or None if no communication.
        Called once per tick before mission selection.
        """
        ...
    
    def get_broadcast_message(self, drone: CommunicationContext) -> DroneStateMessage | None:
        """Prepare message to broadcast to other drones.
        
        Returns state message to send, or None if communication disabled.
        Called by define_message_for_all() in the drone.
        """
        ...