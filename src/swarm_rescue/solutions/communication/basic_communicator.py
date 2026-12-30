"""Basic drone-to-drone communication implementation."""

from .interface import CommunicationContext, Communicator, DroneStateMessage, ReceivedMessages


class BasicCommunicator(Communicator):
    """Simple broadcast-based communication.
    
    Drones broadcast their state and receive states from others.
    No coordination logic yet - just raw data exchange.
    """
    
    def __init__(self):
        self._last_received: list[DroneStateMessage] = []
    
    def update(self, drone: CommunicationContext) -> ReceivedMessages | None:
        """Process incoming messages (placeholder - simulator handles this)."""
        # In a real implementation, would process received messages here
        # For now, return empty container
        return ReceivedMessages(drone_states=self._last_received)
    
    def get_broadcast_message(self, drone: CommunicationContext) -> DroneStateMessage | None:
        """Broadcast current drone state."""
        if drone.pose is None:
            return None
        
        # Extract position and heading from state estimate
        pose = drone.pose
        position = getattr(pose, 'position', None)
        heading = getattr(pose, 'heading', 0.0)
        
        if position is None or len(position) < 2:
            return None
        
        # Determine mission type from intent
        mission_type = "IDLE"
        if hasattr(drone.intent, 'mission') and drone.intent.mission is not None:
            mission_type = str(drone.intent.mission.name)
        
        # Check if carrying victim (would need to track this in actual implementation)
        carrying_victim = False
        
        return DroneStateMessage(
            drone_id=0,  # Would be set by simulator
            position_x=float(position[0]),
            position_y=float(position[1]),
            heading=float(heading),
            mission_type=mission_type,
            carrying_victim=carrying_victim,
        )