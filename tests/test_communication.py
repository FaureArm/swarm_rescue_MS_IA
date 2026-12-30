"""Test basic communication functionality."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from swarm_rescue.solutions.communication.interface import (
    DroneStateMessage,
    ReceivedMessages,
)
from swarm_rescue.solutions.communication.basic_communicator import BasicCommunicator


class MockDrone:
    """Mock drone for testing communication."""
    
    def __init__(self):
        self.pose = type('Pose', (), {
            'position': (10.0, 20.0),
            'heading': 1.57,
        })()
        self.intent = type('Intent', (), {
            'mission': type('MissionType', (), {'name': 'EXPLORATION'})(),
        })()
        self.tick_observations = None


def test_broadcast_message():
    """Test that broadcast message is created correctly."""
    communicator = BasicCommunicator()
    drone = MockDrone()
    
    message = communicator.get_broadcast_message(drone)
    
    assert message is not None, "Should create a message"
    assert isinstance(message, DroneStateMessage), "Should be DroneStateMessage type"
    assert message.position_x == 10.0, "Position X should match"
    assert message.position_y == 20.0, "Position Y should match"
    assert message.heading == 1.57, "Heading should match"
    assert message.mission_type == "EXPLORATION", "Mission type should match"
    
    print("✓ Broadcast message test passed")


def test_update_returns_received_messages():
    """Test that update returns received messages container."""
    communicator = BasicCommunicator()
    drone = MockDrone()
    
    result = communicator.update(drone)
    
    assert result is not None, "Should return ReceivedMessages"
    assert isinstance(result, ReceivedMessages), "Should be ReceivedMessages type"
    assert isinstance(result.drone_states, list), "drone_states should be a list"
    
    print("✓ Update test passed")


def test_no_pose_returns_none():
    """Test that None pose results in None message."""
    communicator = BasicCommunicator()
    drone = MockDrone()
    drone.pose = None
    
    message = communicator.get_broadcast_message(drone)
    
    assert message is None, "Should return None when pose is None"
    
    print("✓ No-pose test passed")


if __name__ == "__main__":
    print("Running communication interface tests...\n")
    
    try:
        test_broadcast_message()
        test_update_returns_received_messages()
        test_no_pose_returns_none()
        
        print("\n✅ All communication tests passed!")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)