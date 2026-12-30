"""Watch a drone retain a live message after the radio link drops.

Run from the repository root with:
    uv run python -m examples.example_communication_reference
"""

from dataclasses import dataclass
from math import dist

from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.simulation.drone.drone_motionless import DroneMotionless
from swarm_rescue.simulation.gui_map.closed_playground import ClosedPlayground
from swarm_rescue.simulation.gui_map.gui_sr import GuiSR
from swarm_rescue.simulation.gui_map.map_abstract import MapAbstract
from swarm_rescue.simulation.utils.constants import RANGE_COMMUNICATION
from swarm_rescue.simulation.utils.misc_data import MiscData


START_POSITIONS = ((-310, 0), (-265, 0))
FLIGHT_TICKS = 160
END_PAUSE_TICKS = 180
LOG_INTERVAL = 10


@dataclass
class PositionMessage:
    gps: tuple[float, float] | None = None


class MovingSender(DroneMotionless):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.payload = PositionMessage()

    def define_message_for_all(self) -> PositionMessage:
        return self.payload

    def control(self) -> CommandsDict:
        gps = self.measured_gps_position()
        if gps is not None:
            # Keep sending the same object and update one field each tick.
            self.payload.gps = (float(gps[0]), float(gps[1]))
        commands = super().control()
        if self.elapsed_timestep <= FLIGHT_TICKS:
            commands["forward"] = 0.30
        return commands


class StationaryReceiver(DroneMotionless):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.retained_message: PositionMessage | None = None
        self.last_delivery_tick: int | None = None
        self.gps_at_last_delivery: tuple[float, float] | None = None
        self.had_delivery = False

    def report(self, tick: int, distance: float) -> None:
        inbox = self.communicator.received_messages
        fresh = bool(inbox)
        if fresh:
            self.retained_message = inbox[0][1]
            self.last_delivery_tick = tick
            self.gps_at_last_delivery = self.retained_message.gps

        should_report = fresh != self.had_delivery or tick % LOG_INTERVAL == 0
        if self.retained_message is not None and should_report:
            print(
                f"{tick:4d} | {distance:10.1f} | {'yes' if fresh else 'no':>5} | "
                f"{self.last_delivery_tick:13} | "
                f"{format_position(self.gps_at_last_delivery):>17} | "
                f"{format_position(self.retained_message.gps):>17}",
                flush=True,
            )
        self.had_delivery = fresh


def format_position(gps: tuple[float, float] | None) -> str:
    if gps is None:
        return "-"
    return f"({gps[0]:.1f}, {gps[1]:.1f})"


class ReferenceDemoMap(MapAbstract):
    def __init__(self):
        super().__init__(drone_type=MovingSender, seed=42)
        self._size_area = (900, 600)
        self._max_timestep_limit = FLIGHT_TICKS + END_PAUSE_TICKS
        self._number_drones = 2
        self._number_wounded_persons = 0
        self._playground = ClosedPlayground(
            size=self._size_area, use_shaders=False, seed=self.seed
        )

        misc = MiscData(
            size_area=self._size_area, number_drones=self._number_drones,
            max_timestep_limit=self._max_timestep_limit,
            max_walltime_limit=self._max_walltime_limit,
        )
        self.receiver = StationaryReceiver(identifier=0, misc_data=misc)
        self.sender = MovingSender(identifier=1, misc_data=misc)
        self._drones = [self.receiver, self.sender]
        for drone, position in zip(self._drones, START_POSITIONS):
            self._playground.add(drone, (position, 0.0))


class ReferenceDemoView(GuiSR):
    def __init__(self, demo: ReferenceDemoMap):
        super().__init__(the_map=demo, draw_com=True, draw_gps=True)
        self.demo = demo

    def on_update(self, delta_time: float) -> None:
        prior_tick = self.elapsed_timestep
        super().on_update(delta_time)
        if self.elapsed_timestep <= prior_tick or self.has_crashed:
            return
        # Ground truth is used only by the viewer to explain the radio cutoff.
        receiver, sender = self.demo.receiver, self.demo.sender
        distance = dist(receiver.true_position(), sender.true_position())
        receiver.report(self.elapsed_timestep, distance)


def main() -> None:
    print(f"Drone 0 stays still. Drone 1 flies right. Radio range: < {RANGE_COMMUNICATION} px.")
    print("Watch the retained GPS keep changing as fresh delivery stops.")
    print("tick | distance px | fresh | last delivery | GPS upon delivery |      retained GPS")
    view = ReferenceDemoView(ReferenceDemoMap())
    view.run()
    if view.has_crashed:
        raise RuntimeError(view.error_msg)


if __name__ == "__main__":
    main()
