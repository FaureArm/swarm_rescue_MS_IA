# Swarm Rescue drone solution

Each drone explores LiDAR frontiers, approaches visible victims and carries them
to a rescue center. The solution keeps an independent map, pose estimate and
mission state for each drone. [MyDroneEval](my_drone_eval.py) is the simulator
entry point. [Assembly](assembly.py) chooses the implementations and creates
fresh components when a drone is constructed or reset.

## Run locally

Run these commands from the repository root.

```bash
# Default evaluation plan (all drones configured by each map)
uv run python -m swarm_rescue.launcher

# Exploration test
uv run python -m swarm_rescue.launcher --config config/test_exploration_eval_plan.yml --seed 42

# Exploration test with a single drone
uv run python -m swarm_rescue.launcher --config config/test_exploration_eval_plan.yml --seed 42 --single-drone

# Special zones test (no communication, no GPS and kill zones)
uv run python -m swarm_rescue.launcher --config config/test_special_zones_eval_plan.yml --seed 42
```

Prefix any launcher command with `PYGLET_AUDIO=silent SWARM_RESCUE_USE_SHADERS=0
SWARM_RESCUE_ALLOW_TRUE_STATE=0` to mute audio, use CPU sensor calculations and
block ground-truth access during control. Add `--headless` to hide the window.
Headless runs still need an OpenGL context. Set `DEBUG_PLOT_ENABLED` in
[common/config.py](common/config.py) to inspect the occupancy grid and navigation
outputs.

## How the modules work together

[RescueDrone.control()](drone.py) calls the modules in a fixed order on each
simulator tick. Modules exchange records defined in [common/data_types.py](common/data_types.py).
The context protocols in each package describe which fields a module can use.

```mermaid
flowchart LR
    O["Measured sensors → Observations"] --> L[Localisation]
    O --> W["World model"]
    L -->|StateEstimate| W
    W -->|WorldView| M["Mission manager"]
    M -->|MissionIntent| N[Navigation]
    M -->|Grasper and facing intent| C[Control]
    N -->|NavigationResult| C
    C --> A[Simulator commands]
    N -.->|Feedback on the next tick| M
```

Destinations and routes use world `[x, y]` positions in pixels. Occupancy and
traversal arrays are indexed by grid cell `[x, y]`. Use the grid's coordinate
conversion methods at that boundary. Treat arrays and maps borrowed through
context records as read-only.

When pose is unavailable, the world model retains the grid and omits wounded
positions for that tick. Mission updates pause, and control sends zero movement
while preserving the observed grasper state.

## Extend a module

Start with the module's interface and the records it exchanges. Keep tuning
defaults in [common/config.py](common/config.py), per-drone instances in
[assembly.py](assembly.py), and the tick order in [drone.py](drone.py).
If a module needs a new input, add it to the appropriate shared record or
context protocol, update its producer, then update the consumers. Document its
units, when it is available, and what a missing value means.

The names `NewEstimator`, `NewMission` and similar names below stand for
implementations supplied by the contributor.

### Localisation

Localisation transforms measured `Observations` into a `StateEstimate`.
The current [scan-matching estimator](localisation/slam/scan_matching_estimator.py)
uses odometry and LiDAR for tracking, with GPS, compass and Kalman estimation
for initialisation and fallback.

1. **Implement.** Make `NewEstimator.update(context)` satisfy
   [`Localisation`](localisation/localisation.py). Read `context.tick_observations`
   and return position in world pixels, yaw in radians, and velocity in pixels
   per tick. Return `None` when a complete estimate is unavailable.
2. **Wire it in.** Instantiate `NewEstimator` in `build_components()` and assign
   it to `DroneComponents.localisation`. The same estimate feeds mapping,
   perception, mission selection, navigation and control.
3. **Verify.** Exercise startup, valid readings, missing readings and recovery.
   Check both the returned pose and the downstream response to `None`.

### Mapping

[`LidarMapper`](mapping/lidarMapper.py) integrates LiDAR using the estimated
pose and publishes the [occupancy grid](mapping/occupancyGrid.py), frontier mask
and frontier revision. Exploration uses the frontier revision to recognise a
refresh. The navigator uses the grid's planning revision when deciding whether
to rebuild its traversal costs for a planning request.

1. **Implement.** Change scan integration in the mapper and cell evidence or
   classification in the grid. A replacement `NewMapper` implements
   [`Mapping`](mapping/mapping.py). Its `integrate()` method receives pose,
   scan ranges, bearings and timestep. Its properties expose the grid and
   frontier state.
2. **Wire it in.** Construct the mapper in `build_components()` and pass it
   to `WorldModel(mapper, tracker)`. Keep the frontier revision coupled to
   publishing a refreshed mask.
3. **Verify.** Feed a deterministic scan and check free cells, occupied
   endpoints, coordinate conversion and frontier revision. The
   [grid tests](../../../tests/test_grid.py) cover cell and coordinate behavior.

### Perception and world model

[`semantic_detections()`](perception/semanticDetection.py) translates simulator
hits into `Detection` records. The tracker projects detections into world
coordinates. [`WorldModel`](worldModel/worldModel.py) calls the mapper and
tracker, then publishes `WorldView`. Visible wounded positions are refreshed
each tick. The first observed rescue-center position persists.

1. **Implement.** For a new observation kind, add an `ObjectKind` and update
   the simulator-to-solution mapping in `semantic_detections()`. Process it in
   the tracker. For a change to what the tracker returns, update
   [`ObjectTracking`](perception/perception.py) and its caller together.
2. **Wire it in.** Select the tracker in `build_components()` and pass it to
   `WorldModel`. If downstream modules need the result, add it to
   `WorldView` and populate it in `WorldModel.update()`. Consumers can then
   access it through `context.world`.
3. **Verify.** Use a known pose and detection to check the world coordinates.
   Check the field when a detection disappears or the pose becomes unavailable,
   according to the field's intended lifetime.

### Mission selection and execution

[`MissionManager`](manager/missionManager.py) and
[`GeneralistPolicy`](manager/missionSelection.py) form a finite state machine.
The manager runs the selected mission. The policy selects the active mission
before execution and may select again after a result other than `RUNNING`.
Several transitions can happen on one tick, and only the final intent reaches
navigation.

1. **Implement.** Add a `MissionType` member and implement a class under
   [`manager/missions/`](manager/missions/) that satisfies
   [`Mission.update(context) -> MissionResult`](manager/missions/missions.py).
   Store progress on the mission instance. Return a `MissionIntent` for the
   current tick and a `MissionStatus` for the policy.
2. **Wire it in.** In `build_mission_manager()`, register the new member and
   a fresh mission instance. Update the selection policy with the entry,
   interruption and exit conditions. Every mission the policy selects needs
   a registered implementation.
3. **Verify.** Test entry, continuation and exit. Navigation feedback comes
   from the previous tick. Before acting on `ARRIVED` or `BLOCKED`, check
   that `context.previous_mission` and the prior navigation request match
   the goal your mission is waiting on. Exercise a same-tick handoff to
   check that transition rules do not form a cycle.

For example, add `MissionType.NEW_MISSION: NewMission(...)` to the
`missions` dictionary passed to `MissionManager` in `build_mission_manager()`.

`MissionResult(intent)` defaults to `RUNNING`. Use `NO_OBJECTIVE` when a
mission has no goal, and define the policy's response. For `DIRECT`
movement, navigation reports `FOLLOWING`. Use the mission's own completion
condition when it needs to know whether a direct action succeeded.

To change mission priorities, pass a
`MissionSelectionPolicy` to `build_mission_manager(selection_policy=...)`.
To change where exploration proposes to go, pass an implementation of
[`ExplorationPolicy`](manager/missions/exploration/explorationPolicy.py)
as the explorer. Its `candidates()` method returns world-coordinate destinations.

### Navigation

[`Navigator`](navigation/route_navigation.py) converts the mission intent
into a `NavigationResult`. In `PLANNED` mode, Weighted A* produces a route,
[`WaypointProfile`](navigation/path_follower/waypoints.py) prepares waypoints,
and the follower generates a `MotionReference`. `DIRECT` forwards a position
target. `IDLE` clears the route.

| Change | Implement | Wire it in |
| --- | --- | --- |
| Route search | Implement [`PathPlanner.plan_path()`](navigation/global_planner/global_planner.py). The grid-indexed traversal array uses positive values for allowed cells and zero for blocked cells. Return ordered world coordinates with the exact start and goal, or `None`. | Pass the instance as `build_components(..., planner=NewPlanner())`. |
| Waypoint spacing or speed targets | Modify `WaypointProfile.prepare()` or `calculate_speeds()`. | Pass the configured profile to `Navigator` in `build_components()`. |
| Following waypoints | Implement [`Tracking`](navigation/path_follower/path_follower.py). `load()` replaces the route and resets progress. `track(pose)` returns a motion reference. | Pass a fresh follower instance to `Navigator` in `build_components()`. |
| Route reuse, arrival and retry rules | Update the navigator's handling of `MissionIntent` and `NavigationStatus`. | The manager receives the resulting status on the next tick. |

**Verify.** Use a clear route, a blocked route, and a destination change to
check the results returned to the manager and controller. For a follower or
waypoint change, check progress along a route with a turn and after route
replacement. The [pipeline tests](../../../tests/test_modular_pipeline.py)
show how to inject a planner and check both reachable and blocked goals.

### Control

[`PDController`](control/pd.py) combines pose, the navigation motion reference
and mission intent into body-frame movement and a grasper command.

1. **Implement.** For a control-law change, work in `pd.py`. A replacement
   `NewController` implements [`Control.update(context)`](control/controller.py)
   and returns `CommandsDict` with `forward`, `lateral`, `rotation` and
   `grasper`. Keep the grasper command tied to mission intent.
2. **Wire it in.** Set `controller` in `build_components()`. Put tunable gains
   and limits in `common/config.py`.
3. **Verify.** Check movement at nonzero yaw, a valid pose without a motion
   reference, and unavailable pose. The current PD controller brakes when
   a pose is available without a target. Without pose, it sends zero motion
   and still forwards the grasper command.

### Visualisation

[`DebugDraw`](visualisation/debug_draw.py) reads the current pose, world,
intent and navigation result after command calculation.

1. **Implement.** For an existing plot change, update the artists in
   `DebugDraw`. A replacement renderer implements
   [`Visualization.update(context)`](visualisation/visualisation.py) using
   the fields on `DebugContext`.
2. **Wire it in.** Construct the renderer under the debug flag in
   `build_components()`. Enable it through `DEBUG_PLOT_ENABLED` in
   `common/config.py`.
3. **Verify.** Render a tick with data and a tick without it. Check that
   outdated routes, goals or other overlays clear when their inputs disappear.

### Local planning, communication and coordination

The [local planner](navigation/local_planner/local_planner.py),
[communication](communication/communication.py) and
[coordination](coordination/coordination.py) have no active implementation
in the default pipeline. Extending one requires defining its inputs, output
and tick placement in addition to implementing the module.

| Module | Integration boundary | What to verify |
| --- | --- | --- |
| Local planning | Navigation produces the motion reference that control consumes. Define the local planner's inputs and call it at the appropriate point in navigation. | Check the motion reference on a clear route and when the module changes it. |
| Communication | The simulator calls [`define_message_for_all()`](../../../API.md#9-communication) for outgoing messages and exposes received messages through the communicator. The default solution sends `None`. | Check normal delivery and behavior with absent, invalid or disabled messages. |
| Coordination | The mission selection policy is where any coordination input would affect the active mission. Define which fields it needs before extending the selection context. | Check that the policy has a defined response with and without coordination input. |

## Verify a change

Run the focused checks from the repository root with the dev dependencies
installed. The pipeline tests exercise mission handoffs and planner substitution,
the grid tests cover mapping operations, and the participant API tests check
that solution code uses the simulator's public interface.

```bash
PYGLET_AUDIO=silent MPLBACKEND=Agg uv run --extra dev python -m pytest -q \
  tests/test_modular_pipeline.py tests/test_grid.py tests/test_participant_api.py
```
