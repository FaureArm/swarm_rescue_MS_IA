# Drone solutions

`MyDroneEval` runs the Swarm Rescue solution. Each drone has its own occupancy
grid, estimator, mission state and navigator. The default policy explores
frontiers, picks up detected victims and carries them to a rescue center.

## How a control tick works

1. **Read sensors and estimate pose.** `RescueDrone` reads the measured sensors.
   The scan-matching estimator tracks pose using odometry and LiDAR, with a
   GPS, compass and Kalman estimate for initialisation and fallback.
2. **Update the world model.** The LiDAR mapper updates the occupancy grid and
   periodically refreshes frontiers. Semantic tracking projects visible wounded
   people into world coordinates and remembers the first observed rescue center.
3. **Choose a mission and produce an intent.** The generalist policy selects
   exploration, victim pickup, victim rescue or return to base. The active
   mission provides a destination, movement mode and grasper command. If
   exploration has no eligible frontier, the drone heads home and checks again
   on each frontier refresh. A visible victim can interrupt exploration or return.
4. **Navigate and control.** Weighted A* plans routes on the occupancy grid
   using clearance costs. The waypoint follower tracks the route. Pickup and
   the final approach to a visible rescue center use direct movement. The PD
   controller turns the motion reference and grasper intent into simulator commands.

Reactive obstacle avoidance, map sharing and coordinated task assignment are
future work.

## Where to start

| Location | Responsibility |
| --- | --- |
| [my_drone_eval.py](my_drone_eval.py) and [drone.py](drone.py) | Simulator entry point and control loop |
| [assembly.py](assembly.py) | Per-drone component construction and injection |
| [localisation/](localisation/) | Pose estimation with scan matching and Kalman filtering |
| [mapping/](mapping/), [perception/](perception/) and [worldModel/](worldModel/) | Occupancy grid, semantic detections and the world view used by missions |
| [manager/](manager/) | Mission selection, transitions and per-mission state |
| [navigation/](navigation/) and [control/](control/) | Global planning, path following and actuator commands |
| [common/config.py](common/config.py) and [common/data_types.py](common/data_types.py) | Tuning parameters and shared data types |
| [visualisation/](visualisation/) | Optional occupancy grid and navigation debug plots |

## Run locally

From the repository root with the project environment installed:

```bash
PYGLET_AUDIO=silent SWARM_RESCUE_USE_SHADERS=0 SWARM_RESCUE_ALLOW_TRUE_STATE=0 \
  .venv/bin/python -m swarm_rescue.launcher --config config/test_exploration_eval_plan.yml --seed 42
```

This uses CPU sensor calculations and blocks ground-truth access during control.
Omit `--config` to use the default evaluation plan, or add `--headless` to hide
the window. Headless runs still need an OpenGL context. Set `DEBUG_PLOT_ENABLED`
in [common/config.py](common/config.py) to inspect the occupancy grid and
navigation outputs.

Run the solution checks from the repository root:

```bash
PYGLET_AUDIO=silent MPLBACKEND=Agg .venv/bin/python -m pytest -q \
  tests/test_modular_pipeline.py tests/test_grid.py tests/test_participant_api.py
```
