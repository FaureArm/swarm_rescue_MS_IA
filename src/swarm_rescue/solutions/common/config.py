"""Tuning defaults for the drone solution."""

# --- World model and LiDAR mapping ---

DEFAULT_MAP_SIZE = (2000, 2000)  # Width and height in px without map metadata
GRID_PADDING_PX = 100  # Total noise buffer added to each dimension
LIDAR_HIT_RANGE_PX = 275  # Reject distant hits in mapping and scan matching
HIT_INFLATION_CELLS = 2  # Spread hit evidence around the endpoint
# Custom evidence increments or bounds use the NumPy integration path
OCCUPIED_LOG_ODDS_INCREMENT = 0.5
FREE_LOG_ODDS_DECREMENT = 0.5
MIN_LOG_ODDS = -5.0  # Clamp accumulated evidence
MAX_LOG_ODDS = 5.0
FREE_LOG_ODDS_THRESHOLD = -0.1  # Observed cells between thresholds are uncertain
OCCUPIED_LOG_ODDS_THRESHOLD = 0.1
WOUNDED_FREE_RADIUS_PX = 28.0  # LiDAR hits/cells around a detected wounded person are treated as free space

# --- Mission and frontier exploration ---

FRONTIER_UPDATE_INTERVAL = 100  # Ticks between frontier updates
FRONTIER_ARRIVAL_PX = 35.0  # Switch goals within this distance
MINIMUM_CLUSTER_SIZE = 50  # Min frontier cells required per cluster
MINIMUM_DISTANCE_PX = 50.0  # Ignore candidates closer than this

# Room exploration
ROOM_CELL_PX = 15  # Tile size for room analysis
ROOM_MIN_WALL_CELLS = 8  # Total hits needed to count a wall
ROOM_MIN_WALL_RUN_CELLS = 4  # Consecutive hits needed in that wall
ROOM_MIN_EXIT_CELLS = 4  # Minimum opening width in tiles
ROOM_ROW_SPACING_CELLS = 4  # Spacing between survey rows
ROOM_CROSSING_PX = 40  # Target distance past a doorway
ROOM_FRONTIER_VIEW_RADIUS_PX = 65  # Search radius for a viewpoint
ROOM_FRONTIER_VIEW_MARGIN_PX = 12  # Buffer from walls and unknown space

# --- Localisation ---

# Kalman filter noise and initial uncertainty
KALMAN_GPS_BIAS_PHI = 0.98  # GPS bias correlation per tick
KALMAN_GPS_BIAS_STD_PX = 5.0
KALMAN_GPS_WHITE_STD_PX = 0.2
KALMAN_ACCEL_STD_PX_PER_TICK_SQ = 4.0
KALMAN_VELOCITY_MIN_STD_PX_PER_TICK = 0.2
KALMAN_VELOCITY_ANGLE_STD_RAD = 0.156  # Combined odometer and compass error
KALMAN_INITIAL_VELOCITY_VARIANCE = 4.0

# Scan matching (ICP)
ICP_MIN_POINTS = 12  # Minimum scan hits and usable matches
ICP_SURFACE_NEIGHBOURS = 6  # Neighbours used to estimate wall normals
ICP_MAX_SURFACE_EIGENVALUE_RATIO = 0.15  # Reject points outside linear surfaces
ICP_MATCH_DISTANCE_PX = 12.0
ICP_HUBER_THRESHOLD_PX = 3.0  # Downweight larger residuals
ICP_MAX_ITERATIONS = 20
ICP_TRANSLATION_TOLERANCE_PX = 0.05  # Convergence thresholds
ICP_HEADING_TOLERANCE_RAD = 0.001
ICP_MIN_OVERLAP = 0.35
ICP_MAX_WALL_RMSE_PX = 4.0
ICP_MAX_ODOMETRY_TICKS = 10  # Maximum ticks without a match before fallback
ICP_REFERENCE_DISTANCE_PX = 20.0  # Refresh the reference after moving or turning
ICP_REFERENCE_TURN_DEG = 10

# --- Navigation and path following ---

CLEARANCE_PX = 30.0  # Penalise free cells within this distance of obstacles
CLEARANCE_COST = 8  # Normal free cells cost 1
TRAVERSABLE_MASK_CLEARANCE_PX = 15.0  # Fallback if clearance not specified for path planning
WEIGHTED_ASTAR_HEURISTIC_WEIGHT = 1.2  # 1.0 uses exact A* priorities, the bigger we set it, the more greedy the search becomes
NAVIGATION_RETRY_TICKS = 10  # Wait between retries for the same blocked goal
NAVIGATION_POSITION_TOLERANCE_PX = 5.0
NAVIGATION_SPEED_TOLERANCE_PX_PER_TICK = 0.1

WAYPOINT_SAMPLE_STEP = 10  # Maximum index step between sampled route points
MIN_PATH_SPEED = 1.0  # Nominal speed limits in px/tick before braking
MAX_PATH_SPEED = 15.0
WAYPOINT_TURN_SLOWDOWN_GAIN = 3  # Reduce speed as turn angle increases
WAYPOINT_BRAKING_DECELERATION = 0.5  # Braking limit in px/tick², smaller values make the drone brake earlier and more gently
PATH_LOOKAHEAD_PX = 15.0 # in pixels
PATH_FINAL_APPROACH_GAIN = 0.05  # Scale speed with distance to the final point
PATH_SINGLE_WAYPOINT_START_SPEED = 5  # Starting speed in px/tick for one-point paths

# --- Flight control ---

KP_POSITION = 0.015  # Direct position tracking gain
KD_VELOCITY = 0.60  # Velocity tracking and braking gain
KP_HEADING = 0.8  # Heading tracking gain
FACE_TARGET_STOP_ANGLE_RAD = 0.1  # Base deadband for turning toward a target
FACE_TARGET_TURN_RESPONSE_SCALE = 0.5  # Scale the turn response relative to the deadband

# --- Debug visualization ---

DEBUG_PLOT_ENABLED = True
DEBUG_PLOT_INTERVAL_TICKS = 10
