# Foxglove debug bridge parameters, used when USE_FOXGLOVE is set in the top-level config.py.
# Open Foxglove (app or https://app.foxglove.dev) -> Open connection ->
# Foxglove WebSocket -> ws://<host>:<port>.
FOXGLOVE_HOST = "127.0.0.1" # "0.0.0.0" to connect from another machine
FOXGLOVE_PORT = 8765
FOXGLOVE_STATE_HZ = 50 # /tf, /motors, /imu, /base, /contacts, /sim_stats
# Also record everything to an MCAP file, None = off. strftime codes are expanded,
# e.g. "sim_%Y%m%d_%H%M%S.mcap" (relative to the cwd, i.e. simulate_python/)
FOXGLOVE_MCAP_PATH = None

# 3D scene: one SceneUpdate topic per entry, holding the geoms of those MJCF
# geom groups (Unitree models: 0 terrain, 2 visual meshes, 3 collision).
# Toggle the topics in the 3D panel. Bodies move via /tf (frame = body name).
FOXGLOVE_SCENE_TOPICS = {
    "/scene/visual": (0, 1, 2),
    "/scene/collision": (3,),
}
# How the 3D panel gets mesh geoms (STL generated from the compiled model):
# "asset": package:// URL served once per mesh by the server, cached by the app
# "embed": STL bytes inside every scene message (~20 MB for Go2, but works with MCAP)
FOXGLOVE_MESH_MODE = "asset"
FOXGLOVE_PLANE_SIZE = 20.0 # m, drawn size of infinite planes (size 0 in the MJCF)

# Contact force arrows on /contacts/markers, m per N (100 N -> 0.2 m)
FOXGLOVE_CONTACT_FORCE_SCALE = 0.002
FOXGLOVE_CONTACT_MIN_FORCE = 1.0 # N, smaller contacts get no arrow

# Depth camera (needs USE_DEPTH_CAMERA), clouds in the "<camera>_optical" frame
# so they line up with the terrain in the 3D panel
# Raw render (/depth/raw, /depth/raw/camera_info): 16UC1 in mm like the RealSense
# z16 stream (0 = invalid), 640x480 = 0.61 MB/frame, ~6 MB/s at 10 Hz
FOXGLOVE_DEPTH_RAW_HZ = 0 # Hz, 0 = off (topics not advertised); e.g. 10 to enable
# /depth/raw_points, needs FOXGLOVE_DEPTH_RAW_HZ > 0: raw depth as a point cloud
FOXGLOVE_DEPTH_CLOUD_STRIDE = 0 # pixel stride (e.g. 4), 0 = off
FOXGLOVE_DEPTH_CLOUD_MAX_RANGE = 4.0 # m, farther raw points are dropped
# /depth/processed: the network input (32FC1 in [0, 1], every frame, 12 KB)
FOXGLOVE_DEPTH_PROCESSED = True
# /depth/processed_points: the network input projected back along the training
# camera rays (3D panel), ~1.5 MB/s; needs FOXGLOVE_DEPTH_PROCESSED
FOXGLOVE_DEPTH_PROCESSED_POINTS = False
