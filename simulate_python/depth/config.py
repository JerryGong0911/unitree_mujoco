# Simulated depth camera parameters, used when USE_DEPTH_CAMERA is set in the top-level config.py.
# Raw frames in meters via DepthPipeline.camera.get_frame() (depth_process.py).
DEPTH_CAMERA_NAME = "depth_front" # <camera> name in the robot MJCF
DEPTH_WIDTH = 640 # RealSense depth stream resolution used on the real robot (4:3);
DEPTH_HEIGHT = 480 # the FOV is the camera's fovy in the MJCF (aspect from this size)
DEPTH_FPS = 30
DEPTH_DELAY_FRAMES = 0 # Extra latency, in frames
DEPTH_RENDER_ROBOT = True # True: robot body visible to the camera; False: terrain only
# Debug windows (grayscale, display only), each enabled on its own
DEPTH_DEBUG_VIEW_RAW = False # Raw render in meters, before processing
DEPTH_DEBUG_MAX_RANGE = 2.0 # m, maps to white in the raw window
DEPTH_DEBUG_VIEW_PROCESSED = False # Processed network input (works without DEPTH_PUBLISH)
DEPTH_DEBUG_PROCESSED_SCALE = 8 # Integer upscale of the small processed image
# Publish the depth processed into the policy input (like deploy_go2's
# go2_depth_pub_real on the robot): nearest-neighbour sample at the training
# camera rays (pinhole, square pixels, horizontal FOV DEPTH_HFOV; the render
# must cover it) -> clip -> normalize to [0, 1] -> 3x3 Gaussian blur. Topic,
# size, FOV, clip and blur must match training (learn/legged_gym cfg.sensor) and
# deploy_go2's go2.yaml (depth.topic / height / width / hfov / near_clip /
# far_clip / blur_sigma)
DEPTH_PUBLISH = True
DEPTH_TOPIC = "rt/depth_image"
DEPTH_OUT_HEIGHT = 48 # Network input rows
DEPTH_OUT_WIDTH = 64 # Network input cols
DEPTH_HFOV = 78.0 # deg, training camera horizontal FOV (sensor.horizontal_fov_deg)
DEPTH_NEAR_CLIP = 0.15 # m
DEPTH_FAR_CLIP = 2.0 # m
DEPTH_BLUR_SIGMA = 1.0 # 3x3 Gaussian on the normalized image (sensor.blur_sigma), 0 = off
