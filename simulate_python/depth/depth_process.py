"""Depth camera pipeline of the simulator, built from depth/config.py (DEPTH_*).

Only imported when USE_DEPTH_CAMERA is set in the top-level config.py. Order in unitree_mujoco.py:
1. MUJOCO_GL=egl is set before mujoco is imported (offscreen depth on EGL).
2. create_depth_pipeline(): after loading the model and before launch_passive;
   returns None if the model has no DEPTH_CAMERA_NAME camera.
3. DepthPipeline.start(): after ChannelFactoryInitialize (DDS publisher).
"""

import mujoco

from . import config
from .depth_camera import DepthCamera, DepthDebugView, prime_offscreen_gl
from .depth_publisher import DepthProcessor, DepthPublisher, mujoco_intrinsics


def create_depth_pipeline(mj_model, mj_data, locker):
    """DepthPipeline for the model, or None if it has no depth camera."""
    camera_id = mujoco.mj_name2id(
        mj_model, mujoco.mjtObj.mjOBJ_CAMERA, config.DEPTH_CAMERA_NAME)
    if camera_id < 0:
        print(f"[depth] camera '{config.DEPTH_CAMERA_NAME}' not found in the model; "
              f"depth camera disabled")
        return None
    return DepthPipeline(mj_model, mj_data, locker)


class DepthPipeline:
    """Raw depth render -> processed network input -> DDS / debug windows.

    Raw frames: self.camera.get_frame(); processed: self.publisher.get_processed()
    (after start(), None if processing is off or failed).
    """

    def __init__(self, mj_model, mj_data, locker):
        self.camera = DepthCamera(
            mj_model, mj_data, locker,
            camera_name=config.DEPTH_CAMERA_NAME,
            width=config.DEPTH_WIDTH,
            height=config.DEPTH_HEIGHT,
            fps=config.DEPTH_FPS,
            delay_frames=config.DEPTH_DELAY_FRAMES,
            render_robot=config.DEPTH_RENDER_ROBOT,
        )

        self.processor = None
        if config.DEPTH_PUBLISH or config.DEPTH_DEBUG_VIEW_PROCESSED:
            try:
                processor = DepthProcessor(
                    config.DEPTH_OUT_WIDTH, config.DEPTH_OUT_HEIGHT,
                    config.DEPTH_HFOV,
                    config.DEPTH_NEAR_CLIP, config.DEPTH_FAR_CLIP,
                    config.DEPTH_BLUR_SIGMA)
                processor.set_camera(*mujoco_intrinsics(
                    config.DEPTH_WIDTH, config.DEPTH_HEIGHT,
                    float(mj_model.cam_fovy[self.camera.camera_id])))
                self.processor = processor
            except ValueError as e:
                print(f"[depth] {e}; no processed depth")
        self.publisher = None

        # Must happen before the viewer is launched; keep the reference alive.
        self._gl_primer = prime_offscreen_gl(mj_model)

    def start(self, is_running):
        """Start rendering, processing/publishing and the debug windows; they run
        on daemon threads until is_running() returns False."""
        if self.processor is not None:
            self.publisher = DepthPublisher(
                self.processor, config.DEPTH_TOPIC, publish=config.DEPTH_PUBLISH)
            self.camera.on_frame = self.publisher.on_frame
        self.camera.start(is_running)

        debug_view = DepthDebugView()
        if config.DEPTH_DEBUG_VIEW_RAW:
            debug_view.add(*self.camera.debug_panel(config.DEPTH_DEBUG_MAX_RANGE), scale=2)
        if config.DEPTH_DEBUG_VIEW_PROCESSED and self.publisher is not None:
            debug_view.add(*self.publisher.debug_panel(),
                           scale=config.DEPTH_DEBUG_PROCESSED_SCALE)
        debug_view.start(is_running)  # no-op if no window is enabled
