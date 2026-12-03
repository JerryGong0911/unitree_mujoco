"""Depth camera pipeline of the simulator, built from depth_config.py (DEPTH_*).

Only imported when config.USE_DEPTH_CAMERA is set. Order in unitree_mujoco.py:
1. MUJOCO_GL=egl is set before mujoco is imported (offscreen depth on EGL).
2. create_depth_pipeline(): after loading the model and before launch_passive;
   returns None if the model has no DEPTH_CAMERA_NAME camera.
3. DepthPipeline.start(): after ChannelFactoryInitialize (DDS publisher).
"""

import mujoco

import depth_config
from depth_camera import DepthCamera, DepthDebugView, prime_offscreen_gl
from depth_publisher import DepthProcessor, DepthPublisher, mujoco_intrinsics


def create_depth_pipeline(mj_model, mj_data, locker):
    """DepthPipeline for the model, or None if it has no depth camera."""
    camera_id = mujoco.mj_name2id(
        mj_model, mujoco.mjtObj.mjOBJ_CAMERA, depth_config.DEPTH_CAMERA_NAME)
    if camera_id < 0:
        print(f"[depth] camera '{depth_config.DEPTH_CAMERA_NAME}' not found in the model; "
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
            camera_name=depth_config.DEPTH_CAMERA_NAME,
            width=depth_config.DEPTH_WIDTH,
            height=depth_config.DEPTH_HEIGHT,
            fps=depth_config.DEPTH_FPS,
            delay_frames=depth_config.DEPTH_DELAY_FRAMES,
            render_robot=depth_config.DEPTH_RENDER_ROBOT,
        )

        self.processor = None
        if depth_config.DEPTH_PUBLISH or depth_config.DEPTH_DEBUG_VIEW_PROCESSED:
            try:
                processor = DepthProcessor(
                    depth_config.DEPTH_OUT_WIDTH, depth_config.DEPTH_OUT_HEIGHT,
                    depth_config.DEPTH_HFOV,
                    depth_config.DEPTH_NEAR_CLIP, depth_config.DEPTH_FAR_CLIP,
                    depth_config.DEPTH_BLUR_SIGMA)
                processor.set_camera(*mujoco_intrinsics(
                    depth_config.DEPTH_WIDTH, depth_config.DEPTH_HEIGHT,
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
                self.processor, depth_config.DEPTH_TOPIC, publish=depth_config.DEPTH_PUBLISH)
            self.camera.on_frame = self.publisher.on_frame
        self.camera.start(is_running)

        debug_view = DepthDebugView()
        if depth_config.DEPTH_DEBUG_VIEW_RAW:
            debug_view.add(*self.camera.debug_panel(depth_config.DEPTH_DEBUG_MAX_RANGE), scale=2)
        if depth_config.DEPTH_DEBUG_VIEW_PROCESSED and self.publisher is not None:
            debug_view.add(*self.publisher.debug_panel(),
                           scale=depth_config.DEPTH_DEBUG_PROCESSED_SCALE)
        debug_view.start(is_running)  # no-op if no window is enabled
