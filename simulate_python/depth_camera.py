"""Simulated depth camera: MuJoCo offscreen depth, raw frames in meters.

Only renders; no preprocessing (done by depth_publisher.DepthPublisher, passed
as ``on_frame``). Read the latest frame with ``DepthCamera.get_frame()``;
``DepthDebugView`` shows raw and/or processed depth in grayscale windows.

Structure follows RPL's sim2sim image server (amazon-far/RPL, rpl_sim2sim):
the camera pose lives in the MJCF, frames are rendered on their own thread at a
fixed rate, with an optional delay of whole frames. mujoco.Renderer already
returns linear depth in meters, so no z-buffer conversion is needed here.
"""

import atexit
import threading
import time
from collections import deque

import mujoco
import numpy as np


def prime_offscreen_gl(mj_model):
    """Create an offscreen context before the passive viewer starts.

    With MUJOCO_GL=egl on NVIDIA, a worker-thread EGL context can fail to
    initialise if it is first created after the viewer's GLX context (RPL does
    the same). The returned renderer must be kept alive by the caller.
    """
    renderer = mujoco.Renderer(mj_model, height=64, width=64)
    renderer.render()
    # Free it before EGL's own atexit teardown; a later __del__ raises EGLError.
    atexit.register(renderer.close)
    return renderer


class DepthCamera:
    def __init__(self, mj_model, mj_data, locker, camera_name,
                 width, height, fps, delay_frames=0, render_robot=False):
        # Optional on_frame(depth, stamp), called on the render thread with each
        # new (delayed) frame, e.g. DepthPublisher.on_frame. Set before start().
        self.on_frame = None
        self.mj_model = mj_model
        self.mj_data = mj_data
        self.locker = locker
        self.camera_id = mujoco.mj_name2id(
            mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if self.camera_id < 0:
            raise ValueError(f"Depth camera '{camera_name}' not found in the model")
        self.camera_name = camera_name
        self.width = width
        self.height = height
        self.period = 1.0 / fps
        # buffer[0] is the frame delay_frames renders old once the buffer is full.
        self._buffer = deque(maxlen=delay_frames + 1)
        self._latest = None  # (depth, stamp)
        self._latest_lock = threading.Lock()

        # Robot geoms are in groups 2 (visual) and 3 (collision); terrain is in
        # group 0. Hiding the robot matches a ray caster that only sees terrain.
        self.scene_option = mujoco.MjvOption()
        if not render_robot:
            self.scene_option.geomgroup[2] = 0
            self.scene_option.geomgroup[3] = 0
        self.scene_option.sitegroup[:] = 0

    def get_frame(self):
        """Latest frame as (depth, stamp), or None before the first render.

        depth: (height, width) float32 array in meters, row-major, not to be
        modified (it is shared with other readers). stamp: time.time() at render.
        """
        with self._latest_lock:
            return self._latest

    def start(self, is_running):
        """Render on a daemon thread until is_running() returns False."""
        thread = threading.Thread(target=self._run, args=(is_running,), daemon=True)
        thread.start()
        return thread

    def debug_panel(self, max_range=2.0):
        """Raw-depth window for DepthDebugView.add: 0 m black, max_range and beyond white."""
        def render(depth):
            h, w = depth.shape
            return depth / max_range, [
                f"min {depth.min():.2f} m  center {depth[h // 2, w // 2]:.2f} m  "
                f"white >= {max_range:g} m"]
        return f"depth raw: {self.camera_name}", self.get_frame, render

    def _run(self, is_running):
        # Created here: an EGL context is bound to the thread that creates it.
        renderer = mujoco.Renderer(self.mj_model, height=self.height, width=self.width)
        renderer.enable_depth_rendering()
        print(f"Rendering depth (m) from camera '{self.camera_name}' "
              f"{self.width}x{self.height} @ {1.0 / self.period:.0f} Hz")

        next_time = time.perf_counter()
        last_error = 0.0
        try:
            while is_running():
                with self.locker:  # only the scene copy needs the lock, not the render
                    renderer.update_scene(self.mj_data, camera=self.camera_id,
                                          scene_option=self.scene_option)
                    stamp = time.time()
                self._buffer.append((renderer.render(), stamp))  # new array each call
                frame = self._buffer[0]
                with self._latest_lock:
                    self._latest = frame
                if self.on_frame is not None:
                    try:
                        self.on_frame(*frame)
                    except Exception as e:  # keep rendering; report at most 1/s
                        now = time.time()
                        if now - last_error > 1.0:
                            print(f"[depth] on_frame failed: {e!r}")
                            last_error = now

                next_time += self.period
                sleep = next_time - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
                else:  # fell behind: don't try to catch up with a burst
                    next_time = time.perf_counter()
        finally:
            renderer.close()


class DepthDebugView:
    """Grayscale OpenCV windows for depth images (display only).

    All windows are driven from one thread: with OpenCV's Qt backend, HighGUI
    calls from a second thread block on the first one. Windows are independent:
    closing one leaves the others open.
    """

    def __init__(self, fps=30):
        self.fps = fps
        self._windows = []

    def add(self, title, get_frame, render, scale=1):
        """Add a window.

        get_frame() -> (image, stamp) or None; render(image) -> (gray, lines),
        gray in [0, 1] (0 black, 1 white), lines: extra text lines to overlay.
        scale: integer upscale, nearest neighbour so source pixels stay visible.
        """
        self._windows.append({"title": title, "get_frame": get_frame,
                              "render": render, "scale": scale,
                              "last_stamp": None, "rate": 0.0, "t_prev": 0.0})

    def start(self, is_running):
        """Show the windows on a daemon thread; does nothing if none were added."""
        if not self._windows:
            return None
        thread = threading.Thread(target=self._run, args=(is_running,), daemon=True)
        thread.start()
        return thread

    def _run(self, is_running):
        import cv2  # only needed for the debug view

        windows = list(self._windows)
        for win in windows:
            cv2.namedWindow(win["title"], cv2.WINDOW_AUTOSIZE)
        next_x = [0]  # windows open side by side, left to right
        while is_running() and windows:
            for win in windows:
                self._update(cv2, win, next_x)
            cv2.waitKey(max(1, int(1000 / self.fps)))
            for win in [w for w in windows
                        if cv2.getWindowProperty(w["title"], cv2.WND_PROP_VISIBLE) < 1]:
                windows.remove(win)  # closed by the user
        for win in windows:
            cv2.destroyWindow(win["title"])

    @staticmethod
    def _update(cv2, win, next_x):
        frame = win["get_frame"]()
        if frame is None or frame[1] == win["last_stamp"]:
            return
        image, stamp = frame
        now = time.time()
        if win["last_stamp"] is not None:  # smoothed rate of new frames
            win["rate"] = 0.9 * win["rate"] + 0.1 / max(now - win["t_prev"], 1e-6)
        win["last_stamp"], win["t_prev"] = stamp, now

        gray, lines = win["render"](image)
        img = (255 * np.clip(gray, 0.0, 1.0)).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if win["scale"] != 1:
            img = cv2.resize(img, None, fx=win["scale"], fy=win["scale"],
                             interpolation=cv2.INTER_NEAREST)
        h, w = image.shape
        lines = [f"{w}x{h}  {win['rate']:4.1f} Hz  age {1e3 * (now - stamp):3.0f} ms"] + lines
        for i, line in enumerate(lines):  # white text with a black outline
            org = (6, 18 + 18 * i)
            cv2.putText(img, line, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, line, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win["title"], img)
        if not win.get("placed"):  # on the first frame, once its size is known
            cv2.moveWindow(win["title"], next_x[0], 0)
            next_x[0] += img.shape[1] + 20
            win["placed"] = True
