"""Publishes simulated depth already processed into the policy's depth input.

The sim counterpart of deploy_go2's go2_depth_pub_real (RealSense): the
DepthCamera render is processed here and the finished network input goes out
over DDS, so the deploy controller only receives it.

Parameters are set in depth_config.py (DEPTH_*); size, FOV, clip range and topic
must match training and deploy_go2's go2.yaml (depth.height / width / hfov /
near_clip / far_clip / blur_sigma / topic). ``DepthProcessor`` is a numpy copy of the sim
path of deploy_go2 perception/DepthProcessor; keep the two in sync:
    nearest-neighbour sample at the training camera rays -> clip -> normalize
    -> 3x3 Gaussian blur
Message: unitree_go HeightMap_ on the topic, width x height = network input
size, data = row-major depth in [0, 1], frame_id = "sim".
"""

import math
import threading

import numpy as np

from unitree_sdk2py.core.channel import ChannelPublisher
from unitree_sdk2py.idl.unitree_go.msg.dds_ import HeightMap_

f32 = np.float32


def mujoco_intrinsics(width, height, fovy_deg):
    """Pinhole intrinsics (width, height, fx, fy, ppx, ppy) of a MuJoCo camera
    rendered at width x height, in the librealsense convention used by
    DepthProcessor (pixel i centred at coordinate i). MuJoCo: fovy spans the
    full image height, square pixels, principal point at the image centre."""
    fy = 0.5 * height / math.tan(fovy_deg * math.pi / 360.0)
    return width, height, fy, fy, 0.5 * width - 0.5, 0.5 * height - 0.5


class DepthProcessor:
    """Raw depth (meters, H x W) -> normalized network input (sim path).

    The training camera (learn/legged_gym warp camera) is a pinhole with square
    pixels, f = (out_width / 2) / tan(hfov / 2); output pixel (x, y) looks
    along ((x - out_width / 2) / f, (y - out_height / 2) / f). Each output
    pixel takes the nearest source pixel to where that ray hits the source
    image (like cv2.INTER_NEAREST, no interpolation), so FOV and principal
    point match training. Then clip (invalid: <= 0 / NaN / inf -> far_clip),
    normalize and blur (3x3 Gaussian, BORDER_REFLECT_101, separable:
    horizontal then vertical, like training's gaussian_blur3x3). Sample
    indices in float64 and the per-pixel ops in float32, same order as the
    C++ version, so both give the same numbers.
    """

    def __init__(self, out_width, out_height, hfov_deg, near_clip, far_clip,
                 blur_sigma=0.0):
        """out_*: network input size; hfov_deg: training camera horizontal FOV;
        blur_sigma: 3x3 Gaussian on the output, 0 = off."""
        self.near = f32(near_clip)
        self.far = f32(far_clip)
        if not self.far > self.near:
            raise ValueError("depth: far_clip must be > near_clip")
        self.width = int(out_width)
        self.height = int(out_height)
        if self.width <= 0 or self.height <= 0:
            raise ValueError("depth: output size must be > 0")
        self.hfov = float(f32(hfov_deg))  # float in the C++ Params
        if not 0.0 < self.hfov < 180.0:
            raise ValueError("depth: hfov must be in (0, 180) deg")
        self.focal = 0.5 * self.width / math.tan(self.hfov * math.pi / 360.0)
        self.vfov = 2.0 * math.atan(0.5 * self.height / self.focal) * 180.0 / math.pi
        self.inv_range = f32(1) / (self.far - self.near)
        self.blur_sigma = float(f32(blur_sigma))  # float in the C++ Params
        if not self.blur_sigma >= 0.0:
            raise ValueError("depth: blur_sigma must be >= 0")
        # cv2.getGaussianKernel(3, sigma) taps, double then float32 (as C++)
        e = math.exp(-1.0 / (2.0 * self.blur_sigma * self.blur_sigma)) if self.blur_sigma > 0 else 0.0
        total = e + 1.0 + e
        self.blur_k = (f32(e / total), f32(1.0 / total), f32(e / total))

        def reflect101(i, n):
            if n == 1:
                return np.zeros_like(i)
            return np.where(i < 0, -i, np.where(i >= n, 2 * n - 2 - i, i))
        xs, ys = np.arange(self.width), np.arange(self.height)
        self.xl, self.xr = reflect101(xs - 1, self.width), reflect101(xs + 1, self.width)
        self.yu, self.yd = reflect101(ys - 1, self.height), reflect101(ys + 1, self.height)
        self.in_width = self.in_height = None
        self.cols = self.rows = None

    def set_camera(self, width, height, fx, fy, ppx, ppy):
        """Source intrinsics (see mujoco_intrinsics); precomputes the sampling.
        Raises ValueError if the training FOV does not fit in the source."""
        # float in the C++ CameraIntrinsics
        fx, fy, ppx, ppy = (float(f32(v)) for v in (fx, fy, ppx, ppy))

        def axis(n_out, pp, f_src, n_src):
            slope = (np.arange(n_out) - 0.5 * n_out) / self.focal
            idx = np.floor(pp + f_src * slope + 0.5).astype(np.int64)
            if idx.min() < 0 or idx.max() >= n_src:
                cam_fov = 2.0 * math.degrees(math.atan(0.5 * n_src / f_src))
                raise ValueError(
                    f"training FOV {self.hfov:g} x {self.vfov:.1f} deg does not fit "
                    f"in the camera ({width}x{height}, this axis {cam_fov:.1f} deg)")
            return idx

        self.cols = axis(self.width, ppx, fx, width)
        self.rows = axis(self.height, ppy, fy, height)
        self.in_width, self.in_height = int(width), int(height)

    def process(self, depth):
        if self.cols is None:
            raise ValueError("depth: camera not set")
        if depth.shape != (self.in_height, self.in_width):
            raise ValueError(f"depth image {depth.shape} != "
                             f"{(self.in_height, self.in_width)}")
        d = depth[self.rows][:, self.cols].astype(f32)  # render is already in meters
        valid = np.isfinite(d) & (d > 0)
        img = np.where(valid, np.clip(d, self.near, self.far), self.far)
        out = ((img - self.near) * self.inv_range).astype(f32)
        if self.blur_sigma > 0:
            k0, k1, k2 = self.blur_k
            tmp = k0 * out[:, self.xl] + k1 * out + k2 * out[:, self.xr]
            out = k0 * tmp[self.yu] + k1 * tmp + k2 * tmp[self.yd]
        return out


class DepthPublisher:
    """Processes DepthCamera frames and publishes them; pass ``on_frame`` as
    DepthCamera's on_frame (runs on the render thread). With publish=False it
    only processes, e.g. for the debug view. ChannelFactoryInitialize must have
    been called when publishing."""

    def __init__(self, processor, topic, publish=True):
        self.proc = processor
        self.topic = topic
        self.publisher = None
        if publish:
            self.publisher = ChannelPublisher(self.topic, HeightMap_)
            self.publisher.Init()
        self._latest = None  # (processed, stamp)
        self._latest_lock = threading.Lock()
        p = self.proc
        action = f"publishing on {self.topic}" if publish else "not publishing"
        print(f"[depth] processing depth ({action}): {p.in_width}x{p.in_height} "
              f"-> nearest sampling to training FOV {p.hfov:g} x {p.vfov:.1f} deg "
              f"(cols {p.cols[0]}..{p.cols[-1]}, rows {p.rows[0]}..{p.rows[-1]}) "
              f"-> {p.width}x{p.height}, clip [{p.near:g}, {p.far:g}] m, "
              f"blur {'3x3 sigma %g' % p.blur_sigma if p.blur_sigma > 0 else 'off'}")

    def on_frame(self, depth, stamp):
        out = self.proc.process(depth)
        with self._latest_lock:
            self._latest = (out, stamp)
        if self.publisher is not None:
            msg = HeightMap_(stamp=float(stamp), frame_id="sim", resolution=0.0,
                             width=self.proc.width, height=self.proc.height,
                             origin=[0.0, 0.0], data=out.ravel().tolist())
            self.publisher.Write(msg)

    def get_processed(self):
        """Latest processed frame as (image, stamp), or None before the first.

        image: (height, width) float32 network input in [0, 1], not to be
        modified. stamp: render time of the source frame.
        """
        with self._latest_lock:
            return self._latest

    def debug_panel(self):
        """Processed-depth window for DepthDebugView.add: the network input as
        is, 0 (near_clip) black, 1 (far_clip) white."""
        near, far = float(self.proc.near), float(self.proc.far)

        def render(img):
            h, w = img.shape
            return img, [f"min {img.min():.3f}  center {img[h // 2, w // 2]:.3f}",
                         f"0 = {near:g} m black, 1 = {far:g} m white"]
        return "depth processed (network input)", self.get_processed, render
