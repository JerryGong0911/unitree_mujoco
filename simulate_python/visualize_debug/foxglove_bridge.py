"""Foxglove debug bridge: streams the simulator state to Foxglove over WebSocket.

Only imported when USE_FOXGLOVE is set in the top-level config.py; parameters in
visualize_debug/config.py (imported here as ``config``).
Start it after ChannelFactoryInitialize: it subscribes to rt/lowcmd itself (a
second DDS reader next to UnitreeSdk2Bridge's), so the simulator is unchanged.

All data is read from mj_data on one thread at FOXGLOVE_STATE_HZ, holding the
simulation lock only for the copy. Timestamps are wall clock (time.time());
messages carry the MuJoCo time as "sim_time".

Topics (JSON ones have a JSON schema, so Plot autocompletes the paths):
  /tf                     FrameTransforms: world -> every body (frame = body
                          name), world -> "<camera>_optical" (x right, y down,
                          z forward) for every MJCF camera
  /scene/visual, ...      SceneUpdate per FOXGLOVE_SCENE_TOPICS entry, the
                          model's geoms locked to the body frames; sent again
                          whenever a client subscribes
  /motors                 per actuator (DDS motor order): q, dq, tau_est,
                          ctrl (torque written by the lowcmd handler) and, once
                          a lowcmd arrived, q_des, dq_des, kp, kd, tau_ff, q_err
                          e.g. /motors.FR_calf.q vs /motors.FR_calf.q_des
  /lowcmd                 every rt/lowcmd message as received, motor_cmd[0..nu)
  /imu                    quat (wxyz), rpy (rad), gyro, acc from the imu_* sensors
  /base                   free-joint pose and velocity (world and body frame)
  /contacts               summed contact force on the robot per foot geom (named
                          geoms) or body, world frame; /contacts.FL.fz
  /contacts/markers       SceneUpdate: one arrow per contact, along the force on
                          the robot
  /sim_stats              real-time factor, contact count, lowcmd rate and age
  /depth/raw              16UC1 render in mm (0 = invalid, like RealSense z16)
                          + /depth/raw/camera_info, off by default (FOXGLOVE_DEPTH_RAW_HZ)
  /depth/raw_points       raw depth as a point cloud (subsampled, off by default)
  /depth/processed        32FC1 network input in [0, 1] (what rt/depth_image carries)
  /depth/processed_points network input projected back along the training rays
                          (off by default)
"""

import math
import struct
import threading
import time

import mujoco
import numpy as np

import foxglove
from foxglove.channels import (
    CameraCalibrationChannel,
    FrameTransformsChannel,
    PointCloudChannel,
    RawImageChannel,
    SceneUpdateChannel,
)
from foxglove.messages import (
    ArrowPrimitive,
    CameraCalibration,
    Color,
    CubePrimitive,
    CylinderPrimitive,
    FrameTransform,
    FrameTransforms,
    ModelPrimitive,
    PackedElementField,
    PackedElementFieldNumericType,
    Point3,
    PointCloud,
    Pose,
    Quaternion,
    RawImage,
    SceneEntity,
    SceneUpdate,
    SpherePrimitive,
    Timestamp,
    TriangleListPrimitive,
    Vector3,
)
from foxglove.websocket import ServerListener

from unitree_sdk2py.core.channel import ChannelSubscriber

from . import config
from unitree_sdk2py_bridge import LowCmd_, TOPIC_LOWCMD

MESH_URL = "package://mujoco/meshes/{}.stl"
CMD_FIELDS = ("q", "dq", "kp", "kd", "tau")
G = mujoco.mjtGeom


# ---------------------------------------------------------------- helpers

def _vec3(v):
    return Vector3(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def _quat(q_wxyz):
    return Quaternion(x=float(q_wxyz[1]), y=float(q_wxyz[2]),
                      z=float(q_wxyz[3]), w=float(q_wxyz[0]))


def _pose(pos, q_wxyz=(1.0, 0.0, 0.0, 0.0)):
    return Pose(position=_vec3(pos), orientation=_quat(q_wxyz))


def _xyz(v):
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def _quat_x_to(d):
    """Unit quaternion (wxyz) rotating +x onto the unit vector d (arrow direction)."""
    if d[0] < -0.999999:
        return (0.0, 0.0, 0.0, 1.0)  # 180 deg about z
    q = np.array([1.0 + d[0], 0.0, -d[2], d[1]])  # axis = x cross d
    return q / np.linalg.norm(q)


def _rpy(q):
    w, x, y, z = q
    return {
        "roll": math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        "pitch": math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
        "yaw": math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    }


def _schema(props):
    return {"type": "object", "properties": props}


NUM = {"type": "number"}
XYZ = _schema({k: NUM for k in "xyz"})


def _mesh_stl(m, mesh_id):
    """Binary STL of a compiled mesh, in the mesh frame (= geom frame)."""
    va, fa = m.mesh_vertadr[mesh_id], m.mesh_faceadr[mesh_id]
    verts = m.mesh_vert[va:va + m.mesh_vertnum[mesh_id]]
    faces = m.mesh_face[fa:fa + m.mesh_facenum[mesh_id]]  # indices into this mesh
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    return b"mujoco".ljust(80, b"\0") + struct.pack("<I", len(faces)) + rec.tobytes()


def _point_cloud(stamp, frame_id, points):
    """points: (N, 4) float32 x, y, z, depth."""
    f32 = PackedElementFieldNumericType.Float32
    return PointCloud(
        timestamp=Timestamp.from_epoch_secs(stamp), frame_id=frame_id,
        pose=_pose((0, 0, 0)), point_stride=16,
        fields=[PackedElementField(name=n, offset=4 * i, type=f32)
                for i, n in enumerate(("x", "y", "z", "depth"))],
        data=np.ascontiguousarray(points, dtype=np.float32).tobytes())


def _depth_image(stamp, frame_id, img):
    """32FC1 image, e.g. the normalized network input."""
    h, w = img.shape
    return RawImage(timestamp=Timestamp.from_epoch_secs(stamp), frame_id=frame_id,
                    width=w, height=h, encoding="32FC1", step=4 * w,
                    data=np.ascontiguousarray(img, dtype=np.float32).tobytes())


def _depth_image_mm(stamp, frame_id, depth_m):
    """16UC1 image in millimeters, like the RealSense z16 stream: depth in meters
    -> uint16 mm, 0 = invalid (<= 0, NaN / inf or beyond 65.535 m, e.g. the sky)."""
    h, w = depth_m.shape
    mm = np.rint(depth_m * 1000.0)
    mm = np.where(np.isfinite(mm) & (mm > 0) & (mm <= 65535), mm, 0).astype(np.uint16)
    return RawImage(timestamp=Timestamp.from_epoch_secs(stamp), frame_id=frame_id,
                    width=w, height=h, encoding="16UC1", step=2 * w, data=mm.tobytes())


class _Listener(ServerListener):
    def __init__(self, on_subscribe):
        self._on_subscribe = on_subscribe

    def on_subscribe(self, client, channel):
        self._on_subscribe(channel.topic)


# ---------------------------------------------------------------- bridge

class FoxgloveBridge:
    def __init__(self, mj_model, mj_data, locker, depth=None):
        """depth: the DepthPipeline from depth.depth_process, or None."""
        m = self.m = mj_model
        self.d = mj_data
        self.locker = locker
        self.depth = depth
        self.nu = m.nu

        def name(obj, i, fallback):
            return mujoco.mj_id2name(m, obj, i) or f"{fallback}{i}"

        self.body_frames = [name(mujoco.mjtObj.mjOBJ_BODY, b, "body") for b in range(m.nbody)]
        self.body_frames[0] = "world"
        self.cam_frames = [name(mujoco.mjtObj.mjOBJ_CAMERA, c, "camera") + "_optical"
                           for c in range(m.ncam)]
        self.act_names = [name(mujoco.mjtObj.mjOBJ_ACTUATOR, i, "motor") for i in range(m.nu)]

        def sensor(sname):
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, sname)
            return None if sid < 0 else slice(m.sensor_adr[sid], m.sensor_adr[sid] + m.sensor_dim[sid])
        self.s_quat, self.s_gyro, self.s_acc = sensor("imu_quat"), sensor("imu_gyro"), sensor("imu_acc")

        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.free_qadr = m.jnt_qposadr[free[0]] if free else None
        self.free_dadr = m.jnt_dofadr[free[0]] if free else None

        # Contact force keys: named geoms (feet) or their body, for collidable
        # geoms on moving bodies
        self.dynamic_geom = m.body_weldid[m.geom_bodyid] != 0
        self.geom_key = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
                         or self.body_frames[m.geom_bodyid[g]] for g in range(m.ngeom)]
        collidable = (m.geom_contype | m.geom_conaffinity) != 0
        self.contact_keys = list(dict.fromkeys(
            self.geom_key[g] for g in range(m.ngeom) if self.dynamic_geom[g] and collidable[g]))

        self._mesh_url = {MESH_URL.format(name(mujoco.mjtObj.mjOBJ_MESH, i, "mesh")): i
                          for i in range(m.nmesh)}
        self._stl_cache = {}
        self._scene = {topic: self._build_scene(groups)
                       for topic, groups in config.FOXGLOVE_SCENE_TOPICS.items()}
        self._scene_pending = set(self._scene)  # log once at start (MCAP)
        self._pending_lock = threading.Lock()

        self._cmd = None  # latest lowcmd: dict of (nu,) arrays
        self._cmd_time = None
        self._cmd_count = 0
        self._cmd_rate = 0.0
        self._rtf = None
        self._last_raw = self._last_raw_pub = self._last_proc = None

    # ------------------------------------------------------------ scene

    def _color(self, g):
        mat = self.m.geom_matid[g]
        rgba = self.m.mat_rgba[mat] if mat >= 0 else self.m.geom_rgba[g]
        return Color(r=float(rgba[0]), g=float(rgba[1]), b=float(rgba[2]), a=float(rgba[3]))

    def _stl(self, mesh_id):
        if mesh_id not in self._stl_cache:
            self._stl_cache[mesh_id] = _mesh_stl(self.m, mesh_id)
        return self._stl_cache[mesh_id]

    def _asset(self, uri):
        mesh_id = self._mesh_url.get(uri)
        return None if mesh_id is None else self._stl(mesh_id)

    def _geom_primitives(self, g, out):
        """Append the primitives of geom g (pose in its body frame) to out[kind]."""
        m = self.m
        t, size = m.geom_type[g], m.geom_size[g]
        pos, quat = m.geom_pos[g], m.geom_quat[g]
        pose, color = _pose(pos, quat), self._color(g)
        if t == G.mjGEOM_PLANE:
            sx = size[0] if size[0] > 0 else 0.5 * config.FOXGLOVE_PLANE_SIZE
            sy = size[1] if size[1] > 0 else 0.5 * config.FOXGLOVE_PLANE_SIZE
            out["cubes"].append(CubePrimitive(pose=pose, size=_vec3((2 * sx, 2 * sy, 0.001)),
                                              color=color))
        elif t == G.mjGEOM_HFIELD:
            h = m.geom_dataid[g]
            nrow, ncol = m.hfield_nrow[h], m.hfield_ncol[h]
            rx, ry, ztop = m.hfield_size[h][:3]
            z = m.hfield_data[m.hfield_adr[h]:m.hfield_adr[h] + nrow * ncol].reshape(nrow, ncol)
            ys, xs = np.meshgrid(np.linspace(-ry, ry, nrow), np.linspace(-rx, rx, ncol),
                                 indexing="ij")
            pts = np.stack([xs, ys, z * ztop], axis=-1).reshape(-1, 3)
            i = (np.arange(nrow - 1)[:, None] * ncol + np.arange(ncol - 1)).ravel()
            idx = np.stack([i, i + 1, i + ncol + 1, i, i + ncol + 1, i + ncol], axis=1).ravel()
            out["triangles"].append(TriangleListPrimitive(
                pose=pose, points=[Point3(x=float(a), y=float(b), z=float(c)) for a, b, c in pts],
                indices=idx.tolist(), color=color))
        elif t in (G.mjGEOM_SPHERE, G.mjGEOM_ELLIPSOID):
            r = size if t == G.mjGEOM_ELLIPSOID else (size[0],) * 3
            out["spheres"].append(SpherePrimitive(pose=pose, size=_vec3(2 * np.asarray(r)),
                                                  color=color))
        elif t in (G.mjGEOM_CYLINDER, G.mjGEOM_CAPSULE):
            r, hl = size[0], size[1]
            out["cylinders"].append(CylinderPrimitive(
                pose=pose, size=_vec3((2 * r, 2 * r, 2 * hl)), bottom_scale=1.0, top_scale=1.0,
                color=color))
            if t == G.mjGEOM_CAPSULE:
                for sign in (-1.0, 1.0):
                    cap = np.zeros(3)
                    mujoco.mju_rotVecQuat(cap, np.array([0.0, 0.0, sign * hl]), quat)
                    out["spheres"].append(SpherePrimitive(
                        pose=_pose(pos + cap, quat), size=_vec3((2 * r,) * 3), color=color))
        elif t == G.mjGEOM_BOX:
            out["cubes"].append(CubePrimitive(pose=pose, size=_vec3(2 * size), color=color))
        elif t == G.mjGEOM_MESH:
            mesh_id = m.geom_dataid[g]
            kw = ({"data": self._stl(mesh_id)} if config.FOXGLOVE_MESH_MODE == "embed" else
                  {"url": MESH_URL.format(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
                                          or f"mesh{mesh_id}")})
            out["models"].append(ModelPrimitive(
                pose=pose, scale=_vec3((1, 1, 1)), color=color, override_color=True,
                media_type="model/stl", **kw))

    def _build_scene(self, groups):
        """Primitives per body for the geoms in these groups: {body: {kind: [...]}}."""
        kinds = ("cubes", "spheres", "cylinders", "triangles", "models")
        bodies = {}
        for g in range(self.m.ngeom):
            if self.m.geom_group[g] in groups and self.m.geom_rgba[g][3] > 0:
                out = bodies.setdefault(self.m.geom_bodyid[g], {k: [] for k in kinds})
                self._geom_primitives(g, out)
        return bodies

    def _scene_update(self, topic, ts):
        return SceneUpdate(entities=[
            SceneEntity(timestamp=ts, frame_id=self.body_frames[b], id=self.body_frames[b],
                        frame_locked=True, **prims)
            for b, prims in self._scene[topic].items()])

    def _request_scene(self, topic):
        if topic in self._scene:
            with self._pending_lock:
                self._scene_pending.add(topic)

    # ------------------------------------------------------------ lifecycle

    def start(self, is_running):
        """Start the server (and MCAP), the lowcmd reader and the publish thread;
        they run until is_running() returns False."""
        self.mcap = None
        if config.FOXGLOVE_MCAP_PATH:
            path = time.strftime(config.FOXGLOVE_MCAP_PATH)
            self.mcap = foxglove.open_mcap(path)
            print(f"[foxglove] recording to {path}")
        self.server = foxglove.start_server(
            name="unitree_mujoco", host=config.FOXGLOVE_HOST, port=config.FOXGLOVE_PORT,
            server_listener=_Listener(self._request_scene), asset_handler=self._asset)
        print(f"[foxglove] ws://{config.FOXGLOVE_HOST}:{self.server.port} "
              f"(Foxglove -> Open connection -> Foxglove WebSocket)")

        self.ch_tf = FrameTransformsChannel("/tf")
        self.ch_scene = {t: SceneUpdateChannel(t) for t in self._scene}
        self.ch_contact_markers = SceneUpdateChannel("/contacts/markers")
        motor_fields = ("q", "dq", "tau_est", "ctrl", "q_des", "dq_des", "kp", "kd", "tau_ff", "q_err")
        self.ch_motors = foxglove.Channel("/motors", schema=_schema(
            {"sim_time": NUM, **{n: _schema({f: NUM for f in motor_fields}) for n in self.act_names}}))
        self.ch_lowcmd = foxglove.Channel("/lowcmd", schema=_schema({"motor_cmd": {
            "type": "array",
            "items": _schema({f: NUM for f in ("mode",) + CMD_FIELDS})}}))
        self.ch_imu = foxglove.Channel("/imu", schema=_schema({
            "sim_time": NUM, "quat": _schema({k: NUM for k in "wxyz"}),
            "rpy": _schema({k: NUM for k in ("roll", "pitch", "yaw")}), "gyro": XYZ, "acc": XYZ}))
        self.ch_base = foxglove.Channel("/base", schema=_schema({
            "sim_time": NUM, "pos": XYZ, "vel_world": XYZ, "vel_body": XYZ, "ang_vel_body": XYZ}))
        self.ch_contacts = foxglove.Channel("/contacts", schema=_schema({
            "sim_time": NUM, **{k: _schema({f: NUM for f in ("fx", "fy", "fz", "f")})
                                for k in self.contact_keys}}))
        self.ch_stats = foxglove.Channel("/sim_stats", schema=_schema({k: NUM for k in (
            "sim_time", "rtf", "ncon", "lowcmd_hz", "lowcmd_age_ms")}))
        # Disabled depth streams get no channel, so they are not advertised either
        self.ch_depth_raw = self.ch_depth_info = self.ch_depth_raw_pts = None
        self.ch_depth_proc = self.ch_depth_proc_pts = None
        if self.depth is not None:
            if config.FOXGLOVE_DEPTH_RAW_HZ > 0:
                self.ch_depth_raw = RawImageChannel("/depth/raw")
                self.ch_depth_info = CameraCalibrationChannel("/depth/raw/camera_info")
                if config.FOXGLOVE_DEPTH_CLOUD_STRIDE > 0:
                    self.ch_depth_raw_pts = PointCloudChannel("/depth/raw_points")
            if config.FOXGLOVE_DEPTH_PROCESSED and self.depth.publisher is not None:
                self.ch_depth_proc = RawImageChannel("/depth/processed")
                if config.FOXGLOVE_DEPTH_PROCESSED_POINTS:
                    self.ch_depth_proc_pts = PointCloudChannel("/depth/processed_points")
            self._setup_depth()

        self.cmd_reader = ChannelSubscriber(TOPIC_LOWCMD, LowCmd_)
        self.cmd_reader.Init(self._on_lowcmd, 10)

        thread = threading.Thread(target=self._run, args=(is_running,), daemon=True)
        thread.start()
        return thread

    def _run(self, is_running):
        period = 1.0 / config.FOXGLOVE_STATE_HZ
        next_time = time.perf_counter()
        prev = None  # (wall, sim_time) for the real-time factor
        rate_t0, rate_n0 = time.time(), 0
        try:
            while is_running():
                s = self._snapshot()
                now = time.time()
                if prev is not None:  # smoothed real-time factor
                    rtf = (s["time"] - prev[1]) / max(now - prev[0], 1e-6)
                    self._rtf = rtf if self._rtf is None else 0.9 * self._rtf + 0.1 * rtf
                prev = (now, s["time"])
                if now - rate_t0 >= 1.0:
                    self._cmd_rate = (self._cmd_count - rate_n0) / (now - rate_t0)
                    rate_t0, rate_n0 = now, self._cmd_count
                try:
                    self._publish(s, now)
                except Exception as e:  # keep the simulator running
                    print(f"[foxglove] publish failed: {e!r}")
                    time.sleep(1.0)

                next_time += period
                sleep = next_time - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    next_time = time.perf_counter()
        finally:
            if self.mcap is not None:
                self.mcap.close()
            self.server.stop()

    # ------------------------------------------------------------ data

    def _on_lowcmd(self, msg):
        """DDS thread: keep the targets for /motors and log the raw command."""
        mc = msg.motor_cmd
        cmd = {f: np.array([getattr(mc[i], f) for i in range(self.nu)]) for f in CMD_FIELDS}
        self._cmd, self._cmd_time = cmd, time.time()
        self._cmd_count += 1
        self.ch_lowcmd.log({"motor_cmd": [
            {"mode": int(mc[i].mode), **{f: float(cmd[f][i]) for f in CMD_FIELDS}}
            for i in range(self.nu)]})

    def _snapshot(self):
        m, d = self.m, self.d
        with self.locker:
            ncon = d.ncon
            forces = np.zeros((ncon, 3))
            f6 = np.zeros(6)
            for k in range(ncon):
                mujoco.mj_contactForce(m, d, k, f6)
                forces[k] = f6[:3]
            s = {
                "time": d.time, "qpos": d.qpos.copy(), "qvel": d.qvel.copy(),
                "sensordata": d.sensordata.copy(), "ctrl": d.ctrl.copy(),
                "xpos": d.xpos.copy(), "xquat": d.xquat.copy(),
                "cam_xpos": d.cam_xpos.copy(), "cam_xmat": d.cam_xmat.copy(),
                "con_pos": d.contact.pos[:ncon].copy(), "con_frame": d.contact.frame[:ncon].copy(),
                "con_geom": d.contact.geom[:ncon].copy(),
            }
        # contact frame rows: normal (geom1 -> geom2), tangents; force acts on geom2
        s["con_force"] = np.einsum("kji,kj->ki", s["con_frame"].reshape(-1, 3, 3), forces)
        return s

    def _publish(self, s, now):
        ts = Timestamp.from_epoch_secs(now)
        t = float(s["time"])

        with self._pending_lock:
            pending, self._scene_pending = self._scene_pending, set()
        for topic in pending:
            self.ch_scene[topic].log(self._scene_update(topic, ts))

        self._publish_tf(s, ts)
        self._publish_motors(s, t)
        self._publish_contacts(s, t, ts)

        sd = s["sensordata"]
        if self.s_quat is not None:
            q = sd[self.s_quat]
            imu = {"sim_time": t, "quat": dict(zip("wxyz", map(float, q))), "rpy": _rpy(q)}
            if self.s_gyro is not None:
                imu["gyro"] = _xyz(sd[self.s_gyro])
            if self.s_acc is not None:
                imu["acc"] = _xyz(sd[self.s_acc])
            self.ch_imu.log(imu)

        if self.free_qadr is not None:
            qa, da = self.free_qadr, self.free_dadr
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, s["qpos"][qa + 3:qa + 7])
            v = s["qvel"][da:da + 3]  # free joint: linear in world, angular in body
            self.ch_base.log({"sim_time": t, "pos": _xyz(s["qpos"][qa:qa + 3]),
                              "vel_world": _xyz(v), "vel_body": _xyz(rot.reshape(3, 3).T @ v),
                              "ang_vel_body": _xyz(s["qvel"][da + 3:da + 6])})

        stats = {"sim_time": t, "ncon": len(s["con_pos"]), "lowcmd_hz": self._cmd_rate}
        if self._rtf is not None:
            stats["rtf"] = self._rtf
        if self._cmd_time is not None:
            stats["lowcmd_age_ms"] = 1e3 * (now - self._cmd_time)
        self.ch_stats.log(stats)

        if self.depth is not None:
            self._publish_depth(now)

    def _publish_tf(self, s, ts):
        tfs = [FrameTransform(timestamp=ts, parent_frame_id="world", child_frame_id=self.body_frames[b],
                              translation=_vec3(s["xpos"][b]), rotation=_quat(s["xquat"][b]))
               for b in range(1, self.m.nbody)]
        q = np.zeros(4)
        for c, frame in enumerate(self.cam_frames):
            # MuJoCo camera: x right, y up, looking along -z -> optical: y down, z forward
            mujoco.mju_mat2Quat(q, (s["cam_xmat"][c].reshape(3, 3) * [1.0, -1.0, -1.0]).ravel())
            tfs.append(FrameTransform(timestamp=ts, parent_frame_id="world", child_frame_id=frame,
                                      translation=_vec3(s["cam_xpos"][c]), rotation=_quat(q)))
        self.ch_tf.log(FrameTransforms(transforms=tfs))

    def _publish_motors(self, s, t):
        nu, sd = self.nu, s["sensordata"]
        q, dq, tau = sd[:nu], sd[nu:2 * nu], sd[2 * nu:3 * nu]
        cmd = self._cmd
        msg = {"sim_time": t}
        for i, n in enumerate(self.act_names):
            j = {"q": float(q[i]), "dq": float(dq[i]), "tau_est": float(tau[i]),
                 "ctrl": float(s["ctrl"][i])}
            if cmd is not None:
                j.update(q_des=float(cmd["q"][i]), dq_des=float(cmd["dq"][i]),
                         kp=float(cmd["kp"][i]), kd=float(cmd["kd"][i]),
                         tau_ff=float(cmd["tau"][i]), q_err=float(cmd["q"][i] - q[i]))
            msg[n] = j
        self.ch_motors.log(msg)

    def _publish_contacts(self, s, t, ts):
        totals = {k: np.zeros(3) for k in self.contact_keys}
        arrows = []
        for pos, (g1, g2), f in zip(s["con_pos"], s["con_geom"], s["con_force"]):
            for g, force in ((g2, f), (g1, -f)):  # force on geom2 is +f, on geom1 -f
                if not self.dynamic_geom[g]:
                    continue
                totals[self.geom_key[g]] += force
                mag = float(np.linalg.norm(force))
                if mag < config.FOXGLOVE_CONTACT_MIN_FORCE:
                    continue
                length = mag * config.FOXGLOVE_CONTACT_FORCE_SCALE
                head = min(0.04, 0.3 * length)
                arrows.append(ArrowPrimitive(
                    pose=_pose(pos, _quat_x_to(force / mag)), shaft_length=length - head,
                    shaft_diameter=0.01, head_length=head, head_diameter=0.025,
                    color=Color(r=1.0, g=0.2, b=0.1, a=1.0)))
        msg = {"sim_time": t}
        for k, f in totals.items():
            msg[k] = {"fx": float(f[0]), "fy": float(f[1]), "fz": float(f[2]),
                      "f": float(np.linalg.norm(f))}
        self.ch_contacts.log(msg)
        self.ch_contact_markers.log(SceneUpdate(entities=[
            SceneEntity(timestamp=ts, frame_id="world", id="contacts", arrows=arrows)]))

    # ------------------------------------------------------------ depth

    def _setup_depth(self):
        from depth.depth_publisher import mujoco_intrinsics

        cam = self.depth.camera
        self.depth_frame = self.cam_frames[cam.camera_id]
        w, h, fx, fy, cx, cy = mujoco_intrinsics(cam.width, cam.height,
                                                 float(self.m.cam_fovy[cam.camera_id]))
        self.depth_info = dict(frame_id=self.depth_frame, width=w, height=h,
                               distortion_model="plumb_bob", D=[0.0] * 5,
                               K=[fx, 0, cx, 0, fy, cy, 0, 0, 1], R=[1, 0, 0, 0, 1, 0, 0, 0, 1],
                               P=[fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0])
        stride = config.FOXGLOVE_DEPTH_CLOUD_STRIDE
        if stride > 0:
            self.raw_cols = np.arange(0, w, stride)
            self.raw_rows = np.arange(0, h, stride)
            self.raw_rays = np.meshgrid((self.raw_cols - cx) / fx, (self.raw_rows - cy) / fy)
        proc = self.depth.publisher.proc if self.depth.publisher is not None else None
        if proc is not None:  # training camera: pixel x looks along (x - W/2) / f
            self.proc_rays = np.meshgrid((np.arange(proc.width) - 0.5 * proc.width) / proc.focal,
                                         (np.arange(proc.height) - 0.5 * proc.height) / proc.focal)

    def _publish_depth(self, now):
        frame = self.depth.camera.get_frame() if self.ch_depth_raw is not None else None
        if (frame is not None and frame[1] != self._last_raw
                and (self._last_raw_pub is None
                     or now - self._last_raw_pub >= 1.0 / config.FOXGLOVE_DEPTH_RAW_HZ)):
            img, stamp = frame
            self._last_raw, self._last_raw_pub = stamp, now
            self.ch_depth_raw.log(_depth_image_mm(stamp, self.depth_frame, img))
            self.ch_depth_info.log(CameraCalibration(
                timestamp=Timestamp.from_epoch_secs(stamp), **self.depth_info))
            if self.ch_depth_raw_pts is not None:
                z = img[self.raw_rows][:, self.raw_cols]
                rx, ry = self.raw_rays
                keep = np.isfinite(z) & (z > 0) & (z < config.FOXGLOVE_DEPTH_CLOUD_MAX_RANGE)
                pts = np.stack([rx * z, ry * z, z, z], axis=-1)[keep]
                self.ch_depth_raw_pts.log(_point_cloud(stamp, self.depth_frame, pts))

        pub = self.depth.publisher
        processed = pub.get_processed() if self.ch_depth_proc is not None else None
        if processed is not None and processed[1] != self._last_proc:
            img, stamp = processed
            self._last_proc = stamp
            self.ch_depth_proc.log(_depth_image(stamp, self.depth_frame, img))
            if self.ch_depth_proc_pts is not None:
                p = pub.proc
                z = float(p.near) + img * float(p.far - p.near)
                rx, ry = self.proc_rays
                pts = np.stack([rx * z, ry * z, z, z], axis=-1).reshape(-1, 4)
                self.ch_depth_proc_pts.log(_point_cloud(stamp, self.depth_frame, pts))
