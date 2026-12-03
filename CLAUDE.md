# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A MuJoCo simulator that impersonates a Unitree robot on DDS. A controller written against `unitree_sdk2` / `unitree_sdk2_python` / `unitree_ros2` talks to the simulator over the same topics it would use on real hardware. Moving from sim to the real robot only changes the DDS domain id and network interface: sim uses `domain_id=1, interface="lo"`, the real robot uses domain 0 and its NIC. Only **low-level** control is supported (`rt/lowcmd` in; `rt/lowstate`, `rt/sportmodestate`, `rt/wirelesscontroller` out).

This fork keeps only the Python simulator. The upstream C++ simulator (`simulate/`) and the sim-to-real examples (`example/`) have been removed, although `readme.md` / `readme_zh.md` still describe them.

- `simulate_python/`: the simulator (`mujoco.viewer` passive viewer + `unitree_sdk2py`). The core files `unitree_mujoco.py`, `unitree_sdk2py_bridge.py` and `config.py` sit at the top level. Optional features are packages, each with its own `config.py`: `depth/` (simulated depth camera) and `visualize_debug/` (Foxglove bridge). Inside a package, `from . import config` loads the package config; a bare `import config` is always the top-level one. Don't name a package `foxglove`, because it would shadow the foxglove SDK.
- `unitree_robots/<robot>/`: MJCF models and scenes
- `terrain_tool/`: generates `scene_terrain.xml`

## Run

Dependencies: `unitree_sdk2_python` (`pip3 install -e .` from its repo; needs cyclonedds), `mujoco`, and `pygame`. The depth debug windows also need `opencv-python`. On this machine, run and test with the `mujoco` conda env (`/home/gj/anaconda3/envs/mujoco/bin/python`), not the system `python3`, which has no `mujoco`.

Configure by editing `simulate_python/config.py` (`ROBOT`, `ROBOT_SCENE`, `DOMAIN_ID`, `INTERFACE`, `USE_JOYSTICK`, `ENABLE_ELASTIC_BAND`, `USE_DEPTH_CAMERA`, `USE_FOXGLOVE`, `SIMULATE_DT`, `VIEWER_DT`). The depth camera parameters (`DEPTH_*`) live in `simulate_python/depth/config.py`, the Foxglove ones (`FOXGLOVE_*`) in `simulate_python/visualize_debug/config.py`. There are no CLI args. Set `USE_JOYSTICK = 0` if no gamepad is connected.

```bash
# from inside simulate_python/: ROBOT_SCENE is "../unitree_robots/<robot>/scene.xml", relative to the cwd
cd simulate_python && python3 ./unitree_mujoco.py
python3 ./test/test_unitree_sdk2.py   # in another terminal: subscribes to lowstate/sportmodestate, sends 1Nm torque
python3 ./test/gamepad_test.py        # inspect gamepad axis/button ids
```

There is no automated test suite or linter. To verify a change, run the simulator and a DDS client against it.

## Architecture

`unitree_mujoco.py` loads the model and starts two threads that share a `threading.Lock`:
- **SimulationThread**: initializes `ChannelFactory`, creates `UnitreeSdk2Bridge`, and calls `mj_step` every `SIMULATE_DT`. When `ENABLE_ELASTIC_BAND` is set, it applies a spring force via `xfrc_applied` on `torso_link` (h1/g1) or `base_link` (keys 9/7/8 toggle, lower, raise).
- **PhysicsViewerThread**: calls `viewer.sync()` every `VIEWER_DT`. `SIMULATE_DT` must exceed the time `viewer.sync()` takes.

`unitree_sdk2py_bridge.py` / `UnitreeSdk2Bridge`:
- The lowcmd subscriber callback writes `ctrl[i] = tau + kp*(q - q_meas) + kd*(dq - dq_meas)` directly into `mj_data`.
- The lowstate and highstate publishers run on `RecurrentThread`s at the sim timestep. The wireless controller publishes at 100 Hz from a pygame joystick; the Xbox/Switch axis and button maps are in `SetupJoystick`.
- IDL choice is split: the hg vs go message classes are **imported** based on `config.ROBOT == "g1"` at import time, but `idl_type` is computed from `nu > 20`. Keep both in sync when adding a `unitree_hg` robot (G1, H1-2, H2, AS2 use hg; Go2, Go2W, B2, B2W, H1 use go).

## Simulated depth camera

When `USE_DEPTH_CAMERA` is set, it mirrors the real Go2 RealSense pipeline so a depth policy can be tested in sim. It is disabled with a warning if the model has no camera named `DEPTH_CAMERA_NAME`; currently only `go2.xml` has `depth_front`.
- `depth/depth_process.py`: the setup entry point. `unitree_mujoco.py` only imports it when `USE_DEPTH_CAMERA` is set. `create_depth_pipeline()` checks for the camera and returns `None` if it is missing. Otherwise it builds the camera, processor and GL primer, and it must run before `launch_passive`. `DepthPipeline.start()` creates the DDS publisher and starts the threads, so it must run after `ChannelFactoryInitialize`.
- `depth/depth_camera.py` / `DepthCamera`: renders depth in meters from the MJCF camera on its own thread at `DEPTH_FPS`, using `mujoco.Renderer` on EGL. `unitree_mujoco.py` sets `MUJOCO_GL=egl` before importing mujoco. `prime_offscreen_gl` must create an offscreen context **before** `launch_passive`, or the worker EGL context can fail on NVIDIA. The `locker` is held only for `update_scene`, not for the render itself.
- `depth/depth_publisher.py` / `DepthProcessor` + `DepthPublisher`: the `on_frame` callback runs on the render thread. It takes a nearest-neighbour sample along the training camera's rays (`DEPTH_HFOV`, `DEPTH_OUT_WIDTH`x`DEPTH_OUT_HEIGHT`), then clips to [near, far], normalizes to [0, 1], applies a 3x3 Gaussian blur, and publishes a `unitree_go` `HeightMap_` on `rt/depth_image`.
- **Must stay in sync with external repos:** `DepthProcessor` is a numpy copy of deploy_go2's `perception/DepthProcessor`. Its size, FOV, clip, blur and topic must match training (legged_gym `cfg.sensor`) and deploy_go2's `go2.yaml` (`depth.*`). The camera pose and `fovy` in `go2.xml` come from LeggedGym-Ex `go2_ts_depth` and the D435 640x480 depth stream. The render FOV must cover the training FOV.

## Foxglove debug bridge

When `USE_FOXGLOVE` is set, `visualize_debug/foxglove_bridge.py` / `FoxgloveBridge` (foxglove-sdk, `foxglove.start_server`) serves the sim on `ws://127.0.0.1:8765`. The topic list is in the module docstring. It is started in `SimulationThread` after `ChannelFactoryInitialize`, because it opens its **own** `rt/lowcmd` DDS reader (a second reader next to `UnitreeSdk2Bridge`'s). The simulator code is otherwise untouched.
- One publish thread at `FOXGLOVE_STATE_HZ` copies `mj_data` under the `locker` (contact forces via `mj_contactForce` too), then builds messages outside the lock. Timestamps are wall clock; JSON messages carry `sim_time`.
- 3D: `/tf` gives world -> every body (frame = body name) and world -> `<camera>_optical` (MuJoCo camera with y/z flipped). `/scene/*` holds the geoms per `FOXGLOVE_SCENE_TOPICS` geom groups, `frame_locked` to body frames, and is re-sent when a client subscribes (`ServerListener.on_subscribe`). Mesh geoms are STL built from the compiled `mesh_vert`/`mesh_face` and served as `package://mujoco/meshes/<mesh>.stl` via the server's `asset_handler`. Set `FOXGLOVE_MESH_MODE = "embed"` to put them in the message instead (needed for MCAP playback).
- Depth: the bridge polls `DepthPipeline.camera.get_frame()` / `.publisher.get_processed()`. `/depth/processed_points` reprojects the network input along `DepthProcessor`'s training rays (cx = W/2, f = `proc.focal`).

## MJCF conventions the bridge depends on

- The actuator order equals the DDS motor index order (matches real hardware numbering; see `unitree_robots/g1/g1_joint_index_dds.md`).
- The **first `3*nu` sensors** must be `jointpos` ×nu, then `jointvel` ×nu, then `jointactuatorfrc` ×nu, all in actuator order. The bridge indexes `sensordata[i]`, `[i+nu]`, `[i+2nu]` directly.
- The IMU and base-frame sensors are detected by the names `imu_quat`, `imu_gyro`, `imu_acc`, `frame_pos`, `frame_vel`.
- `a2`, `as2` and `r1` have no `scene.xml`, so you need to point `ROBOT_SCENE` at one of their other scene files.

## Terrain tool

`terrain_tool/terrain_generator.py`: edit the constants at the top (`ROBOT`, `INPUT_SCENE_PATH`, `OUTPUT_SCENE_PATH`), then run it from inside `terrain_tool/`. It writes `unitree_robots/<robot>/scene_terrain.xml` using primitives (box, stairs, rough ground, height-field from image). Requires `noise opencv-python numpy`.
