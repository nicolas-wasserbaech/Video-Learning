# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Research project: derive robot motion from unlabeled (YouTube) videos. **Phase 1** (`vidlearn/sim/`) is a MuJoCo simulation + evaluation harness (Franka Panda arm at a table). **Phase 2** (`vidlearn/video/`) turns a video of a human pick-and-place into a robot `Trajectory(ee_abs)` plus a reconstructed scene. Planned next: a broadly trained (open-vocabulary) object detector + segmentation tracker to replace the change-detection object discovery; then a learned latent-action / inverse-dynamics model; then RL fine-tuning in the Gymnasium env. The user's own test clips live in `Trainings_Videos/Video_1..5.mp4` (gitignored via `*.mp4`): fixed **top-down** camera (use `--pitch 90`), a Rubik's-cube-like object grasped with the whole hand from above; Video_4 starts with ~1.2 s of black frames, Video_5 is long with a pause inside the grasp. All five currently succeed in sim. User-facing text, CLI help, comments and README are in **German** — keep that convention.

## Commands (Windows / PowerShell)

`python` is **not** on PATH on this machine (only the Microsoft Store alias). Always use the venv interpreter:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1     # create .venv, install, fetch robot assets, run tests (idempotent; -Locked = pinned versions)
.venv\Scripts\python -m pytest -q                      # all tests (~40 s)
.venv\Scripts\python -m pytest tests/test_scripted.py::test_counter_check_other_scene_fails -q   # single test
.venv\Scripts\python scripts\view_scene.py --task pick_place          # interactive viewer
.venv\Scripts\python scripts\demo_scripted.py --task pick_place --episodes 3 --headless --save   # → data/demos/*.npz
.venv\Scripts\python scripts\play_trajectory.py data\demos\pick_place_000.npz --headless [--seed N --episodes K --record out.mp4]
.venv\Scripts\python scripts\video_to_trajectory.py --synthetic --compare      # phase 2 without a real video
.venv\Scripts\python scripts\video_to_trajectory.py Trainings_Videos\Video_1.mp4 --pitch 90 --preview --compare [--object auto|mark|none] [--redetect]
```

The video script caches `<name>_hands.npz` and `<name>_object.npz` next to the output in `data/from_video/`; pass `--redetect` (or delete them) after changing detection/tracking code, otherwise stale caches are reused.

`scripts/setup_assets.py` fetches both external assets into gitignored `third_party/`: the Menagerie Panda (sparse git clone; override path with env var `VIDLEARN_MENAGERIE`) and MediaPipe's `models/hand_landmarker.task`. `data/` and `*.mp4` are gitignored outputs. No linter is configured. Scripts that use `render_mode="human"` open a real window on the user's desktop — prefer `--headless` for verification.

## Architecture

Package `vidlearn/` (editable install), all simulation code in `vidlearn/sim/`.

**Scene is built in code, not XML files.** `scene.build_spec()` loads Menagerie's `panda.xml` via `mujoco.MjSpec`, modifies it, and attaches it into a base world spec with the prefix `panda/`. Every robot element name therefore carries that prefix — use the constants in `scene.py` (`ARM_JOINTS`, `TCP_SITE`, `GRIPPER_ACTUATOR`, `FINGER_BODIES`, `WRIST_CAMERA`, …), never bare Menagerie names. Deliberate deviations from Menagerie (documented in README): gravcomp on all links, gripper servo gains ×5 (`GRIPPER_GAIN_SCALE`), keyframes deleted, added `tcp` site and `wrist` camera. MjSpec API is MuJoCo-version-sensitive (currently 4.0.1).

**Each task defines its own scene.** A `Task` subclass in `tasks.py` declares a `SceneConfig` (which cubes, target zone, reach marker) and `horizon`; `TabletopEnv` compiles a separate `MjModel` per task. Tasks place objects in `reset(data, rng, options)` — random by seed or explicit via `options={"cubes": {"red": [x, y, yaw]}, "goal": [x, y, z]}` — and own `success()` / `reward()` / `metrics()`. Success criteria require release (no finger–cube contact), so holding an object over the goal does not count. Register new tasks in `TASKS`.

**Control pipeline in `TabletopEnv.step()`** (`env.py`), 20 Hz control over 25 physics substeps of 2 ms:
action → joint target (`joint_pos` directly; `ee_abs`/`ee_delta` via `DiffIK.solve`, warm-started from `q_cmd`) → rate limit to `max_joint_speed` → linear interpolation of the setpoint across substeps **plus velocity feedforward** `tau·dq/dt` with `tau = kv/kp` of the Menagerie position servos. The feedforward is what keeps TCP tracking error ~1 mm instead of ~4 cm; removing it breaks the tracking-error assertions in tests. `ee_delta` is relative to the *measured* TCP pose; `ee_abs` IK starts from the *commanded* `q_cmd`. Gripper action is always last, in [0, 1] with 1 = closed.

**`Trajectory` (`trajectory.py`) is the contract between future video models and the simulator.** `.npz` with `control_mode`, `dt`, `actions (T, D)`, JSON `meta` (`task`, `seed`, `source`, …) and optional `extra_*` arrays (e.g. `obs_image_front` from `demo_scripted.py --with-images`). `play_trajectory.py` takes task and seed from `meta` by default; `rollout.run_trajectory()` resamples to the env's `dt` if needed (ee_delta resampling deliberately raises) and returns `RolloutResult` (success, mean/max TCP tracking error). The scripted expert (`scripted.py`) produces **open-loop** `ee_abs` trajectories from the initial state — that is why replaying one in a different seed must fail (tested as the "Gegenprobe").

**Rendering:** `render_mode="human"` uses `mujoco.viewer.launch_passive` (physics stepped by our code, real-time pacing via `env.speed`); key presses arrive on the viewer thread via `_on_key` (Space toggles `env.paused`, other keys go to `env.key_queue` for scripts to poll). `env.overlay` (`viz.Overlay`) draws planned path / actual TCP trace / target into both the viewer's `user_scn` and offscreen `mujoco.Renderer` scenes. `env.status_text` adds `Name=Wert` lines to the viewer's text overlay.

**Video pipeline (`vidlearn/video/`)**, driven by `scripts/video_to_trajectory.py`:
- `hands.extract_hand_track` → `HandTrack` (one selected hand per frame: normalized `image_lm` + metric, hand-centred `world_lm`). MediaPipe **1.x** only has the Tasks API (`mediapipe.tasks.python.vision.HandLandmarker`, VIDEO mode, needs the `.task` file); `mp.solutions` no longer exists. Its world landmarks are axis-aligned with the camera (x right, y down, z away) — this is what lets `geometry.solve_translation` recover the hand's camera-frame position as a translation-only linear least-squares problem. Handedness labels match the real hand for non-mirrored footage. The script caches tracks as `<name>_hands.npz`.
- **Grip detection is object-based by default.** Thumb–index aperture (`retarget.detect_grip`) fails for whole-hand grasps (aperture ≈ object width ≈ relaxed hand), so: `objects.find_moved_object` finds the start box by change detection (hand/arm-masked median of early vs late frames → changed blobs → `select_candidate` picks one that was present at the start and that the hand comes close to) → `objects.track_object` (OpenCV CSRT, before `init_t` the object is assumed static) → `interaction.grip_from_object` (double threshold on object speed in object-sizes/s: a segment needs a fast "trigger" and lasts from onset until sustained rest ≥ `min_rest`; hand must be near; short pauses with hand on object are merged). The resulting per-frame `closed` array is passed to `retarget(..., closed_override=...)`. `select_candidate` is the intended plug-in point for a future learned detector (it takes generic `Candidate`s). Hand and object tracks must share the same time axis (same start/end/stride).
- `retarget.retarget(track, RetargetConfig, closed_override=None)` is the core: lift to 3D → gap-fill/smooth (depth smoothed more) → grip state (override or aperture) → camera→table rotation (`cam_to_table_rotation(pitch)`; pitch 30 = camera opposite the person like sim camera `front`, 90 = top-down) → anchor first grasp point at `GRASP_Z` and the first-grasp/last-release midpoint at `workspace_center` → workspace fit (scale judged only on the grasp→release segment, rest clamped) → height "contact fix" interpolated between **all** grasp/release events (object is on the table there) → resample to 20 Hz → **clearance funnel** (`resting_object_xy`; outside carry phases the TCP must stay above the object top unless centred over it, fading out between `CLEAR_R2`/`CLEAR_R3` to avoid height jumps) → at each gripper change insert `grip_settle` (old state) + `grip_pause` (new state) holds → prepend min-jerk approach from home TCP. Output trajectory carries `meta["scene"]` (cube at first grasp xy, goal/blue cube at last release xy) and `extras["source_time"]` (video time per step, NaN during approach) used by `preview.write_comparison`. Without the funnel, human side-approaches make the gripper push the cube away (see `test_clearance_funnel_prevents_pushing_on_side_approach`).
- `synthetic.make_synthetic_track` projects a known 3D pick-and-place through a pinhole camera in MediaPipe's format and also returns the matching `ObjectTrack` (`truth["object_track"]`); `render_synthetic_video` renders a textured cube so object discovery + CSRT can be tested without real footage. Tests use these for exact reconstruction and sim success under noise, dropouts, wrong pitch/FOV, whole-hand grasps and side approaches.

## Conventions

- Quaternions are MuJoCo order **(w, x, y, z)**; helpers in `ik.py` (`topdown_quat(yaw)` = gripper pointing down, yaw 0 = home orientation).
- World frame = robot base; table surface at z = 0; x points away from the robot; cubes are 5 cm (`CUBE_HALF`).
- Tests assert the scripted expert reaches ≥ 90 % success with < 1 cm max tracking error — rerun `tests/test_scripted.py` after touching env control, IK, scene physics or the gripper; rerun `tests/test_video.py` after touching retargeting.
- Printed CLI output must survive non-UTF-8 Windows consoles: scripts call `sys.stdout.reconfigure(errors="replace")`; avoid characters like `→` in printed strings.
- OpenCV 5 renders thick `putText` as bold (wider) text, so outline-by-thick-stroke leaves artifacts — `preview._text` uses a dark background box instead. MP4 export (`rollout.save_video`) pads frames to even sizes for H.264.
