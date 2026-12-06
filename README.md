# V1 walk demo

The ETHRC Humanoid V1 simulated in [MuJoCo](https://mujoco.org) (WebAssembly) in the browser and walked with the
keyboard or on-screen thumbsticks. An InstantTrack teleop policy runs in [onnxruntime-web](https://onnxruntime.ai) on WebGPU, or on WASM
when WebGPU isn't available. The policy runs through a JavaScript port of the robot's own InstantTrack runtime.

**Live:** https://ethroboticsclub.github.io/v1-walk-demo/

## Controls

| Key | Action |
| --- | --- |
| hold <kbd>W</kbd> / <kbd>S</kbd> | walk forward / back (0.8 m/s) |
| hold <kbd>A</kbd> / <kbd>D</kbd> | walk left / right (0.6 m/s) |
| hold <kbd>Q</kbd> / <kbd>E</kbd> | turn left / right (0.6 rad/s); alone, it walks a tight circle (0.35 m/s forward), see below |
| <kbd>C</kbd> (or the camera button) | camera: *chase* (the default: follows the robot and turns with its heading, smoothed over 0.4 s) or *free* (follows its position only); remembered, or set with `?cam=chase` / `?cam=free` |
| <kbd>Space</kbd> | stop (release all keys) |
| <kbd>R</kbd> | reset to standing at the origin |
| mouse | drag to orbit, scroll to zoom (the camera follows the robot) |

On touch devices two thumbsticks appear. The *sticks* button in the help panel turns them on or off on any device
(remembered per browser), and `?touch=1` / `?touch=0` forces them. The left one walks (up forward,
left/right sideways) and the right one turns (left/right). Both are analog, scaled to the same limits as the keys, and
work at the same time. Releasing a stick stops that motion. A turn alone walks the tight circle, slower for a partial
turn. Drag elsewhere to orbit, pinch to zoom, and use the *reset* button in the help panel instead of <kbd>R</kbd>.

Driving works like the robot dashboard's hold-to-drive pad. While a key is held, the page sends the velocity every
0.1 s with a 0.5 s expiry, and it sends one zero when the key is released. The virtual root ramps toward the command
at 0.8 m/s² (1.5 rad/s² for yaw). A held key commands the full
limit. The robot lags the command. With the default policy it covers roughly 55–70 % of the commanded distance in
every direction (the previous `walkglide2-2h` policy: about 60 % forward and sideways, a quarter backward).

The HUD shows:
- the commanded speeds (the virtual root's ramped speeds) next to the robot's actual speeds, in its heading frame
- the policy backend
- the sim's real-time factor
- the time per 20 ms control step (policy plus physics)
- the goal state: standing, live with its 1.5 s entry ramp, or frozen

A faint sphere marks the goal's head point and a ring marks the virtual root. If the browser can't keep up, sim time
slows down; policy steps are never skipped.

## What runs

- **Policies** (the menu at the top left, or `?bundle=<name>`). All are deploy bundles of
  [instantTrack-v1](https://github.com/ETHRoboticsClub/instantTrack-v1), trained on BONES-SEED motion data. Only the
  exported networks are published here.
  - `models/walk-rate-s2/`: commit `4f0ac11` plus uncommitted changes (branch `teleop-v1-robust`), run
    `v1-teleop-robust-rate-s2`, iteration 63909 (about 2 h on one L40S). The walk-drive-1h setup plus series-elastic
    joint give on the hips and knees (the policy sees the drive-side encoder), a torque-limit penalty, a gantry cable
    that lowers and unhooks mid-episode, randomized floor and sole contact stiffness, and a stronger action-rate
    penalty. Its gait is the smoothest so far (leg action rate 0.10 vs 0.23, joint acceleration about half). It
    falls 1/30 on the humanoid-sim walking scripts (MJWarp and Kamino), 0/50 on the controls sim's normal floor,
    2/50 at friction 0.4 and 3/50 on a soft floor. But it walks forward only: commanded 4 s at 0.6 m/s left or
    0.5 m/s back it moves 0.05 m and 0.12 m (walk-drive-1h: 1.4 m and 1.2 m). The action-rate penalty cost it the
    sideways and backward steps, so it was the default only briefly.
  - `models/walk-rate20-s2/` (default): commit `4f0ac11` plus uncommitted changes (branch `teleop-v1-robust`), run
    `v1-teleop-robust-rate20-s2`, iteration 64595 (about 2 h on one L40S). As walk-rate-s2 below, with the
    action-rate weight at 0.2 instead of 0.3 (default 0.1). It keeps the sideways and backward steps walk-rate-s2 lost:
    4 s at 0.6 m/s left or right moves it 1.0–1.4 m, at 0.5 m/s back 0.55–0.6 m (walk-drive-1h about 1.2 m). Smoother
    than walk-drive-1h in the controls plant on a mixed walk: leg action rate 0.073 vs 0.093, joint acceleration RMS
    12.4 vs 17.6 rad/s², vertical bounce 1.46 vs 1.98 m/s². In the controls plant no falls in 150 walks (50 each on
    the stiff floor, friction 0.4 and a soft floor). In humanoid-sim (MJWarp and Kamino) it falls on the longest walk
    script (walk9, all three runs) and once on walk1 in Kamino: 4 of 30 walks.
  - `models/walk-drive-1h/`: commit `4f0ac11` (the `--drive_dr` drive randomization; the bundle records 8a36fe9, its uncommitted base; branch
    `teleop-v1-robust`), run `v1-teleop-walkglide2-wr-push-drive-s1`, iteration 34200 (about 1 h on one L40S). The
    walk-push-1h setup plus, per episode and joint: PD gains 0.6–1.1x on the legs (joint give), backlash up to
    0.6° (legs) / 1.1° (ankles), armature, damping and friction spread, 0.75–1x strength, the drives' torque-speed
    curves, and link and torso masses. In the controls sim: 0/70 falls on the walking scripts (walk-push-1h 2/70),
    5/154 on the push scripts (18/154), and 63–81 % of the command in every direction.
  - `models/walk-push-1h/`: commit `8a36fe9`, run `v1-teleop-walkglide2-wr-push-s1`, iteration 34200
    (about 1 h on one L40S). Direction-balanced walking resets (`--walk_reset 0.2`) and strong pushes
    (`--push 1,3,1.2,0.6`). In the controls sim it walks 56–69 % of the command in every direction and falls far
    less from 2 m/s shoves than the 2 h policy.
  - `models/walk-vel-1h/`: same commit, run `v1-teleop-walkglide2-wr-vel2-s2`, iteration 34200. Walking resets plus
    `--root_vel_reward 2.0`: the most even walking (60–80 % in every direction), slightly worse tracking.
  - `models/walkglide2-2h/`: commit `cdec3b6`, run `v1-teleop-walkglide2-2h-s0`, iteration 71280, the previous default.
  - `models/walkglide/`: commit `e5e1fd9`, run `v1-teleop-walkglide-s0`, iteration 33993, the first walking policy.
- **Runtime** (`src/instanttrack.js`, `src/quat.js`): a port of `ethrc_policy_core/instanttrack/{runtime,goal,walk,bundle}.py`
  from ETHRC-Humanoid-Controls, limited to the velocity path:
  - A planar velocity walks a `VirtualRoot` (accel limits, turn then walk) that carries the bundle's standing goal.
  - `GoalStream` keeps the last K = 5 goal frames, newest first. It has the standing, live and frozen states, a 0.25 s
    staleness window, anchoring and the 1.5 s smoothstep entry ramp.
  - The observation is built as on the robot: joint positions minus defaults, joint velocities, base angular velocity,
    gravity in the base frame, the last action, and the first two columns of R_baseᵀ R_head. The head is yaw-only for
    this bundle. A 10-frame history (oldest first) feeds the network with `obs_history`, `head_pos`, `head_quat`
    (wxyz), `hand_pos` and `hand_valid`.
  - Targets are `default + action · scale`, clamped to the reference bounds.
  - The quaternion math copies the robot's `quat.py` operation for operation.
- **Simulators** (the simulator menu, or `?sim=training|plant`). Both are MuJoCo; they differ in how the robot is
  modelled. The GPU simulators of the sim2sim checks (MJWarp, Kamino) can't run in a browser. MJWarp is MuJoCo's physics
  on the GPU, so the training model here stands in for it.
- **Training model** (`src/sim.js` V1Sim, `assets/v1_physics.xml`, the default): the V1 as instantTrack-v1 trains on it
  (`src/instanttrack/v1/v1_constants.py`, `env.py`):
  - the controls MJCF's bodies, inertials, joint armature, damping and friction
  - ground contact on the soles and the few bodies that touch the floor in falls, with no self-collision
  - one MuJoCo `<position>` actuator per joint with the policy's training PD (from the ONNX metadata) and the drive's
    effort limit
  - a flat plane, and a 5 ms step with 4 sim steps per 20 ms policy step (implicitfast, pyramidal cones, Newton)
  - an ideal IMU (ground-truth base orientation and rate) and no latency, as in training

  The robot starts standing in the default pose with its soles on the floor.
- **Controls plant** (`src/plant.js` PlantSim, `assets/v1_plant.{xml,json}` from `tools/build_plant.py`): the robot
  as ETHRC-Humanoid-Controls simulates it (`ethrc_sim.plant.Plant`), the plant `tools/sim2sim_controls.py` checks
  policies in before they go on the robot, with the policy's training gains (`--gains train`):
  - the controls MJCF, all of whose meshes collide: the feet and shins on the floor, and the robot with itself between
    non-adjacent bodies. Each mesh is inlined as its convex hull, which is what MuJoCo collides against.
  - a 2 ms step, with the PD run at every step (10 per policy step)
  - every drive's datasheet torque-speed envelope (`ethrc_ssot.torque_envelope`): the torque it can drive with falls
    to zero at the no-load speed, and it can brake up to its peak
  - the parallel ankles: two crank drives per ankle. The joint-space PD torque goes to the cranks through the linkage
    (τ_crank = J⁻ᵀ τ), each crank clips it at its own speed, and the joints get Jᵀ of that. The crank angles and J
    are the controls core's, tabulated every 0.01 rad over the ankle's range and interpolated bilinearly.
  - the crank stops (`ethrc_sim.ankle_stops`): a crank past its stop is projected back onto it and takes a
    zero-restitution impulse through the full inertia matrix
  - optionally (`?latency=1`) the deployed command latency (`ethrc_ssot.command_latency`): each policy step's
    targets reach the drives after 18.2 ms ± 2.4 ms (normal, drawn per step, never overtaking the previous one)

  Given the same initial state and targets it reproduces the Python plant to 4 decimals until a crank stop is pressed
  continuously, and stays within 0.01 rad over 0.2 s of that (a falling robot). The ankle table's interpolation
  accounts for the difference. Walking closed-loop with walk-rate-s2, x and y in metres at t = 6 s
  (`sim2sim_controls.py --velocity` against `node test/headless.mjs --sim plant`):

  | command (4 s) | Python plant | JS plant | JS training model |
  | --- | --- | --- | --- |
  | forward 0.5 m/s | 1.16, −0.04 | 1.09, −0.04 | 1.31, −0.03 |
  | forward 0.8 m/s | 1.51, 0.05 | 1.48, −0.12 | 2.12, −0.09 |
  | left 0.6 m/s | −0.05, 0.05 | −0.09, 0.03 | −0.08, 0.04 |
  | back 0.5 m/s | −0.13, 0 | −0.14, −0.03 | −0.12, −0.02 |
  | forward 0.6 + turn 0.4 | 1.20, 0.98 | 1.01, 0.86 | 1.21, 1.15 |

  Not ported: the IMU chain (MTi-610 noise and the Madgwick filter); the policy reads the base state ideally, as with
  the training model.
- **Floors** (the floor menu, or `?floor=`): the model's own, or the controls sim2sim floor variants. The floor geom
  takes priority in the contact, so its friction and stiffness are what the robot gets: concrete (μ 0.6, stiff),
  slippery (μ 0.4) and a rubber mat (μ 1, a 30 ms contact time constant, so the soles sink about a centimetre).

### Simplified compared with the robot (the training model; the controls plant covers the first two)

- **Ankle:** a serial pitch/roll joint pair driven by joint-space PD, as in training. The real ankle is a parallel
  crank linkage. The robot runtime projects ankle targets onto what the linkage can reach. This demo doesn't, and leaves
  the ankle targets unbounded.
- **Drives:** ideal PD torques with the training gains, clipped at each drive's effort limit. There are no
  per-device signs, torque-speed curves, bus or drive delays, or crank stops.
- **Reference bounds:** joint range ± effort / kp (the robot's `reference_bound` at zero velocity and feed-forward,
  with the policy's kp). The robot uses the stiffer of the policy's gains and the drive's baseline gains.
- **Inputs:** no IMU noise, filter or latency, and no PICO/VR teleop. Only the keyboard velocity path is ported.
- **Model:** the visual meshes are decimated (about 200k triangles, merged per body). The physics model keeps only
  the contact geoms (the collision meshes as their convex hulls), which is what MuJoCo collides anyway.

## Headless check

`test/headless.mjs` runs the page's code (`src/demo.js`) under Node, with the same MuJoCo WASM and onnxruntime-web on
its wasm (CPU) backend. It plays the scripted velocity commands of `tools/sim2sim_controls.py --velocity`: 2 s still,
4 s of command, 3 s still. It prints the base displacement in the start frame.

```sh
npm install
npm run check                                   # the suite below
node test/headless.mjs '2:0,0,0;4:0.5,0,0;3:0,0,0'
node test/headless.mjs '2:0,0,0;4:0.5,0,0;3:0,0,0' --bundle models/walk-rate-s2 --sim plant [--latency] [--floor mat]
```

The Python reference is `sim2sim_controls.py --bundle --velocity`, run through the robot's `InstantTrackRuntime` on
the controls plant (parallel ankle, drive models) with the walk limits lifted. Both columns are x, y in metres:

| command (4 s) | commanded | demo (JS) at t = 6 s | Python at t = 6 s | demo at 9 s | Python at 9 s | fell |
| --- | --- | --- | --- | --- | --- | --- |
| forward 0.5 m/s | 1.85, 0 | 1.51, 0.08 | 1.41, 0.09 | 1.73, 0.05 | 1.45, 0.03 | no / no |
| forward 0.8 m/s | 2.81, 0 | 2.41, −0.02 | 2.00, 0.14 | 2.65, −0.02 | 2.20, 0.14 | no / no |
| left 0.6 m/s | 0, 2.18 | −0.01, 0.64 | −0.04, 0.88 | 0.01, 0.64 | −0.01, 0.91 | no / no |
| forward 0.3 m/s | 1.15, 0 | 0.41, 0.03 | 0.38, 0.01 | 0.38, 0.01 | 0.35, 0.01 | no / no |
| back 0.5 m/s | −1.85, 0 | −0.11, 0 | −0.10, 0.01 | −0.02, 0 | −0.05, 0 | no / no |
| turn 0.6 rad/s (yaw at 9 s) | 2.29 rad | 1.93 rad | 2.06 rad | | | no / no |
| forward 0.6 + turn 0.4 | 1.35, 1.46 | 1.17, 1.20 | 1.13, 0.96 | 1.23, 1.37 | 1.18, 1.03 | no / no |

The demo's training-model sim walks a little further forward and a little less sideways than the controls plant.
The pattern is the same in both: it walks forward and sideways, turns, barely moves at 0.3 m/s or backward, and doesn't fall.

**Turning on the spot doesn't really turn it.** The yaw above is `base_link`'s, which is the upper torso (the goal's head body). On a pure turn command the goal head only rotates, and the policy follows it mostly by twisting: over 5 s at 0.6 rad/s (2.9 rad) the feet turn 1.4 rad while `torso_axial_rotation` ends at 0.6 rad and both hip rotations near -0.8 rad. With 0.35 m/s forward added it steps round a ~0.6 m circle, the feet follow the full turn and the torso stays straight (`node test/turn_trace.mjs '1:0,0,0;5:0.35,0,0.6;2:0,0,0'`). So Q/E alone command that.

## Swapping in another bundle

Put an `instanttrack/v1` bundle (`instanttrack.yaml` plus its ONNX, from `tools/export_onnx.py --live --bundle`) in
`models/<name>/` and open `?bundle=<name>`; add it to `POLICIES` in `src/main.js` to list it in the menu. Any URL of a bundle folder that serves CORS works too:
`?bundle=https://…/my-bundle/`.

The joints must be the V1's 22, in the bundle's order. The PD gains come from the ONNX metadata
(`joint_stiffness`, `joint_damping`). Without them the yaml's gains apply, with `ankle_motor_pd` for the ankles.
`?ep=wasm` or `?ep=webgpu` forces the execution provider. With this small network, WASM is often faster than WebGPU
(about 3.5 ms against 12 ms per control step in a headless Chrome test).

## Layout

```
index.html               the page (import map: three, onnxruntime-web, @mujoco/mujoco, js-yaml from jsDelivr)
src/main.js              rendering, input, the real-time loop, HUD
src/demo.js              policy + runtime + sim, one control step at a time (shared with the headless check)
src/instanttrack.js      the runtime port: bundle, GoalStream, VirtualRoot, InstantTrackRuntime, ONNX metadata
src/quat.js              the robot runtime's quaternion math
src/sim.js               the MuJoCo model wrapper, the training model, the floors
src/plant.js             the controls plant
assets/                  v1_physics.xml, v1_visual.{json,bin} (tools/build_assets.py);
                         v1_plant.{xml,json} (tools/build_plant.py)
models/<name>/           the published policy bundles (POLICIES in src/main.js; walk-rate20-s2 is the default)
test/headless.mjs        the headless check
tools/build_assets.py    rebuilds assets/ from an instantTrack-v1 checkout (data/v1_description)
tools/build_plant.py     rebuilds the controls plant from an ETHRC-Humanoid-Controls checkout (see its docstring)
```

It's a static site with no build step, served by GitHub Pages from `main`.
