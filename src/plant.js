// The controls plant: the V1 as the controls stack simulates it (ETHRC-Humanoid-Controls ethrc_sim.plant.Plant),
// the plant instantTrack-v1's tools/sim2sim_controls.py checks policies in, ported from there.
// assets/v1_plant.xml + v1_plant.json (tools/build_plant.py).
//
// Against the training model (src/sim.js V1Sim) it differs in
// - the model: the controls MJCF, whose meshes all collide (feet on the floor, and the robot with itself between
//   non-adjacent bodies), not only the soles; a 2 ms step, the PD run at every step;
// - the drives: each drive's datasheet torque-speed envelope (torque with the motion falls to zero at the no-load
//   speed; braking up to its peak), not a flat effort limit;
// - the ankles: the parallel linkage, two crank drives per ankle. The joint-space PD torque of both ankle joints
//   goes to the cranks through the linkage (tau_crank = J^-T tau), each crank clips it at its own speed, and the
//   joints get J^T of that (sim2sim_controls.py --gains train). The crank angles and J come from the controls core,
//   tabulated over the ankle's range every 0.01 rad and interpolated bilinearly;
// - optionally the deployed command path latency: each new target reaches the drives after a delay drawn per
//   policy step, normal with the identified mean (18.2 ms) and jitter (2.4 ms), never before the previous one.
// - the ankle crank stops (ethrc_sim.ankle_stops.RigidAnkleStops): after each step a crank past its stop is projected
//   back onto it (the joint pose that closes the linkage there, by Newton on the table) and takes a zero-restitution
//   impulse through the full inertia (the smallest one that stops every active stop's inward velocity).
// Not ported: the IMU chain (the policy reads the base state ideally, as in V1Sim).
// With the same initial state and targets it follows the Python plant to 1e-4 rad and better over a second of a
// falling robot (MuJoCo 3.17 here, 3.12 there).

import { RobotSim } from './sim.js';

/** The drive's output for a PD request at its speed (ethrc_ssot.torque_envelope.clip_torque). */
function clipTorque(tau, speed, drive) {
  const env = drive.envelope, s = Math.abs(speed);
  let driving = 0;
  if (s < env[env.length - 1][0]) {
    for (let i = 1; i < env.length; i++) {
      if (s <= env[i][0]) {
        const [s0, t0] = env[i - 1], [s1, t1] = env[i];
        driving = t0 + ((t1 - t0) * (s - s0)) / (s1 - s0);
        break;
      }
    }
  }
  const peak = drive.braking;
  driving = Math.min(driving, peak);
  const [lo, hi] = speed >= 0 ? [-peak, driving] : [-driving, peak];
  return Math.max(lo, Math.min(hi, tau));
}

/** A small seeded RNG (mulberry32) and a normal draw, for repeatable latency. */
function rng(seed) {
  let a = seed >>> 0;
  const u = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
}

class AnkleTable {
  constructor(spec) {
    this.origin = spec.grid.origin;
    this.step = spec.grid.step;
    [this.np, this.nr] = spec.grid.shape;
    this.t = Float64Array.from(spec.table, (x) => (x === null ? NaN : x));
    this.out = new Float64Array(6);
  }

  /** At standing (pitch, roll): crank (upper, lower), then J = d(crank)/d(pitch, roll) row-major. */
  at(p, r) {
    const fi = Math.min(Math.max((p - this.origin[0]) / this.step, 0), this.np - 1.000001);
    const fk = Math.min(Math.max((r - this.origin[1]) / this.step, 0), this.nr - 1.000001);
    const i = Math.floor(fi), k = Math.floor(fk), u = fi - i, v = fk - k;
    const t = this.t, nr = this.nr, o = this.out;
    const a = (i * nr + k) * 6, b = (i * nr + k + 1) * 6, c = ((i + 1) * nr + k) * 6, d = ((i + 1) * nr + k + 1) * 6;
    for (let n = 0; n < 6; n++) {
      o[n] = (1 - u) * ((1 - v) * t[a + n] + v * t[b + n]) + u * ((1 - v) * t[c + n] + v * t[d + n]);
    }
    return o;
  }

  /** The standing (pitch, roll) whose cranks are c, by Newton from seed; null if it does not converge. */
  toJoint(c0, c1, p, r) {
    for (let it = 0; it < 30; it++) {
      const [u0, u1, a, b, c, e] = this.at(p, r);
      const r0 = u0 - c0, r1 = u1 - c1;
      if (Math.abs(r0) < 1e-12 && Math.abs(r1) < 1e-12) return [p, r];
      const det = a * e - b * c;
      p -= (e * r0 - b * r1) / det;
      r -= (-c * r0 + a * r1) / det;
    }
    const [u0, u1] = this.at(p, r);
    return Math.abs(u0 - c0) < 1e-9 && Math.abs(u1 - c1) < 1e-9 ? [p, r] : null;
  }
}

/** Solve the small dense system A x = b (Gaussian elimination, partial pivoting); null if singular. */
function solve(A, b) {
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let k = 0; k < n; k++) {
    let piv = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(M[i][k]) > Math.abs(M[piv][k])) piv = i;
    if (Math.abs(M[piv][k]) < 1e-14) return null;
    [M[k], M[piv]] = [M[piv], M[k]];
    for (let i = k + 1; i < n; i++) {
      const f = M[i][k] / M[k][k];
      for (let j = k; j <= n; j++) M[i][j] -= f * M[k][j];
    }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let v = M[i][n];
    for (let j = i + 1; j < n; j++) v -= M[i][j] * x[j];
    x[i] = v / M[i][i];
  }
  return x;
}

/** The zero-restitution impulse of a few unilateral stops (ankle_stops._unilateral_impulse): over every active set,
 * the smallest impulse that leaves no stop moving inward. */
function unilateralImpulse(W, vn, tol) {
  const k = vn.length;
  let best = null, bestNorm = Infinity;
  for (let mask = 0; mask < 1 << k; mask++) {
    const act = [];
    for (let i = 0; i < k; i++) if (mask & (1 << i)) act.push(i);
    const imp = new Array(k).fill(0);
    if (act.length) {
      const x = solve(act.map((i) => act.map((j) => W[i][j])), act.map((i) => -vn[i]));
      if (!x) continue;
      const itol = 512 * Number.EPSILON * Math.max(1, Math.hypot(...x));
      if (x.some((v) => v < -itol)) continue;
      act.forEach((i, n) => (imp[i] = Math.max(x[n], 0)));
    }
    const res = vn.map((v, i) => v + W[i].reduce((a, w, j) => a + w * imp[j], 0));
    if (res.some((v) => v < -tol)) continue;
    if (act.some((i) => Math.abs(res[i]) > tol)) continue;
    const nrm = imp.reduce((a, v) => a + v * v, 0);
    if (nrm < bestNorm) [best, bestNorm] = [imp, nrm];
  }
  return best;
}

export class PlantSim extends RobotSim {
  /**
   * @param mujoco  the loaded @mujoco/mujoco module
   * @param xml     assets/v1_plant.xml
   * @param plant   assets/v1_plant.json, parsed
   * @param joints  bundle joints in policy order ({name, kp, kd})
   * @param o.latency  model the deployed command path latency
   * @param o.seed     its random draw's seed
   */
  constructor(mujoco, xml, plant, joints, o = {}) {
    super(mujoco, xml);
    this.bindJoints(joints);
    const col = new Map(joints.map((j, i) => [j.name, i]));
    this.kp = joints.map((j) => j.kp);
    this.kd = joints.map((j) => j.kd);
    this.effort = joints.map((j) => plant.joints[j.name]?.effort ?? Infinity);
    const inAnkle = new Set(Object.values(plant.ankles).flatMap((a) => a.joints));
    this.direct = [];
    joints.forEach((j, i) => {
      if (inAnkle.has(j.name)) return;
      const spec = plant.joints[j.name];
      if (!spec?.envelope) throw new Error(`the plant has no drive for ${j.name}`);
      this.direct.push({ i, drive: spec });
    });
    this.ankles = Object.values(plant.ankles).map((a) => ({
      cols: a.joints.map((n) => {
        if (!col.has(n)) throw new Error(`the policy has no joint ${n}`);
        return col.get(n);
      }),
      offset: a.standing_offset,
      drives: a.drives,
      stops: a.stops,
      table: new AnkleTable(a),
    }));
    if (this.direct.length + 2 * this.ankles.length !== joints.length) throw new Error('joints without a drive');
    this.latency = o.latency ? plant.latency : null;
    this.normal = rng(o.seed ?? 1);
    this.targets = new Float64Array(joints.length);
    this.nv = this.model.nv;
    this.buf = new mujoco.DoubleBuffer(this.nv);
    this.pending = [];
  }

  /** Standing in the default pose at the origin, facing +x, the lowest colliding point 1 mm above the floor. */
  reset(defaults) {
    const { mj, model: m, data: d } = this;
    mj.mj_resetData(m, d);
    d.qpos.set([0, 0, 1, 1, 0, 0, 0], 0);
    this.qadr.forEach((a, i) => (d.qpos[a] = defaults[i]));
    mj.mj_forward(m, d);
    d.qpos[2] -= this.lowestPoint() - 0.001;
    mj.mj_forward(m, d);
    this.pending = [];
    this.lastRelease = 0;
    this.targets.set(defaults);
  }

  lowestPoint() {
    const m = this.model, d = this.data;
    const MESH = this.mj.mjtGeom.mjGEOM_MESH.value, BOX = this.mj.mjtGeom.mjGEOM_BOX.value;
    let low = Infinity;
    for (let g = 0; g < m.ngeom; g++) {
      if (m.geom_bodyid[g] === 0 || !(m.geom_contype[g] || m.geom_conaffinity[g])) continue;
      const p = d.geom_xpos.subarray(3 * g, 3 * g + 3), R = d.geom_xmat.subarray(9 * g, 9 * g + 9);
      const z = (x, y, w) => p[2] + R[6] * x + R[7] * y + R[8] * w;
      if (m.geom_type[g] === MESH) {
        const k = m.geom_dataid[g], a = m.mesh_vertadr[k], n = m.mesh_vertnum[k], v = m.mesh_vert;
        for (let j = a; j < a + n; j++) low = Math.min(low, z(v[3 * j], v[3 * j + 1], v[3 * j + 2]));
      } else if (m.geom_type[g] === BOX) {
        const s = m.geom_size.subarray(3 * g, 3 * g + 3);
        for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) low = Math.min(low, z(sx * s[0], sy * s[1], sz * s[2]));
      } else {
        low = Math.min(low, p[2] - m.geom_rbound[g]);
      }
    }
    return low;
  }

  /** New joint targets (policy order); with latency they reach the drives later. */
  setTargets(targets) {
    if (!this.latency) {
      this.targets.set(targets);
      return;
    }
    const t = this.data.time;
    const delay = Math.max(0, this.latency.mean_s + this.latency.jitter_s * this.normal());
    const release = Math.max(t + delay, this.lastRelease);
    this.lastRelease = release;
    this.pending.push({ release, targets: Float64Array.from(targets) });
  }

  step(n = 1) {
    const { mj, model: m, data: d } = this;
    for (let s = 0; s < n; s++) {
      const qpos = d.qpos, qvel = d.qvel, f = d.qfrc_applied;
      while (this.pending.length && this.pending[0].release <= d.time + 1e-9) this.targets.set(this.pending.shift().targets);
      f.fill(0);
      const tg = this.targets, kp = this.kp, kd = this.kd;
      for (const { i, drive } of this.direct) {
        const q = qpos[this.qadr[i]], qd = qvel[this.vadr[i]];
        f[this.vadr[i]] += clipTorque(kp[i] * (tg[i] - q) - kd[i] * qd, qd, drive);
      }
      for (const an of this.ankles) {
        const [ip, ir] = an.cols;
        const qp = qpos[this.qadr[ip]], qr = qpos[this.qadr[ir]];
        const dp = qvel[this.vadr[ip]], dr = qvel[this.vadr[ir]];
        const [, , a, b, c, e] = an.table.at(qp - an.offset[0], qr - an.offset[1]);
        // joint-space PD, to the cranks (J^T x = tau), clipped at the crank speeds (J dq), back through J^T
        const t0 = kp[ip] * (tg[ip] - qp) - kd[ip] * dp, t1 = kp[ir] * (tg[ir] - qr) - kd[ir] * dr;
        const det = a * e - b * c;
        let x0 = (e * t0 - c * t1) / det, x1 = (-b * t0 + a * t1) / det;
        x0 = clipTorque(x0, a * dp + b * dr, an.drives[0]);
        x1 = clipTorque(x1, c * dp + e * dr, an.drives[1]);
        f[this.vadr[ip]] += a * x0 + c * x1;
        f[this.vadr[ir]] += b * x0 + e * x1;
      }
      mj.mj_step(m, d);
      this.enforceStops();
    }
  }

  /** The crank stops at the end of a step (RigidAnkleStops.enforce): project, then the impact impulse. */
  enforceStops() {
    const { mj, model: m, data: d } = this;
    const TOL = 1e-9;
    let projected = false;
    for (const an of this.ankles) {
      const [ip, ir] = an.cols, ap = this.qadr[ip], ar = this.qadr[ir];
      const p = d.qpos[ap] - an.offset[0], r = d.qpos[ar] - an.offset[1];
      const [c0, c1] = an.table.at(p, r);
      const t0 = Math.min(Math.max(c0, an.stops[0][0]), an.stops[0][1]);
      const t1 = Math.min(Math.max(c1, an.stops[1][0]), an.stops[1][1]);
      if (t0 === c0 && t1 === c1) continue;
      const s = an.table.toJoint(t0, t1, p, r);
      if (!s) continue; // the table cannot close it: leave the step as it is
      d.qpos[ap] = s[0] + an.offset[0];
      d.qpos[ar] = s[1] + an.offset[1];
      projected = true;
    }
    if (projected) mj.mj_forward(m, d);
    // the stops each crank sits on: their normals in velocity space (sign * the crank's J row on the ankle dofs)
    const normals = [];
    for (const an of this.ankles) {
      const [ip, ir] = an.cols;
      const [c0, c1, a, b, c, e] = an.table.at(d.qpos[this.qadr[ip]] - an.offset[0], d.qpos[this.qadr[ir]] - an.offset[1]);
      [[c0, a, b], [c1, c, e]].forEach(([cr, jp, jr], i) => {
        const [lo, hi] = an.stops[i];
        const sign = Math.abs(cr - lo) <= TOL ? 1 : Math.abs(cr - hi) <= TOL ? -1 : 0;
        if (sign) normals.push([[this.vadr[ip], sign * jp], [this.vadr[ir], sign * jr]]);
      });
    }
    if (!normals.length) return;
    const qvel = d.qvel;
    const vn = normals.map((n) => n.reduce((a, [k, w]) => a + w * qvel[k], 0));
    const nn = Math.sqrt(normals.reduce((a, n) => a + n.reduce((b, [, w]) => b + w * w, 0), 0));
    const tol = 512 * Number.EPSILON * Math.max(1, nn * Math.hypot(...qvel));
    if (vn.every((v) => v >= -tol)) return;
    if (!projected) mj.mj_forward(m, d); // the inertia at the end of the step
    const minvN = normals.map((n) => {
      const y = new Array(this.nv).fill(0);
      for (const [k, w] of n) y[k] = w;
      mj.mj_solveM(m, d, this.buf, y);
      return Float64Array.from(this.buf.GetView());
    });
    const W = normals.map((n) => minvN.map((col) => n.reduce((a, [k, w]) => a + w * col[k], 0)));
    const imp = unilateralImpulse(W, vn, tol);
    if (!imp) return;
    const v = d.qvel;
    for (let i = 0; i < this.nv; i++) v[i] += minvN.reduce((a, col, j) => a + col[i] * imp[j], 0);
    mj.mj_forward(m, d);
  }
}
