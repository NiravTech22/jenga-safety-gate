#!/usr/bin/env python3
"""Scripted approach: plan the claw's path to just in front of a picked Jenga block.

Stage 2 of the pipeline (picker -> APPROACH -> ACT grip/wiggle/pull -> gate). The plan ends at
the PRE-GRASP pose: claw open and level, pointing straight along the block, its pad midpoint
`--standoff` mm in front of the block's end. That is where every demo starts, so ACT takes over
from there.

Path, in two legs:
  1. joint-space move from the arm's present pose to a RETREAT point (`--retreat` mm further
     back on the same line; shortened automatically when a level claw cannot reach that close
     to the arm base), checked so the claw tip never gets nearer the tower than the
     pre-grasp plane on the way;
  2. a straight line from the retreat point to the pre-grasp point, inverse kinematics every
     5 mm, so the last part of the approach is a slow, straight, level slide.

Inverse kinematics: damped least squares on the calibrated MuJoCo twin (twin/arm_twin.py), over
the five hinge joints. Targets: the claw pad midpoint at the point (priority), the claw pointing
along the approach line, the pads level. The SO-101 has no joint that turns the claw left or right
on its own, so for side (L/R) blocks the claw points about 4-5 deg off the block's line; the plan
reports it.

Output: a JSON plan (joint ticks per waypoint) for `gamepad_teleop.py --plan`, which follows it
ONLY while Y is held (release = stop and hold). Nothing here moves the real arm.

Usage
  python twin/approach.py --layer0 pointing --pick 8M                       # start = live telemetry
  python twin/approach.py --layer0 pointing --pick 8M --removed 6M --from-camera --view
  python twin/approach.py --grasp 371.6 0 133.6 --start rest --view          # any point, from rest
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

TWIN = Path(__file__).resolve().parent
sys.path.insert(0, str(TWIN))
import arm_twin as at  # noqa: E402
import block_picker as bp  # noqa: E402
import tower_physics as TP  # noqa: E402

HINGES = at.HINGES
SEEDS = [np.radians(s) for s in ([0, 0, 0, 0, 0], [0, -30, 60, -40, 0], [0, 40, 50, -90, 0],
                                  [0, -40, 30, 10, 0], [0, 20, 20, -40, 0])]
POS_TOL_MM = 2.0          # accept an IK solution within this of the target...
POINT_TOL_DEG = 6.0       # ...pointing this close to the approach line
LIMIT_MARGIN_DEG = 3.0    # and this far inside every joint range
TOWER_HALF_MM = 37.4 + 25  # half a block length + clearance: lateral distance that is "beside" the tower


class PlanError(RuntimeError):
    pass


class Kin:
    """Claw features of the twin at a joint pose: tip (pad midpoint), pointing axis, pad axis."""

    def __init__(self, arm=None):
        self.arm = arm or at.Arm()
        m = self.arm.m
        self.wr = m.joint("wrist_roll").id
        rng = np.array([m.jnt_range[m.joint(n).id] for n in HINGES])
        mg = math.radians(LIMIT_MARGIN_DEG)
        self.lo, self.hi = rng[:, 0] + mg, rng[:, 1] - mg

    def feats(self, q5):
        arm, d = self.arm, self.arm.d
        arm.set_q({**dict(zip(HINGES, q5)), "gripper": 0.0})
        R, o = d.site_xmat[arm.base].reshape(3, 3), d.site_xpos[arm.base]
        tip = arm.tip_xyz()
        anchor = R.T @ (d.xanchor[self.wr] - o)
        fwd = tip - anchor
        pl, pr = (R.T @ (d.site_xpos[i] - o) for i in arm.pads)
        pad = pl - pr
        return tip, fwd / np.linalg.norm(fwd), pad / np.linalg.norm(pad)

    def solve(self, target, away, seed, iters=150, w_ori=0.05):
        """Damped least squares, clipped to the joint ranges. Returns (q, pos_err_mm, point_err_deg)."""
        q = np.clip(np.asarray(seed, float), self.lo, self.hi)

        def res(q):
            t, f, p = self.feats(q)
            return np.r_[t - target, w_ori * (f - away), w_ori * p[2]]

        for _ in range(iters):
            r = res(q)
            if np.linalg.norm(r[:3]) < 1e-5 and np.linalg.norm(r[3:]) < 1e-4:
                break
            J = np.empty((len(r), 5))
            for k in range(5):
                dq = q.copy(); dq[k] += 1e-5
                J[:, k] = (res(dq) - r) / 1e-5
            step = -np.linalg.solve(J.T @ J + 1e-3 * np.eye(5), J.T @ r)
            q = np.clip(q + np.clip(step, -.2, .2), self.lo, self.hi)
        t, f, _ = self.feats(q)
        return q, float(np.linalg.norm(t - target) * 1000), float(np.degrees(np.arccos(np.clip(f @ away, -1, 1))))

    def best(self, target, away, seeds):
        sols = [self.solve(target, away, s) for s in seeds]
        return min(sols, key=lambda s: s[1] + s[2] / 10)


def check(sol, what):
    q, pe, ae = sol
    if pe > POS_TOL_MM or ae > POINT_TOL_DEG:
        raise PlanError(f"{what}: out of reach (position error {pe:.1f} mm, pointing error {ae:.1f} deg)")
    return sol


def approach_line(tower_xy_mm):
    """Unit approach direction (horizontal, base frame): from the pan axis toward the tower centre."""
    away = np.asarray(tower_xy_mm, float) / 1000 - bp.PAN_AXIS_XY
    away /= np.linalg.norm(away)
    return np.array([away[0], away[1], 0.0])


TABLE_CLEAR_M = 0.005     # claw tip never below this height on the way (table = arm base plane)


def leg1_clear(kin, q_from, q_to, grasp, away, standoff_m, n=40):
    """Joint-space leg: the tip stays behind the pre-grasp plane unless it is well beside the tower,
    and above the table. Returns (fraction, tip, reason) of the first offending sample, or None."""
    side = np.array([-away[1], away[0], 0.0])
    for s in np.linspace(0, 1, n):
        t, _, _ = kin.feats(q_from + s * (q_to - q_from))
        rel = t - grasp
        if rel @ away > -standoff_m + 1e-3 and abs(rel @ side) < TOWER_HALF_MM / 1000:
            return s, t, "inside the tower zone"
        if t[2] < TABLE_CLEAR_M:
            return s, t, "below the table"
    return None


def calibrated_tick_limits(robot_id, margin=40):
    """The limits gamepad_teleop.py enforces (LeRobot calibration range minus its default margin)."""
    path = at.lerobot_cal_path(robot_id)
    if not path:
        return None
    cal = json.loads(Path(path).read_text())
    return {n: (cal[n]["range_min"] + margin, cal[n]["range_max"] - margin) for n in at.JOINT_NAMES if n in cal}


def plan(grasp_mm, tower_xy_mm, start_q, jm, standoff_mm=40.0, retreat_mm=40.0, step_mm=5.0, kin=None,
         tick_limits=None):
    """Waypoints (joint angles + ticks) from start_q (5 hinge angles, rad) to the pre-grasp pose.
    With tick_limits, every waypoint must lie inside them: teleop refuses (never clips) a plan that does not."""
    kin = kin or Kin()
    grasp = np.asarray(grasp_mm, float) / 1000
    away = approach_line(tower_xy_mm)
    pre = grasp - away * standoff_mm / 1000
    # A level claw cannot come much closer to the arm base than ~280 mm (~340 mm at the lowest
    # layers), so shorten the straight slide until its start is reachable.
    for retreat_mm in np.arange(retreat_mm, 4.9, -5.0):
        far = pre - away * retreat_mm / 1000
        sol = kin.best(far, away, [start_q] + SEEDS)
        if sol[1] <= POS_TOL_MM and sol[2] <= POINT_TOL_DEG:
            break
    q_far = check(sol, "retreat point")
    retreat_mm = float(retreat_mm)
    q_cur, line = q_far[0], [q_far]
    n = max(1, int(math.ceil(retreat_mm / step_mm)))
    for i in range(1, n + 1):
        p = far + (pre - far) * i / n
        line.append(check(kin.solve(p, away, q_cur), f"approach line at {i * step_mm:.0f} mm"))
        q_cur = line[-1][0]
    hit = leg1_clear(kin, np.asarray(start_q, float), q_far[0], grasp, away, standoff_mm / 1000)
    if hit:
        raise PlanError(f"the move from the present pose to the retreat point passes {hit[2]} "
                        f"(claw at {np.round(hit[1] * 1000).tolist()} mm, {hit[0]:.0%} of the way); "
                        f"raise the claw / move the arm back and replan")
    # Claw: as open as the execution limits allow. LeRobot puts "fully open" at the calibration's
    # range_max, while teleop keeps a margin inside it; the claw opening is not part of the checked
    # geometry (88 mm open vs a 25 mm block), so it is the one target that may be pulled inside.
    open_tick = jm.ticks("gripper", 0.0)
    if tick_limits and "gripper" in tick_limits:
        open_tick = float(np.clip(open_tick, *tick_limits["gripper"]))
    claw_q = jm.q("gripper", open_tick)

    def wp(name, q, pe, ae):
        q = {**dict(zip(HINGES, map(float, q))), "gripper": claw_q}
        return dict(name=name, q_rad=q, ticks={n: round(jm.ticks(n, v), 1) for n, v in q.items()},
                    pos_err_mm=round(pe, 2), point_err_deg=round(ae, 1))

    start = {**dict(zip(HINGES, map(float, start_q))), "gripper": None}
    wps = [wp("retreat", *q_far)] + [wp(f"line{i}", *s) for i, s in enumerate(line[1:], 1)]
    wps[-1]["name"] = "pre_grasp"
    for w in wps if tick_limits else []:
        for n, v in w["ticks"].items():
            lo, hi = tick_limits.get(n, (-math.inf, math.inf))
            if not lo <= v <= hi:
                raise PlanError(f"{w['name']} needs {n} at {v:.0f} ticks, outside the calibrated limits "
                                f"{lo:.0f}..{hi:.0f} (twin and calibration disagree, or the target is at the edge)")
    return dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S"), grasp_mm=[round(v, 1) for v in grasp_mm],
        tower_xy_mm=[round(v, 1) for v in tower_xy_mm], standoff_mm=standoff_mm, retreat_mm=retreat_mm,
        approach_dir=[round(v, 4) for v in away], open_tick=round(open_tick, 1),
        start_ticks={n: round(jm.ticks(n, v), 1) for n, v in start.items() if v is not None},
        waypoints=wps,
        worst_point_err_deg=max(w["point_err_deg"] for w in wps),
    )


def start_pose(src, jm, telemetry):
    if src == "rest":
        return np.radians([0, -100, 97, 60, 0]) * 0.95      # folded, claw up and back: well clear
    tele = json.loads(Path(telemetry).read_text())
    if time.monotonic() - tele["state_timestamp"] > 2:
        raise PlanError(f"{telemetry} is stale: start gamepad_teleop.py so the plan starts from the real pose")
    t = dict(zip(at.JOINT_NAMES, tele["joint_state"]))
    return np.array([jm.q(n, t[n]) for n in HINGES])


def view(result, kin):
    import mujoco.viewer
    qs = [np.array([w["q_rad"][n] for n in HINGES]) for w in result["waypoints"]]
    path = [kin_q for a, b in zip([result["_start_q"]] + qs[:-1], qs) for kin_q in np.linspace(a, b, 15)]
    with mujoco.viewer.launch_passive(kin.arm.m, kin.arm.d) as v:
        while v.is_running():
            for q in path + [path[-1]] * 30:
                if not v.is_running():
                    break
                kin.feats(q); v.sync(); time.sleep(1 / 30)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tgt = ap.add_mutually_exclusive_group(required=True)
    tgt.add_argument("--pick", help="block name as block_picker prints it, e.g. 8M (needs --layer0)")
    tgt.add_argument("--grasp", type=float, nargs=3, metavar=("X", "Y", "Z"), help="grasp point, arm frame mm")
    ap.add_argument("--layer0", choices=["pointing", "crossing"])
    ap.add_argument("--removed", nargs="*", default=[])
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--tower", type=float, nargs=3, metavar=("X_MM", "Y_MM", "YAW_DEG"), default=[409.0, 0.0, -90.0])
    ap.add_argument("--from-camera", action="store_true", help="measure the tower with the overhead camera")
    ap.add_argument("--standoff", type=float, default=40.0, help="pre-grasp: pad midpoint this far in front, mm")
    ap.add_argument("--retreat", type=float, default=40.0, help="straight final slide length, mm (shortened if unreachable)")
    ap.add_argument("--start", choices=["telemetry", "rest"], default="telemetry")
    ap.add_argument("--telemetry", default="logs/arm_latest.json")
    ap.add_argument("--robot-id", default="jenga_follower")
    ap.add_argument("--out", default="logs/approach_plan.json")
    ap.add_argument("--view", action="store_true", help="animate the plan in the MuJoCo viewer")
    a = ap.parse_args(argv)

    jm = at.JointMap.load(at.MAP_PATH, at.lerobot_cal_path(a.robot_id))
    tower = list(a.tower)
    if a.from_camera:
        tower = list(bp.tower_from_camera(0, "data/calibration/overhead_intrinsics.json",
                                          "data/calibration/overhead_extrinsics.json", [0, -0.09], 0.010, 45.3))
    if a.pick:
        if not a.layer0:
            ap.error("--pick needs --layer0")
        p = TP.TowerPhysics(); p.layers.value = a.layers
        removed = bp.parse_removed(a.removed, a.layer0)
        picks = {r["name"]: r for r in bp.rank(p, removed, a.layer0, min_layer=0)}
        if a.pick not in picks:
            ap.error(f"{a.pick} is not a block the arm can pull here (layer must point at the arm and be present)")
        r = picks[a.pick]
        if not r["stands"]:
            print(f"WARNING: statics say removing {a.pick} topples the tower")
        grasp = bp.grasp_point(p, tower[:2], r["layer"], r["slot"])
    else:
        grasp = np.array(a.grasp)
    try:
        start = start_pose(a.start, jm, a.telemetry)
        kin = Kin()
        result = plan(grasp, tower[:2], start, jm, a.standoff, a.retreat, kin=kin,
                      tick_limits=calibrated_tick_limits(a.robot_id))
    except PlanError as exc:
        print(f"NO PLAN: {exc}")
        return 2
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    pre = result["waypoints"][-1]
    print(f"target {a.pick or ''} grasp point x={grasp[0]:.1f} y={grasp[1]:.1f} z={grasp[2]:.1f} mm; "
          f"pre-grasp {a.standoff:.0f} mm in front")
    print(f"{len(result['waypoints'])} waypoints; worst pointing error {result['worst_point_err_deg']:.1f} deg")
    print("pre-grasp joints (deg): " + " ".join(f"{math.degrees(pre['q_rad'][n]):+.0f}"
                                                 for n in HINGES))
    print(f"plan -> {a.out}   run it: gamepad_teleop.py --plan {a.out}  (hold Y to move, release to stop)")
    if a.view:
        result["_start_q"] = start
        view(result, kin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
