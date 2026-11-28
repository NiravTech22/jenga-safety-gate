# Scripted approach (stage 2)

Pipeline: **picker** (`twin/block_picker.py`, which block keeps the tower standing) → **approach**
(this) → **ACT** (grip, wiggle, pull; learned from demos) → **gate** (wiggle load + world model).

`twin/approach.py` plans the claw's path from the arm's present pose to the **pre-grasp** pose:
claw open and level, pointing along the block, pad midpoint 40 mm in front of the block end.
Every demo starts there, so ACT takes over from that pose.

## Run it

```bash
# terminal 1 (keep running): teleop with the plan file watched
python scripts/tools/gamepad_teleop.py --port /dev/ttyACM0 --calibration-version jenga_follower \
  --speed 150 --plan logs/approach_plan.json
# START to arm. Fold the arm back (claw up, near its rest pose).

# terminal 2: plan from the live pose to the picked block
python twin/approach.py --layer0 pointing --pick 8M --removed 6M --view     # check it in the viewer
# then on the pad: HOLD Y. The arm follows the plan at --plan-speed (120 ticks/s ~ 10 deg/s).
# Release Y = stop and hold. B = freeze, BACK = limp, as always.
```

Re-run `approach.py` any time; teleop re-reads the plan on the next Y press. Every Y press re-checks
the arm (it must be armed): within 40 ticks of where the plan was made, or within 30 ticks of where
it paused when resuming. Moving the arm with the sticks or going limp after the plan started cancels
it. A plan outside the calibrated joint limits is refused, never clipped (`approach.py` already checks
this against the LeRobot calibration). In every refused case: plan again from the present pose.

## What it checks

* **Reach.** Inverse kinematics on the calibrated twin must put the claw within 2 mm of each
  waypoint and point within 6° of the approach line, 3° inside every joint limit. A level claw
  cannot come closer to the arm base than about 280 mm (340 mm at the lowest layers), so the
  straight final slide (default 40 mm) is shortened automatically near the reach limit.
* **Side blocks (L/R)** point about 5° off the block's line: the SO-101 has 5 joints and no
  joint that yaws the claw by itself. The plan reports it (`worst_point_err_deg`).
* **Tower and table.** On the joint-space move to the start of the slide, the claw tip may not
  enter the zone in front of the pre-grasp plane near the tower, nor go below the table. Only the
  tip is checked, not the whole claw: watch the first runs, finger on Y.

## Before trusting it on the real arm: the agreement check

The plan is only as good as three calibrations agreeing: tower position (overhead camera, about 1 cm),
the joint map (twin ↔ servo ticks) and the block geometry. Do this once:

1. Plan to a middle block, run it with Y, stop at the pre-grasp.
2. Measure the gap between the claw pads' midpoint and the block end with a ruler: should be
   40 mm, centred on the block, at the block's height.
3. Off by more than ~5 mm: re-check the tower position (`block_picker.py --from-camera`) and the
   twin (`twin/arm_twin.py mirror`), then plan again.
