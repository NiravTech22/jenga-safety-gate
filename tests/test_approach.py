import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "twin"))
import approach as A  # noqa: E402
import arm_twin as at  # noqa: E402

TOWER = (409.0, 0.0)
REST = A.start_pose("rest", None, None)


@pytest.fixture(scope="module")
def kin():
    return A.Kin()


def test_middle_block_plan_ends_level_in_front_of_the_block(kin):
    jm = at.JointMap()
    plan = A.plan([371.6, 0, 133.6], TOWER, REST, jm, kin=kin)
    last = plan["waypoints"][-1]
    q = np.array([last["q_rad"][n] for n in A.HINGES])
    tip, fwd, pad = kin.feats(q)
    assert np.allclose(tip * 1000, [331.6, 0, 133.6], atol=1.0)          # 40 mm in front of the block end
    assert fwd[0] > math.cos(math.radians(1)) and abs(pad[2]) < 0.02      # pointing at it, pads level
    assert plan["worst_point_err_deg"] < 1


def test_final_slide_is_a_straight_line(kin):
    plan = A.plan([371.6, 0, 133.6], TOWER, REST, at.JointMap(), kin=kin)
    tips = [kin.feats(np.array([w["q_rad"][n] for n in A.HINGES]))[0] for w in plan["waypoints"]]
    for t in tips:
        assert abs(t[1]) < 1e-3 and abs(t[2] - 0.1336) < 1e-3              # on the approach line
    assert all(b[0] > a[0] for a, b in zip(tips, tips[1:]))               # always moving toward the block


def test_side_block_reports_pointing_error(kin):
    plan = A.plan([371.6, 25.3, 133.6], TOWER, REST, at.JointMap(), kin=kin)
    assert 3 < plan["worst_point_err_deg"] < A.POINT_TOL_DEG               # 5 joints: claw cannot yaw alone


def test_unreachable_target_is_refused(kin):
    with pytest.raises(A.PlanError, match="out of reach"):
        A.plan([700, 0, 133.6], (740, 0), REST, at.JointMap(), kin=kin)


def test_path_through_the_tower_is_refused(kin):
    inside = kin.best(np.array([0.39, 0, 0.13]), np.array([1.0, 0, 0]), A.SEEDS)[0]   # claw already at the tower
    with pytest.raises(A.PlanError, match="tower zone"):
        A.plan([371.6, 0, 133.6], TOWER, inside, at.JointMap(), kin=kin)


def test_ticks_follow_the_joint_map(kin):
    jm = at.JointMap({"elbow_flex": {"sign": -1, "zero_tick": 1395}})
    plan = A.plan([371.6, 0, 133.6], TOWER, REST, jm, kin=kin)
    w = plan["waypoints"][-1]
    assert w["ticks"]["elbow_flex"] == pytest.approx(jm.ticks("elbow_flex", w["q_rad"]["elbow_flex"]), abs=0.1)
    assert w["ticks"]["gripper"] == pytest.approx(jm.ticks("gripper", 0.0), abs=0.1)   # claw open


def test_plan_outside_calibrated_limits_is_refused(kin):
    tight = {n: (2040, 2056) for n in at.JOINT_NAMES}                    # nothing fits
    with pytest.raises(A.PlanError, match="outside the calibrated limits"):
        A.plan([371.6, 0, 133.6], TOWER, REST, at.JointMap(), kin=kin, tick_limits=tight)


def test_claw_open_target_respects_the_execution_margin(kin):
    # LeRobot default: open = range_max; teleop limits keep 40 ticks inside it (Codex P1 on #24)
    jm = at.JointMap({"gripper": {"closed_tick": 2042, "open_tick": 3549}})
    lim = {n: (0, 4095) for n in at.JOINT_NAMES}; lim["gripper"] = (2082, 3509)
    plan = A.plan([371.6, 0, 133.6], TOWER, REST, jm, kin=kin, tick_limits=lim)
    assert all(w["ticks"]["gripper"] == 3509 for w in plan["waypoints"])
