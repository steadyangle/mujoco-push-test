"""Checks the push test itself, mostly against answers that can be worked out by hand."""

import mujoco
import numpy as np
import pytest

from push_test import SIDES, WAIT, Push, Robot, fallen, limit, simulate, varied

G = 9.81
HALF_WIDTH, HEIGHT, MASS = 0.15, 1.2, 30.0


def no_motors(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    return np.zeros(model.nu)


def block(gravity: float = G) -> Robot:
    """A tall box standing on a thin foot. It has no motors, so only physics decides whether it falls."""
    foot = 0.01
    model = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option timestep="0.001" gravity="0 0 {-gravity}" integrator="implicitfast"/>
      <worldbody>
        <geom type="plane" size="5 5 .1"/>
        <body name="foot" pos="0 0 {foot}">
          <freejoint/>
          <geom type="box" size="{HALF_WIDTH} {HALF_WIDTH} {foot}" mass="0.001"/>
          <body name="chest" pos="0 0 {HEIGHT / 2}">
            <geom type="box" size="{HALF_WIDTH} {HALF_WIDTH} {HEIGHT / 2 - foot}" mass="{MASS}"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")
    return Robot(model, model.qpos0.copy(), chest="chest", feet=("foot",), controller=no_motors)


@pytest.mark.parametrize("side", SIDES)
def test_a_floating_body_gains_exactly_the_momentum_of_the_push(side):
    """Force times time is momentum. This also proves that each push comes from the side it says."""
    robot, push = block(gravity=0.0), Push(SIDES[side], 100.0)
    robot.start[2] = 3.0
    speeds = []
    simulate(robot, push, watch=lambda data: speeds.append(data.qvel[:3].copy()))
    away = -np.array([np.cos(np.radians(SIDES[side])), np.sin(np.radians(SIDES[side])), 0.0])
    assert speeds[-1] * (MASS + 0.001) == pytest.approx(100.0 * 0.1 * away, abs=1e-3)
    assert np.allclose(speeds[round(WAIT / 0.001) - 1], 0.0)


def test_the_limit_of_a_plain_block_matches_the_physics_textbook():
    """A steady push tips a block once push times height beats weight times half its width.

    The usual slightly soft floor lets the block lean and tip 4% early. On stiffer and stiffer floors
    the measured limit climbs to the textbook value, so this test uses a stiff one.
    """
    robot = block()
    robot.model.geom_solref[:, 0], robot.model.opt.timestep = 0.005, 0.0005
    push_height = robot.model.body("chest").pos[2] + robot.start[2]
    expected = (MASS + 0.001) * G * HALF_WIDTH / push_height
    measured = limit(lambda force: simulate(robot, Push(180, force, seconds=3.0)), step=1.0)
    assert measured == pytest.approx(expected, abs=1.5)


def test_a_toppled_block_counts_as_fallen_and_a_standing_one_does_not():
    robot = block()
    data = mujoco.MjData(robot.model)
    data.qpos[:] = robot.start
    mujoco.mj_forward(robot.model, data)
    assert not fallen(robot, data)
    data.qpos[2:7] = HALF_WIDTH, np.sqrt(0.5), 0, np.sqrt(0.5), 0
    mujoco.mj_forward(robot.model, data)
    assert fallen(robot, data)


def test_an_off_centre_push_also_turns_the_body():
    """Pushed from behind on its left half, a body turns to its right, which is a negative spin."""
    spins = []
    robot = block(gravity=0.0)
    robot.start[2] = 3.0
    simulate(robot, Push(180, 50.0, left=0.05), watch=lambda data: spins.append(data.qvel[5]))
    around_vertical = MASS * 2 * (2 * HALF_WIDTH) ** 2 / 12
    assert spins[-1] == pytest.approx(-50.0 * 0.1 * 0.05 / around_vertical, rel=0.01)


def test_a_simulation_that_blows_up_is_never_a_recovery(tmp_path, monkeypatch):
    """MuJoCo answers a blow-up by standing the robot back at its start, so it must not count."""
    monkeypatch.chdir(tmp_path)  # MuJoCo writes its warning to a log file in the current folder
    robot = block()

    def one_wild_moment(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        if 1.0 < data.time < 1.0015:
            data.qvel[0] = np.inf
        return np.zeros(model.nu)

    wild = Robot(robot.model, robot.start, robot.chest, robot.feet, one_wild_moment)
    assert simulate(robot, Push(0, 0.0))
    assert not simulate(wild, Push(0, 0.0))


@pytest.mark.parametrize(("breaks_at", "expected"), [(5, 0), (10, 0), (11, 10), (75, 70), (9999, 1000)])
def test_the_limit_is_the_last_force_before_the_first_failure(breaks_at, expected):
    assert limit(lambda force: force < breaks_at) == expected


def test_a_trial_keeps_its_angle_and_spot_while_the_force_grows():
    weak, strong = varied("left", 3, 10.0), varied("left", 3, 200.0)
    assert (weak.side, weak.left, weak.up) == (strong.side, strong.left, strong.up)
    assert varied("left", 2, 10.0).side != weak.side
    assert varied("left", 0, 10.0) == Push(SIDES["left"], 10.0)
