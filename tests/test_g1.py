"""Checks the Unitree G1 example. Downloads the robot model once, about 10 MB."""

import json

import pytest

import g1
from push_test import SIDES, Push, simulate


@pytest.fixture(scope="module", params=["hold", "lqr"])
def robot(request):
    return g1.load(request.param)


def test_it_stands_when_nobody_pushes(robot):
    assert simulate(robot, Push(0, 0.0))


def test_the_same_push_always_ends_the_same_way(robot):
    ends = [[], []]
    for end in ends:
        simulate(robot, Push(180, 60.0), watch=lambda data, end=end: end.append(data.qpos.copy()))
    assert (ends[0][-1] == ends[1][-1]).all()


def test_the_controller_recovers_from_a_push_that_topples_the_stiff_robot():
    push = Push(SIDES["back"], 150.0)
    assert not simulate(g1.load("hold"), push)
    assert simulate(g1.load("lqr"), push)


def test_published_limits_hold_and_ten_newtons_more_does_not():
    """Repeats the unvaried push at the saved limit and one step above it, on the two strongest sides."""
    saved = json.loads(g1.RESULTS.read_text())["newtons"]["lqr"]
    robot = g1.load("lqr")
    for side in ("back", "left"):
        assert simulate(robot, Push(SIDES[side], saved[side][0]))
        assert not simulate(robot, Push(SIDES[side], saved[side][0] + 10))


def test_the_controller_hops_when_pushed_hard_from_behind():
    """The README says so: both feet leave the floor for a moment at 190 N, and never at 70 N."""
    robot = g1.load("lqr")

    def seconds_in_the_air(force: float) -> float:
        in_the_air = []
        simulate(robot, Push(SIDES["back"], force), watch=lambda data: in_the_air.append(data.ncon == 0))
        return sum(in_the_air) * robot.model.opt.timestep

    assert 0.1 < seconds_in_the_air(190.0) < 0.3
    assert seconds_in_the_air(70.0) == 0.0
