"""Push a simulated robot from eight sides and find the strongest push it recovers from every time.

It works with any MuJoCo model. You bring the model, the names of its chest and feet, and a
controller: a function that takes (model, data) and returns one value per motor.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import mujoco
import numpy as np

Controller = Callable[[mujoco.MjModel, mujoco.MjData], np.ndarray]

# Where the push comes from, in degrees, seen from above: 0 is the robot's front, 90 is its left.
SIDES = {
    "front": 0,
    "front left": 45,
    "left": 90,
    "back left": 135,
    "back": 180,
    "back right": 225,
    "right": 270,
    "front right": 315,
}

WAIT = 0.5  # seconds of quiet standing before the push
RECOVER = 5.0  # seconds the robot has to be standing still again after the push
STILL = 0.1  # fastest any joint may still move at the end, in rad/s (m/s for the body itself)
CHECK_EVERY = 10  # simulation steps between two looks at what touches the floor
BLOW_UPS = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)


@dataclass(frozen=True)
class Robot:
    model: mujoco.MjModel
    start: np.ndarray  # the standing pose, as qpos
    chest: str  # the body that gets pushed
    feet: tuple[str, ...]  # the only bodies allowed to touch the floor
    controller: Controller


@dataclass(frozen=True)
class Push:
    side: float  # degrees, see SIDES
    force: float  # newtons
    left: float = 0.0  # metres from the middle of the chest
    up: float = 0.0
    seconds: float = 0.1

    def vector(self) -> np.ndarray:
        """The force on the robot. A push from the front sends it backward."""
        angle = np.radians(self.side)
        return -self.force * np.array([np.cos(angle), np.sin(angle), 0.0])


def fallen(robot: Robot, data: mujoco.MjData) -> bool:
    """True when anything but a foot touches the floor. The floor belongs to body 0, the world."""
    bodies = robot.model.geom_bodyid[data.contact.geom]
    on_floor = bodies[(bodies == 0).any(axis=1)].max(axis=1)
    feet = [robot.model.body(name).id for name in robot.feet]
    return not np.isin(on_floor, feet).all()


def blown_up(data: mujoco.MjData) -> bool:
    """True when the numbers ran away. MuJoCo then puts the robot back at its start, which looks like a recovery."""
    return any(data.warning[kind].number for kind in BLOW_UPS)


def simulate(robot: Robot, push: Push, watch: Callable[[mujoco.MjData], None] | None = None) -> bool:
    """Run one push from start to finish. True when the robot never fell and is standing still again."""
    model, data = robot.model, mujoco.MjData(robot.model)
    data.qpos[:] = robot.start
    mujoco.mj_forward(model, data)
    chest = model.body(robot.chest).id
    force = push.vector()
    steps = round((WAIT + push.seconds + RECOVER) / model.opt.timestep)
    first = round(WAIT / model.opt.timestep)
    last = first + round(push.seconds / model.opt.timestep)
    for step in range(steps):
        data.ctrl[:] = robot.controller(model, data)
        data.xfrc_applied[chest] = 0.0
        if first <= step < last:
            # xfrc_applied acts at the body's centre of mass, so a push off-centre also needs its twist.
            arm = np.array([0.0, push.left, push.up])
            data.xfrc_applied[chest] = np.concatenate([force, np.cross(arm, force)])
        mujoco.mj_step(model, data)
        if watch:
            watch(data)
        elif step % CHECK_EVERY == 0 and fallen(robot, data):
            return False
    return not blown_up(data) and not fallen(robot, data) and float(np.abs(data.qvel).max()) < STILL


def varied(side: str, trial: int, force: float) -> Push:
    """The same push with its angle and its spot on the chest changed a little. Trial 0 is unchanged."""
    if trial == 0:
        return Push(SIDES[side], force)
    random = np.random.default_rng([SIDES[side], trial])
    return Push(
        side=SIDES[side] + random.uniform(-10, 10),
        force=force,
        left=random.uniform(-0.05, 0.05),
        up=random.uniform(-0.05, 0.05),
    )


def limit(recovers: Callable[[float], bool], step: float = 10.0, most: float = 1000.0) -> float:
    """Grow a push step by step until the first failure. Returns the last force that was fine."""
    force = 0.0
    while force + step <= most and recovers(force + step):
        force += step
    return force


def _one_limit(job: tuple[Robot, str, int]) -> float:
    robot, side, trial = job
    return limit(lambda force: simulate(robot, varied(side, trial, force)))


def measure(robot: Robot, trials: int = 6, workers: int | None = None) -> dict[str, list[float]]:
    """The limit in newtons for every side and trial. The fair number for a side is its smallest."""
    jobs = [(robot, side, trial) for side in SIDES for trial in range(trials)]
    with ProcessPoolExecutor(workers) as pool:
        limits = list(pool.map(_one_limit, jobs))
    return {side: limits[i * trials : (i + 1) * trials] for i, side in enumerate(SIDES)}
