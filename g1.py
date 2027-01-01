"""The push test on the Unitree G1, a real humanoid: joints held still against a textbook balance controller.

Run `python g1.py` to measure both and write results/g1.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import mujoco_menagerie
import numpy as np
from scipy.linalg import solve_discrete_are

from push_test import Controller, Robot, measure

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
RESULTS = Path(__file__).parent / "results" / "g1.json"


class Hold:
    """Every motor holds its standing angle, whatever happens. The baseline to beat."""

    def __init__(self, pose: np.ndarray):
        self.pose = pose

    def __call__(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        return self.pose


class LQR:
    """A linear quadratic regulator around the standing pose.

    MuJoCo measures how each joint and motor changes the next moment. From that, the Riccati
    equation gives the motor changes that bring the robot back to standing for the least effort.
    """

    # What matters, in order: weight over the feet, the pose, a body that is not moving, small motor changes.
    BALANCE, POSE, SPEED, EFFORT = 100.0, 1.0, 1.0, 1.0

    def __init__(self, model: mujoco.MjModel, start: np.ndarray, pose: np.ndarray):
        self.start, self.pose = start, pose
        data = mujoco.MjData(model)
        data.qpos[:], data.ctrl[:] = start, pose
        mujoco.mj_forward(model, data)

        nv, nu = model.nv, model.nu
        a, b = np.zeros((2 * nv, 2 * nv)), np.zeros((2 * nv, nu))
        mujoco.mjd_transitionFD(model, data, 1e-6, True, a, b, None, None)

        mass_centre, feet = np.zeros((3, nv)), np.zeros((3, nv))
        mujoco.mj_jacSubtreeCom(model, data, mass_centre, 0)
        for name in FEET:
            foot = np.zeros((3, nv))
            mujoco.mj_jacBodyCom(model, data, foot, None, model.body(name).id)
            feet += foot / len(FEET)
        over_feet = (mass_centre - feet)[:2]

        cost = np.zeros((2 * nv, 2 * nv))
        cost[:nv, :nv] = self.BALANCE * over_feet.T @ over_feet + self.POSE * np.diag([0.0] * 3 + [1.0] * (nv - 3))
        cost[nv:, nv:] = self.SPEED * mass_centre[:2].T @ mass_centre[:2] + 1e-4 * np.eye(nv)
        effort = self.EFFORT * np.eye(nu)

        # Where the robot stands on the floor and which way it faces do not affect balance, and no motor
        # can correct them, so the equation has no answer until those three numbers are left out.
        keep = np.setdiff1d(np.arange(2 * nv), (0, 1, 5))
        a, b, cost = a[np.ix_(keep, keep)], b[keep], cost[np.ix_(keep, keep)]
        p = solve_discrete_are(a, b, cost, effort)
        self.gain = np.zeros((nu, 2 * nv))
        self.gain[:, keep] = np.linalg.solve(effort + b.T @ p @ b, b.T @ p @ a)

    def __call__(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        error = np.zeros(model.nv)
        mujoco.mj_differentiatePos(model, error, 1.0, self.start, data.qpos)
        return self.pose - self.gain @ np.concatenate([error, data.qvel])


def load(controller: str) -> Robot:
    """The G1 standing at rest with one of the two controllers, "hold" or "lqr"."""
    model = mujoco_menagerie.load("unitree_g1")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    pose = data.ctrl.copy()
    while data.time < 4.0:  # let it settle on its feet, so the test starts from a true rest
        mujoco.mj_step(model, data)
    start = data.qpos.copy()
    brain: Controller = Hold(pose) if controller == "hold" else LQR(model, start, pose)
    return Robot(model, start, chest="torso_link", feet=FEET, controller=brain)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=6, help="varied pushes per side (default 6)")
    trials = parser.parse_args().trials
    found = {name: measure(load(name), trials) for name in ("hold", "lqr")}
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({"robot": "Unitree G1", "mujoco": mujoco.__version__, "newtons": found}, indent=1))
    print(f"{'Push from':<14}{'Joints held':>12}{'LQR':>8}   (N, recovered in all {trials} trials)")
    for side in found["hold"]:
        print(f"{side:<14}{min(found['hold'][side]):>12.0f}{min(found['lqr'][side]):>8.0f}")


if __name__ == "__main__":
    main()
