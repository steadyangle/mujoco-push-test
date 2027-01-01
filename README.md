# Push test for simulated robots

[![Tests](https://github.com/steadyangle/mujoco-push-test/actions/workflows/test.yml/badge.svg)](https://github.com/steadyangle/mujoco-push-test/actions/workflows/test.yml)

How hard can you push a robot before it falls? This pushes a simulated robot from eight sides, harder each time, and finds the strongest push it recovers from every time. It works with any [MuJoCo](https://mujoco.org) model and any controller.

<picture><source type="image/avif" srcset="media/same-push.avif"><img src="media/same-push.webp" alt="Two simulated Unitree G1 robots take the same push from behind. The one that holds its joints still falls on its face. The one with a balance controller hops forward and stays standing."></picture>

*The same 190 N push from behind, about 43 pounds of force for a tenth of a second. One simulation run each, at normal speed.*

## Results on the Unitree G1

The G1 is a real humanoid robot. I compared two ways of controlling it: holding every joint still, and a textbook balance controller (LQR).

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="media/limits-dark.png"><img src="media/limits-light.png" width="620" alt="The robot seen from above, with the strongest push it recovers from on each of eight sides, for both controllers. The same numbers are in the table below."></picture></p>

<details>
<summary>The same numbers in a table</summary>

| Push from | Joints held still | Balance controller |
|---|---|---|
| Front | 40 N | 50 N |
| Front left | 50 N | 70 N |
| Left | 140 N | 150 N |
| Back left | 60 N | 140 N |
| Back | 50 N | 190 N |
| Back right | 60 N | 160 N |
| Right | 140 N | 150 N |
| Front right | 50 N | 70 N |

Measured January 1, 2027 with MuJoCo 4.2.0. Every trial is in [results/g1.json](results/g1.json).

</details>

- **From behind, the controller takes almost four times the push.** It does it by hopping. At 190 N both feet leave the floor for about 0.17 seconds and it lands 15 cm further forward. Nothing in the controller plans that hop.
- **From the front it gains only 10 N.** The feet reach 12 cm in front of the ankle and only 5 cm behind it, so there is little to lean back on, and this controller cannot step.

## Run it

```bash
pip install -e ".[test]"
python g1.py     # measure both controllers, under a minute on a laptop
python draw.py   # draw the pictures on this page (needs avifenc for the AVIF clip)
pytest           # check the test itself
```

The robot model is about 10 MB and downloads once.

## Test your own robot

```python
from push_test import Robot, measure

robot = Robot(
    model,
    standing_pose,
    chest="torso",
    feet=("left_foot", "right_foot"),
    controller=my_controller,
)
if __name__ == "__main__":
    print(measure(robot))
```

`my_controller(model, data)` returns one value per motor.

## How the test works

- Each push lasts a tenth of a second and lands on the chest.
- It grows by 10 N at a time until the robot fails.
- Recovered means nothing but the feet touched the floor, and the robot was standing still again five seconds later.
- There are six trials per side. The first is straight on. The others change the angle by up to 10 degrees and the spot by up to 5 cm each way.
- The result for a side is its worst trial.

## How I know the test is right

- A floating body gains exactly force times time, from all eight sides.
- A plain block tips over at the push a physics textbook predicts, within 1.5 N of 72.4 N. My first version read 4% low. The cause was MuJoCo's slightly soft floor, and the gap closed as I made the floor stiffer.
- The same push always ends the same way.
- A simulation that blows up never counts as a recovery. MuJoCo quietly puts the robot back on its feet when that happens, which would look like one.

## What this does not show

- The controller reads the robot's exact position and speed from the simulator. A real robot has to estimate them.
- I picked the controller's settings by trying about 20 of them on the same kind of pushes. They are good settings, not the best possible.
- Six trials per side is a small number, and the limits move in steps of 10 N.
- It is one robot in one simulator. I have not compared it with real hardware.

## Files

| File | What it does |
|---|---|
| [push_test.py](push_test.py) | The test. Works with any robot. |
| [g1.py](g1.py) | The Unitree G1 and the two controllers. |
| [draw.py](draw.py) | The pictures. |
| [tests/](tests) | Checks against answers worked out by hand. |

## How I work

I set the goal and directed an AI coding agent, which wrote the code. Email me at [steadyangle@gmail.com](mailto:steadyangle@gmail.com).

## Credits

The G1 model is by Unitree, from Google DeepMind's [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), under the BSD 3-Clause license. It is downloaded, not included here. The controller follows the approach in DeepMind's public LQR tutorial. This project is not affiliated with either company. My code is under the MIT license.
