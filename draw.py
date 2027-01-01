"""Draws the pictures in the README: the same push on both controllers, and the limits from every side.

Run `python draw.py` after `python g1.py`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mujoco
import mujoco_menagerie
import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont

import g1
from push_test import SIDES, WAIT, Push, Robot, simulate

MEDIA = Path(__file__).parent / "media"
FONTS = ["Avenir Next", "Helvetica Neue", "Arial", "DejaVu Sans"]  # the first one this computer has
NAMES = {"hold": "Joints held still", "lqr": "Balance controller"}
COLOURS = {"light": {"hold": "#f47230", "lqr": "#257de0"}, "dark": {"hold": "#e76624", "lqr": "#338ced"}}
INKS = {"light": ("#ffffff", "#191919", "#666666", "#dcdcdc"), "dark": ("#0d1117", "#efefef", "#9c9c9c", "#353b43")}

PANEL = (800, 720)
FPS = 30
BACKDROP = (0.23, 0.29, 0.36)
ARROW = "#f47230"


def studio() -> mujoco.MjModel:
    """The same robot in a plain studio. Used for drawing only; the test itself runs on the original scene."""
    spec = mujoco_menagerie.get("unitree_g1").spec("g1")
    for light in spec.lights:
        spec.delete(light)
    spec.visual.headlight.ambient = (0.22, 0.23, 0.25)
    spec.visual.headlight.diffuse = (0.16, 0.16, 0.17)
    spec.visual.headlight.specular = (0.1, 0.1, 0.1)
    spec.visual.quality.shadowsize, spec.visual.quality.offsamples = 8192, 8
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 2 * PANEL[0], 2 * PANEL[1]
    spec.visual.rgba.haze = (*BACKDROP, 1)
    spec.visual.map.haze = 0.55
    sky = spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, width=64, height=64)
    sky.builtin, sky.rgb1, sky.rgb2 = mujoco.mjtBuiltin.mjBUILTIN_FLAT, BACKDROP, BACKDROP
    world = spec.worldbody
    spec.add_material(name="matt", rgba=(0.24, 0.29, 0.345, 1), specular=0, shininess=0, reflectance=0)
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05), material="matt")
    down = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    world.add_light(type=down, pos=(-1, -3, 5), dir=(0.35, 0.75, -1.2), diffuse=(0.75, 0.73, 0.70), castshadow=True)
    world.add_light(type=down, pos=(3, 3, 3), dir=(-0.8, -0.7, -0.5), diffuse=(0.30, 0.36, 0.45), castshadow=False)
    return spec.compile()


def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(findfont(FontProperties(family=FONTS, weight=weight)), size)


def frames_of(robot: Robot, push: Push, seconds: float, before: float = 0.3) -> np.ndarray:
    """The pose of the robot at every picture, straight from the simulation."""
    poses: list[np.ndarray] = []
    simulate(robot, push, watch=lambda data: poses.append(data.qpos.copy()))
    times = WAIT - before + np.arange(round((before + seconds) * FPS)) / FPS
    return np.array(poses)[np.round(times / robot.model.opt.timestep).astype(int)]


def on_picture(camera: mujoco.MjvGLCamera, point: np.ndarray, size: tuple[int, int]) -> tuple[float, float]:
    """Where a point in the world lands on the picture, in pixels."""
    away, zoom = point - camera.pos, size[1] / 2 * camera.frustum_near / camera.frustum_top
    depth = away @ camera.forward
    right = np.cross(camera.forward, camera.up)
    return size[0] / 2 + zoom * (away @ right) / depth, size[1] / 2 - zoom * (away @ camera.up) / depth


def panel(draw: mujoco.Renderer, model: mujoco.MjModel, pose: np.ndarray, arrow: float) -> Image.Image:
    """One robot from its right side, with the push drawn on its back while `arrow` is above zero."""
    data = mujoco.MjData(model)
    data.qpos[:] = pose
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = (0.42, 0, 0.76), 2.6, 78, -6
    draw.update_scene(data, camera)
    draw.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = 1
    draw.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    picture = Image.fromarray(draw.render())
    if arrow > 0:
        x, y = on_picture(draw.scene.camera[0], data.xipos[model.body("torso_link").id] - (0.10, 0, 0), picture.size)
        shape = [(0, 0), (-44, -34), (-44, -15), (-190, -15), (-190, 15), (-44, 15), (-44, 34)]
        solid = Image.new("RGB", picture.size, ARROW)
        mask = Image.new("L", picture.size)
        ImageDraw.Draw(mask).polygon([(x + dx, y + dy) for dx, dy in shape], fill=round(255 * arrow))
        picture = Image.composite(solid, picture, mask)
    return picture.resize(PANEL, Image.Resampling.LANCZOS)


def clip(force: float = 190.0, seconds: float = 3.2, before: float = 0.3) -> None:
    """Both controllers take the same push from behind, side by side."""
    model, push = studio(), Push(SIDES["back"], force)
    runs = [frames_of(g1.load(name), push, seconds, before) for name in NAMES]
    pictures = []
    with mujoco.Renderer(model, 2 * PANEL[1], 2 * PANEL[0]) as draw:
        for i, poses in enumerate(zip(*runs, strict=True)):
            since = i / FPS - before
            arrow = float(np.clip(1 - (since - 0.25) / 0.25, 0, 1)) if since >= -1e-9 else 0.0
            picture = Image.new("RGB", (2 * PANEL[0], PANEL[1]))
            for side, (pose, title) in enumerate(zip(poses, NAMES.values(), strict=True)):
                picture.paste(panel(draw, model, pose, arrow), (side * PANEL[0], 0))
                ImageDraw.Draw(picture).text((side * PANEL[0] + 44, 36), title, "white", font(44, "demibold"))
            ImageDraw.Draw(picture).text((44, 92), f"{force:.0f} N push from behind", "#c9d3de", font(30))
            pictures.append(picture)
    lengths = [1000 // FPS] * (len(pictures) - 1) + [1000]
    out = MEDIA / "same-push.webp"
    pictures[0].save(out, save_all=True, append_images=pictures[1:], duration=lengths, loop=0, quality=86, method=6)
    print(out, len(pictures), "pictures", out.stat().st_size, "bytes")
    if shutil.which("avifenc"):
        smooth(pictures, out.with_suffix(".avif"))


def smooth(pictures: list[Image.Image], out: Path) -> None:
    """The same clip as AVIF. Safari slows down on a long WebP, but not on AVIF with a full picture every 10."""
    with tempfile.TemporaryDirectory() as folder:
        files = [f"{folder}/{i:04}.png" for i in range(len(pictures))]
        for file, picture in zip(files, pictures, strict=True):
            picture.save(file, compress_level=1)
        settings = ["-s", "5", "-q", "75", "-y", "420", "--timescale", str(FPS), "--keyframe", "10"]
        order = ["--duration", "1", *files[:-1], "--duration", str(FPS), files[-1], str(out)]
        subprocess.run(["avifenc", *settings, *order], check=True, capture_output=True)
    print(out, len(pictures), "pictures", out.stat().st_size, "bytes")


def chart(mode: str) -> None:
    """Every side as a line out from the robot: how hard a push it takes with each controller."""
    paper, ink, quiet, grid = INKS[mode]
    limits = {
        name: [min(v) for v in sides.values()] for name, sides in json.loads(g1.RESULTS.read_text())["newtons"].items()
    }
    matplotlib.rcParams["font.family"] = FONTS
    figure, axes = plt.subplots(figsize=(8, 8), dpi=200, subplot_kw={"projection": "polar"}, facecolor=paper)
    axes.set(theta_zero_location="N", ylim=(0, 272), facecolor=paper, xticks=[], yticks=[])
    axes.spines["polar"].set_visible(False)
    around = np.linspace(0, 2 * np.pi, 200)
    for newtons in (50, 100, 150, 200):
        axes.plot(around, np.full(200, newtons), color=grid, lw=1, zorder=1)
        axes.text(
            np.radians(22.5),
            newtons,
            f"{newtons} N" if newtons == 200 else str(newtons),
            color=quiet,
            size=11,
            ha="center",
            va="center",
            bbox={"fc": paper, "ec": "none", "pad": 1.5},
        )
    for (side, degrees), hold, lqr in zip(SIDES.items(), limits["hold"], limits["lqr"], strict=True):
        angle = np.radians(degrees)
        axes.plot(
            [angle, angle], [hold, lqr], color=COLOURS[mode]["lqr"], lw=5, alpha=0.35, solid_capstyle="butt", zorder=2
        )
        for name, value in (("hold", hold), ("lqr", lqr)):
            axes.plot(angle, value, "o", ms=14, color=COLOURS[mode][name], mec=paper, mew=2, zorder=3)
        axes.text(
            angle,
            240,
            f"{side.capitalize()}\n{hold:.0f} to {lqr:.0f} N",
            color=ink,
            size=13,
            ha="center",
            va="center",
            linespacing=1.1,
        )
    axes.text(0, 0, "robot", color=quiet, size=12, ha="center", va="center")
    for name, x in (("hold", 0.24), ("lqr", 0.56)):
        figure.text(x, 0.025, "●", color=COLOURS[mode][name], size=15, va="center")
        figure.text(x + 0.03, 0.025, NAMES[name], color=ink, size=13, va="center")
    figure.subplots_adjust(0.02, 0.06, 0.98, 1.0)
    figure.savefig(MEDIA / f"limits-{mode}.png", facecolor=paper)
    plt.close(figure)


if __name__ == "__main__":
    MEDIA.mkdir(exist_ok=True)
    for look in INKS:
        chart(look)
    clip()
