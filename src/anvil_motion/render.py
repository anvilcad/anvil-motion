"""Render a recorded run to frames and video (trial2: videos were the top deliverable, with no way to
make them from anvil; the trial wrote its own kinematics and pyrender script).

Input: a run directory (records.py): poses.bin and shapes.bin, the parts' meshes as the run saw them.
Output: an mp4 through ffmpeg and/or a PNG sequence.

How: a render-only MuJoCo scene, one mocap body per part carrying its full mesh (MuJoCo draws a
mesh as given; only collision uses hulls), a floor, and two lights. For each output frame, every
part takes the recorded pose nearest that time.

GL: EGL on the GPU, or Mesa's llvmpipe (software, also through EGL) when a game is running
(process names, as manager-18's rule says) or the GPU is not usable. Measured 2026-11-26 on
archserver at 1280x720, one box: GPU first frame 0.5 s; llvmpipe 1.0 s, then 42 ms per frame.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PALETTE = [(0.36, 0.55, 0.85), (0.90, 0.55, 0.25), (0.45, 0.75, 0.45), (0.85, 0.35, 0.40),
           (0.60, 0.50, 0.80), (0.55, 0.70, 0.75), (0.85, 0.75, 0.35), (0.65, 0.65, 0.65)]
GAME_NAMES = ("steam", "steamwebhelper", "gamescope", "wine", "wineserver", "wine64", "proton")
MESA_EGL = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"


def gaming() -> bool:
    try:
        out = subprocess.run(["ps", "-eo", "comm="], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return any(line.strip().lower().startswith(GAME_NAMES) for line in out.splitlines())


def choose_gl(mode: str = "auto") -> str:
    """Sets the environment for MuJoCo's EGL backend before mujoco is imported; returns 'gpu' or 'cpu'."""
    os.environ["MUJOCO_GL"] = "egl"
    cpu = mode == "cpu" or (mode == "auto" and (gaming() or not shutil.which("nvidia-smi")))
    if cpu and Path(MESA_EGL).exists():
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = MESA_EGL
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
        return "cpu"
    return "gpu"


def _scene_xml(shapes: list[dict], size: tuple[int, int], floor_z: float | None, span: float) -> str:
    assets, bodies = [], []
    for k, s in enumerate(shapes):
        col = list(s.get("color") or [])
        if col:  # a colour given is opaque unless it carries its own alpha (trial2: a coloured leg came out translucent)
            r, g, b = col[:3]
            alpha = col[3] if len(col) > 3 else 1.0
        else:  # uncoloured scenery reads as scenery
            r, g, b = (0.72, 0.70, 0.66) if s.get("context") else PALETTE[k % len(PALETTE)]
            alpha = 0.55 if s.get("context") else 1.0
        assets.append(f'<mesh name="m{k}" vertex="{" ".join(f"{x:.6g}" for x in s["vertices"].ravel())}" '
                      f'face="{" ".join(str(int(i)) for i in s["triangles"].ravel())}"/>')
        assets.append(f'<material name="c{k}" rgba="{r} {g} {b} {alpha}" specular="0.3" shininess="0.4"/>')
        bodies.append(f'<body name="b{k}" mocap="true"><geom type="mesh" mesh="m{k}" material="c{k}" '
                      f'contype="0" conaffinity="0"/></body>')
    w, h = size
    tex = max(span * 0.1, 1e-3)
    return f"""<mujoco>
  <visual><global offwidth="{w}" offheight="{h}"/><quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.30 0.30 0.32" diffuse="0.32 0.32 0.32" specular="0.06 0.06 0.06"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.92 0.92 0.92" rgb2="0.84 0.84 0.84" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="{1 / tex:.4g} {1 / tex:.4g}" texuniform="true"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.97 0.97 0.98" rgb2="0.80 0.84 0.90" width="64" height="64"/>
    {''.join(assets)}
  </asset>
  <worldbody>
    <!-- key (shadows), fill from the opposite side, rim from behind: a three-point setup -->
    <light pos="{1.5 * span} {-1.2 * span} {(floor_z or 0) + 3 * span}" dir="-1.5 1.2 -3" diffuse="0.50 0.48 0.45" specular="0.25 0.25 0.25" castshadow="true"/>
    <light pos="{-1.5 * span} {-0.5 * span} {(floor_z or 0) + 1.5 * span}" dir="1.5 0.5 -1.5" diffuse="0.30 0.32 0.36" specular="0 0 0" castshadow="false"/>
    <light pos="{-0.3 * span} {2 * span} {(floor_z or 0) + 2 * span}" dir="0.3 -2 -1.2" diffuse="0.22 0.22 0.22" specular="0.2 0.2 0.2" castshadow="false"/>
    {'' if floor_z is None else f'<geom type="plane" pos="0 0 {floor_z}" size="{4 * span} {4 * span} 0.01" material="floor" contype="0" conaffinity="0"/>'}
    {''.join(bodies)}
  </worldbody>
</mujoco>"""


def _camera(lo, hi, spec: str | None):
    """lookat, distance, azimuth, elevation from the swept bounding box and an optional
    "iso" | "front" | "side" | "top" | "az=..,el=..,dist=.." (deg, deg, m)."""
    centre = (lo + hi) / 2
    radius = max(float(np.linalg.norm(hi - lo)) / 2, 1e-3)
    az, el, dist = 135.0, -25.0, radius / np.tan(np.radians(45 / 2)) * 1.15
    presets = {"iso": (135, -25), "front": (90, -5), "side": (0, -5), "top": (90, -89)}
    if spec in presets:
        az, el = presets[spec]
    elif spec:
        for part in spec.split(","):
            k, _, v = part.partition("=")
            if k.strip() in ("az", "azimuth"):
                az = float(v)
            elif k.strip() in ("el", "elevation"):
                el = float(v)
            elif k.strip() in ("dist", "distance"):
                dist = float(v)
    return centre, dist, az, el


def _lowest_z(order: list[dict], P, T) -> float:
    """The lowest point any part reaches over EVERY recorded frame (hull vertices, all frames): a floor
    at a sampled minimum once let a swinging pack pass through it."""
    from scipy.spatial import ConvexHull, QhullError
    from .spatial import quat_to_mat
    lo = np.inf
    for j, s in enumerate(order):
        v = s["vertices"]
        try:
            v = v[ConvexHull(v).vertices]
        except (QhullError, ValueError):
            pass
        pos, q = P[:, 7 * j:7 * j + 3].astype(float), P[:, 7 * j + 3:7 * j + 7].astype(float)
        w, x, y, z = q.T
        # world z of each vertex: the third row of each frame's rotation matrix, plus the position
        r20, r21, r22 = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
        zs = np.outer(r20, v[:, 0]) + np.outer(r21, v[:, 1]) + np.outer(r22, v[:, 2]) + pos[:, 2:3]
        lo = min(lo, float(zs.min()))
    return lo


def _font(px: int, bold: bool = False):
    from PIL import ImageFont
    try:
        path = subprocess.run(["fc-match", "-f", "%{file}", "sans:bold" if bold else "sans"], capture_output=True,
                              text=True, timeout=5).stdout.strip()
        if path:
            return ImageFont.truetype(path, px)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ImageFont.load_default(size=px)  # no fontconfig: Pillow's own font


class Captions:
    """Text over each frame: a title (top centre), the time and named series values (top left)."""

    def __init__(self, size, title: str | None, show_time: bool, series: dict[str, dict], speed: float):
        self.w, self.h = size
        self.title, self.show_time, self.series, self.speed = title, show_time, series, speed
        self.f_title = _font(max(12, self.h // 22), bold=True)
        self.f_text = _font(max(10, self.h // 30))

    def active(self) -> bool:
        return bool(self.title or self.show_time or self.series)

    def draw(self, px: np.ndarray, t: float) -> np.ndarray:
        from PIL import Image, ImageDraw
        img = Image.fromarray(px).convert("RGBA")
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(over)
        pad = max(6, self.h // 60)
        if self.title:
            box = dr.textbbox((0, 0), self.title, font=self.f_title)
            tw, th = box[2] - box[0], box[3] - box[1]
            x0 = (self.w - tw) // 2
            dr.rounded_rectangle([x0 - pad, pad, x0 + tw + pad, 2 * pad + th + pad // 2], radius=pad,
                                 fill=(255, 255, 255, 190))
            dr.text((x0, pad + pad // 2 - box[1]), self.title, font=self.f_title, fill=(20, 24, 32, 255))
        lines = []
        if self.show_time:
            lines.append(f"t = {t:.3f} s" + (f"   ({self.speed:g}x)" if self.speed != 1 else ""))
        for name, sr in self.series.items():
            ts, vs = sr["t"], sr["v"]
            k = max(0, min(int(np.searchsorted(ts, t, side="right")) - 1, len(vs) - 1))
            lines.append(f"{name} = {vs[k]:.4g} {sr.get('unit', '')}".rstrip())
        if lines:
            y = pad + (3 * pad + self.f_title.size if self.title else 0)
            boxes = [dr.textbbox((0, 0), ln, font=self.f_text) for ln in lines]
            lh = max(b[3] - b[1] for b in boxes) + pad // 2
            wmax = max(b[2] - b[0] for b in boxes)
            dr.rounded_rectangle([pad, y, 3 * pad + wmax, y + pad + lh * len(lines)], radius=pad, fill=(255, 255, 255, 170))
            for i, ln in enumerate(lines):
                dr.text((2 * pad, y + pad // 2 + i * lh - boxes[i][1]), ln, font=self.f_text, fill=(20, 24, 32, 255))
        return np.asarray(Image.alpha_composite(img, over).convert("RGB"))


def render_run(run_dir: Path, mp4: Path | None = None, frames_dir: Path | None = None, fps: float = 30.0,
               size: tuple[int, int] = (1280, 720), camera: str | None = None, speed: float = 1.0,
               gl: str = "auto", progress=None, floor: str = "auto", title: str | None = None,
               show_time: bool = False, show: list[str] | None = None) -> dict:
    from .records import read_poses, read_shapes
    used = choose_gl(gl)
    import mujoco
    run_dir = Path(run_dir)
    insts, P, T = read_poses(run_dir)
    shapes = read_shapes(run_dir)
    if not len(T):
        raise ValueError(f"{run_dir}: the run recorded no poses")
    by_id = {s["id"]: s for s in shapes}
    missing = [i for i in insts if i not in by_id]
    keep = [j for j, i in enumerate(insts) if i in by_id]
    if not keep:
        raise ValueError(f"{run_dir}: no part has a recorded shape (no collision mesh in the spec)")
    # parts without a mesh (a hand-written spec may give only faces) are left out, and the result says so
    P = np.concatenate([P[:, 7 * j:7 * j + 7] for j in keep], axis=1)
    insts = [insts[j] for j in keep]
    order = [by_id[i] for i in insts]
    # where the motion goes: every part's vertices at a few recorded poses
    from .spatial import quat_to_mat
    pts = []
    for k in np.unique(np.linspace(0, len(T) - 1, 12).astype(int)):
        for j, s in enumerate(order):
            pos, q = P[k, 7 * j:7 * j + 3], P[k, 7 * j + 3:7 * j + 7]
            v = s["vertices"]
            pts.append(v[:: max(1, len(v) // 200)] @ quat_to_mat(q).T + pos)
    allp = np.concatenate(pts)
    lo, hi = allp.min(0), allp.max(0)
    span = float(np.linalg.norm(hi - lo)) or 0.1
    if floor in (None, "auto"):
        floor_z = _lowest_z(order, P, T) - 1e-4
    elif floor == "none":
        floor_z = None
    else:
        try:
            floor_z = float(floor)
        except ValueError as e:
            raise ValueError(f"floor is auto, none or a height in m, not {floor!r}") from e
    m = mujoco.MjModel.from_xml_string(_scene_xml(order, size, floor_z, span))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, size[1], size[0])
    cam = mujoco.MjvCamera()
    centre, cam.distance, cam.azimuth, cam.elevation = _camera(lo, hi, camera)
    cam.lookat[:] = centre
    t_end = float(T[-1])
    n = max(1, int(round(t_end / speed * fps)) + 1)
    sinks = []
    if mp4:
        mp4.parent.mkdir(parents=True, exist_ok=True)
        sinks.append(subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                       "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264",
                                       "-pix_fmt", "yuv420p", "-crf", "20", str(mp4)], stdin=subprocess.PIPE))
    if frames_dir:
        frames_dir.mkdir(parents=True, exist_ok=True)
        sinks.append(subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                       "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:g}", "-i", "-",
                                       str(frames_dir / "frame_%05d.png")], stdin=subprocess.PIPE))
    if not sinks:
        raise ValueError("render: give --mp4 FILE and/or --out DIR")
    cap_series = {}
    if show:
        from .records import read_result
        res = read_result(run_dir) or {}
        have = res.get("series") or {}
        unknown = [n for n in show if n not in have]
        if unknown:
            raise ValueError(f"--show: no series {', '.join(unknown)} in this run; it has {', '.join(have) or 'none'}")
        cap_series = {n: have[n] for n in show}
    caps = Captions(size, title, show_time, cap_series, speed)
    t0 = time.perf_counter()
    last = 0.0
    for f in range(n):
        t = min(t_end, f / fps * speed)
        k = min(int(np.searchsorted(T, t, side="right")) - 1, len(T) - 1)
        k = max(k, 0)
        for j in range(len(order)):
            d.mocap_pos[j] = P[k, 7 * j:7 * j + 3]
            d.mocap_quat[j] = P[k, 7 * j + 3:7 * j + 7]
        mujoco.mj_kinematics(m, d)
        r.update_scene(d, camera=cam)
        px = r.render()
        if caps.active():
            px = caps.draw(px, t)
        for s in sinks:
            s.stdin.write(px.tobytes())
        if progress and time.perf_counter() - last > 1.0:
            last = time.perf_counter()
            progress(f + 1, n)
    for s in sinks:
        s.stdin.close()
        if s.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the frames")
    r.close()
    wall = time.perf_counter() - t0
    return {"frames": n, "fps": fps, "size": list(size), "seconds_of_video": n / fps, "speed": speed, "gl": used,
            "wall_s": round(wall, 2), "ms_per_frame": round(1e3 * wall / n, 1),
            "mp4": str(mp4) if mp4 else None, "frames_dir": str(frames_dir) if frames_dir else None,
            "floor_z": floor_z, "not_drawn": missing,
            "camera": {"lookat": [round(float(x), 4) for x in centre], "distance": round(float(cam.distance), 4),
                       "azimuth": cam.azimuth, "elevation": cam.elevation}}


def main_cli(a) -> int:
    def prog(i, n):
        print(f"\r  frame {i}/{n} ({100 * i / n:.0f} %)", end="", file=sys.stderr, flush=True)
    try:
        out = render_run(Path(a.run), Path(a.mp4) if a.mp4 else None, Path(a.out) if a.out else None, a.fps,
                         tuple(int(x) for x in a.size.lower().split("x")), a.camera, a.speed, a.gl, prog, a.floor,
                         a.title, a.time, [x.strip() for x in a.show.split(",")] if a.show else None)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"\nrender: {e}", file=sys.stderr)
        return 1
    print("\r" + " " * 40 + "\r", end="", file=sys.stderr)
    print(json.dumps(out) if a.json else
          f"rendered {out['frames']} frames ({out['seconds_of_video']:.1f} s of video at {out['fps']:g} fps, speed "
          f"{out['speed']:g}x) on the {out['gl']} in {out['wall_s']} s" +
          (f"; {out['mp4']}" if out["mp4"] else "") + (f"; frames in {out['frames_dir']}" if out["frames_dir"] else ""))
    return 0
