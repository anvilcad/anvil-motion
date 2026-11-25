"""Hand-built instances for engine-free example specs: what the engine would report
(mass properties, faces, a collision mesh) for boxes, spheres, and a pin on a part.
"""
import math

import numpy as np

STEEL, ALU, ABS = 7850.0, 2700.0, 1050.0


def _box_inertia(m, a, b, c):
    return (m / 12 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])).tolist()


def box(id, size, pos=(0, 0, 0), centre=(0, 0, 0), mass=None, rho=ABS, grounded=False, collide=True, friction=0.5):  # friction None: from data
    """A box of `size`, its centre at `centre` in the instance frame, the instance at `pos`."""
    a, b, c = size
    m = mass if mass is not None else rho * a * b * c
    cx, cy, cz = centre
    h = np.array(size) / 2
    faces = []
    for ax in range(3):
        for sgn in (-1, 1):
            n = [0.0, 0.0, 0.0]
            n[ax] = float(sgn)
            o = list(centre)
            o[ax] += sgn * h[ax]
            u = [0.0, 0.0, 0.0]
            u[(ax + 1) % 3] = 1.0
            hu, hv = h[(ax + 1) % 3], h[(ax + 2) % 3]
            faces.append({"ref": f"{'xyz'[ax]}{'-+'[sgn > 0]}", "type": "plane", "origin": o, "normal": n, "u": u,
                          "extent": [[-hu, hu], [-hv, hv]]})
    inst = {"id": id, "pose": {"pos": list(pos), "quat": [1, 0, 0, 0]}, "mass": m, "com": list(centre),
            "inertia": _box_inertia(m, a, b, c), "grounded": grounded, "faces": faces, "friction": friction}
    if collide:
        inst["collision"] = {"vertices": [[cx + sx * h[0], cy + sy * h[1], cz + sz * h[2]]
                                          for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]}
    return inst


def sphere(id, r, pos, mass=None, rho=STEEL, friction=0.5):
    m = mass if mass is not None else rho * 4 / 3 * math.pi * r ** 3
    # icosphere-ish point cloud; MuJoCo takes the hull
    pts = []
    n = 12
    for i in range(n + 1):
        th = math.pi * i / n
        for j in range(2 * n):
            ph = math.pi * j / n
            pts.append([r * math.sin(th) * math.cos(ph), r * math.sin(th) * math.sin(ph), r * math.cos(th)])
    I = 2 / 5 * m * r * r
    return {"id": id, "pose": {"pos": list(pos), "quat": [1, 0, 0, 0]}, "mass": m, "com": [0, 0, 0],
            "inertia": [[I, 0, 0], [0, I, 0], [0, 0, I]], "faces": [{"ref": "s", "type": "sphere", "centre": [0, 0, 0],
                                                                   "radius": r, "inner": False}],
            "collision": {"vertices": pts}, "friction": friction}


def bore_y(r, y0, y1, ref="bore", origin=(0, 0, 0)):
    return {"ref": ref, "type": "cylinder", "origin": list(origin), "axis": [0, 1, 0], "radius": r,
            "axial_range": [y0, y1], "inner": True}


def pin_y(r, y0, y1, ref="pin", origin=(0, 0, 0)):
    return {"ref": ref, "type": "cylinder", "origin": list(origin), "axis": [0, 1, 0], "radius": r,
            "axial_range": [y0, y1], "inner": False}


def stop_y(y, normal_sign, half=0.01, ref="stop", origin=(0, 0, 0)):
    """A flat shoulder at height y along the pin axis, normal +-y, as an axial stop."""
    return {"ref": ref, "type": "plane", "origin": [origin[0], y, origin[2]], "normal": [0, normal_sign, 0],
            "u": [1, 0, 0], "extent": [[-half, half], [-half, half]]}
