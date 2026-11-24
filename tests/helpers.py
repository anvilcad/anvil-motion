"""Assembly specs for tests: boxes and rods with analytic mass properties."""
import numpy as np


def box(id, pos, size, mass, grounded=False, quat=(1, 0, 0, 0), collide=False):
    a, b, c = size
    I = mass / 12 * np.diag([b*b + c*c, a*a + c*c, a*a + b*b])
    inst = {"id": id, "pose": {"pos": list(pos), "quat": list(quat)}, "mass": mass, "com": [0, 0, 0],
            "inertia": I.tolist(), "grounded": grounded}
    if collide:
        h = np.array(size) / 2
        inst["collision"] = {"vertices": [[sx*h[0], sy*h[1], sz*h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]}
    return inst


def rod_x(id, x0, x1, z=0.0, y=0.0, mass=0.1, w=0.01, **kw):
    """A slender box from (x0, y, z) to (x1, y, z) along world x (centred)."""
    L = abs(x1 - x0)
    return box(id, ((x0 + x1) / 2, y, z), (L, w, w), mass, **kw)


def hinge(id, a, b, pos, axis_quat=(0.7071067811865476, -0.7071067811865476, 0, 0), **kw):
    """Default frame rotates z onto world +y (hinge about y: motion in the x-z plane)."""
    return {"id": id, "type": "hinge", "a": a, "b": b, "frame": {"pos": list(pos), "quat": list(axis_quat)}, **kw}
