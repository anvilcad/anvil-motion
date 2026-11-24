"""Small rigid-transform helpers. Quaternions are [w, x, y, z] (MuJoCo's order)."""

from __future__ import annotations

import numpy as np
import mujoco


def quat_norm(q) -> np.ndarray:
    q = np.asarray(q, float)
    n = np.linalg.norm(q)
    if n == 0:
        raise ValueError("zero quaternion")
    return q / n


def quat_to_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, quat_norm(q))
    return m.reshape(3, 3)


def mat_to_quat(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, float).reshape(9))
    return q


def quat_mul(a, b) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def quat_conj(q) -> np.ndarray:
    q = np.asarray(q, float)
    return np.array([q[0], -q[1], -q[2], -q[3]])


def axis_angle_quat(axis, angle: float) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float) / np.linalg.norm(axis), float(angle))
    return q


def quat_err(q_target, q_cur) -> np.ndarray:
    """Rotation vector (world frame) taking q_cur to q_target."""
    dq = quat_mul(q_target, quat_conj(q_cur))
    if dq[0] < 0:
        dq = -dq
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, dq, 1.0)
    return v


class Pose:
    """World pose: x_world = R @ x_local + p."""

    def __init__(self, pos=(0, 0, 0), quat=(1, 0, 0, 0)):
        self.p = np.asarray(pos, float).reshape(3)
        self.q = quat_norm(quat)

    @property
    def R(self) -> np.ndarray:
        return quat_to_mat(self.q)

    def inv(self) -> "Pose":
        qi = quat_conj(self.q)
        return Pose(-quat_to_mat(qi) @ self.p, qi)

    def __mul__(self, o: "Pose") -> "Pose":
        return Pose(self.R @ o.p + self.p, quat_mul(self.q, o.q))

    def apply(self, x) -> np.ndarray:
        return self.R @ np.asarray(x, float) + self.p

    def rot(self, v) -> np.ndarray:
        return self.R @ np.asarray(v, float)

    def to_dict(self) -> dict:
        return {"pos": [float(v) for v in self.p], "quat": [float(v) for v in self.q]}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Pose":
        if not d:
            return cls()
        return cls(d.get("pos", (0, 0, 0)), d.get("quat", (1, 0, 0, 0)))


def frame_from_axis(origin, axis, ref=None) -> Pose:
    """A frame whose z axis is `axis`; x is `ref` projected off z, or any perpendicular."""
    z = np.asarray(axis, float)
    z = z / np.linalg.norm(z)
    if ref is not None:
        x = np.asarray(ref, float) - np.dot(ref, z) * z
    else:
        x = np.zeros(3)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, [1.0, 0, 0] if abs(z[0]) < 0.9 else [0, 1.0, 0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return Pose(origin, mat_to_quat(np.column_stack([x, y, z])))
