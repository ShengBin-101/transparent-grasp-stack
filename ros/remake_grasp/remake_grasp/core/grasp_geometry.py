"""A detector's grasp as a gripper pose, and the most confident executable grasp (no ROS).

Gripper frame: z = approach, y = jaw closing axis. SBG's x = approach, y = jaw is re-ordered to it; a PEGG-Net
grasp is top-down along the optical axis.
"""
import math

import numpy as np


def rot_to_quat(R):
    """3x3 rotation -> (x, y, z, w), Shepperd's method."""
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return np.array([0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s])
    if R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return np.array([(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s])
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return np.array([(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s])

def gripper_frame(approach, jaw):
    """Rotation with z = approach and y = jaw (made orthogonal)."""
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(jaw, float)
    y = y - np.dot(y, z) * z
    if np.linalg.norm(y) < 1e-9:
        y = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x / np.linalg.norm(x), y, z], axis=1)

def from_peggnet(g):
    """PEGG-Net grasp -> (centre, R, width or None): top-down along the optical axis, jaws at the in-image angle."""
    a = float(g["angle_rad"])
    ap = g.get("aperture_m")
    return (np.array(g["center_m"], float), gripper_frame([0.0, 0.0, 1.0], [-math.cos(a), math.sin(a), 0.0]),
            None if ap is None else float(ap))

def from_sbg(g):
    """SBG grasp -> (fingertip centre, R, width); SBG's x = approach, y = jaw is re-ordered to z = approach."""
    R = np.array(g["rotation"], float)
    return np.array(g["tcp_m"], float), gripper_frame(R[:, 0], R[:, 1]), float(g["width_m"])

def confidence(g):
    """SBG's score, or PEGG-Net's quality."""
    return float(g.get("score", g.get("quality", 0.0)))

def best_index(grasps):
    """Index of the most confident executable grasp, or None."""
    usable = [i for i, g in enumerate(grasps) if g["executable"]]
    return max(usable, key=lambda i: confidence(grasps[i])) if usable else None
