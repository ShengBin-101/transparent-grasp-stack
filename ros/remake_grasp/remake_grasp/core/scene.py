"""The scene in the depth (no ROS): the table's plane, and the occupied voxels the NUC planner keeps the arm out of.
"""
import math

import numpy as np


def table_plane(depth_mm, K, stride=8, iters=200, tol_m=0.008, z_min=0.15, z_max=1.5, seed=0):
    """The table, as the depth's dominant plane in the camera frame: (n, d, inlier fraction), with n the unit normal
    toward the camera so n.X + d is a point's height above it; None with too few points. RANSAC on every
    `stride`-th pixel, then a least-squares refit on the inliers."""
    z = np.asarray(depth_mm, np.float32)[::stride, ::stride] / 1000.0
    vv, uu = np.mgrid[0:z.shape[0], 0:z.shape[1]] * stride
    ok = np.isfinite(z) & (z > z_min) & (z < z_max)
    if ok.sum() < 100:
        return None
    z, uu, vv = z[ok], uu[ok], vv[ok]
    X, Y, Z = (uu - K[0, 2]) * z / K[0, 0], (vv - K[1, 2]) * z / K[1, 1], z
    pts = np.stack([X, Y, Z], axis=1).astype(float)
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    # Element-wise, not ndarray.dot: on the busy Orin each small BLAS call costs ~6 ms of thread start-up.
    for i in rng.integers(0, len(pts), size=(iters, 3)):
        a, b, c = pts[i]
        n = np.cross(b - a, c - a)
        norm = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
        if norm < 1e-9:
            continue
        n = n / norm
        inl = np.abs(X * n[0] + Y * n[1] + Z * n[2] - (n[0] * a[0] + n[1] * a[1] + n[2] * a[2])) < tol_m
        count = int(inl.sum())
        if count > best_n:
            best, best_n = inl, count
    if best is None:
        return None
    centre = pts[best].mean(axis=0)
    n = np.linalg.svd(pts[best] - centre, full_matrices=False)[2][2]
    d = -float(n.dot(centre))
    if d < 0:                          # the camera, at the origin, is on the positive side
        n, d = -n, -d
    return n, d, best_n / float(len(pts))

def scene_voxels(depth_mm, K, voxel_m=0.02, min_points=3, z_min=0.15, z_max=1.5, stride=2, max_voxels=8000):
    """Occupied voxels of the detector's depth, for the NUC's arm-vs-scene check: (Nx3 centres in m, camera frame,
    voxel size in m). A voxel needs `min_points` points; the size doubles until at most `max_voxels` remain."""
    z = np.asarray(depth_mm, np.float32)[::stride, ::stride] / 1000.0
    h, w = z.shape
    vv, uu = np.mgrid[0:h, 0:w]
    uu, vv = uu * stride, vv * stride
    ok = np.isfinite(z) & (z > z_min) & (z < z_max)
    z, uu, vv = z[ok], uu[ok], vv[ok]
    pts = np.stack([(uu - K[0, 2]) * z / K[0, 0], (vv - K[1, 2]) * z / K[1, 1], z], axis=1)
    while True:
        idx, counts = np.unique(np.floor(pts / voxel_m).astype(np.int64), axis=0, return_counts=True)
        idx = idx[counts >= min_points]
        if len(idx) <= max_voxels:
            return (idx + 0.5) * voxel_m, voxel_m
        voxel_m *= 2.0
