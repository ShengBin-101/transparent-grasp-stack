"""Which objects are grasp targets, and which object a grasp lands on (no ROS).

Transparent objects come from a mask (the segmenter's or SAM 3's, an int label image, 0 = background); opaque
objects from the raw depth (depth_blobs: what stands on the table outside the known objects).
"""
from pathlib import Path

import numpy as np

from remake_grasp.core.scene import table_plane


def mask_labels(path):
    """A saved mask (NxHxW stack or HxW labels, SAM 3's or the segmenter's) as an int label image (1..N, 0 = none),
    or None if absent or empty."""
    if not Path(path).is_file():
        return None
    m = np.load(path)
    if m.ndim == 3:
        lab = np.zeros(m.shape[1:], np.int32)
        for k in range(m.shape[0]):
            lab[(m[k] > 0) & (lab == 0)] = k + 1
    else:
        lab = m.astype(np.int32)
    return lab if lab.any() else None

def _present(labels):
    """The nonzero labels in an int label image, ascending."""
    return [int(k) for k in np.nonzero(np.bincount(labels.ravel()))[0] if k]

def merge_objects(transparent, graspable, match=0.5):
    """One object per thing the transparency mask or SAM 3's grasp prompt found: (labels, {label: transparent?}),
    or None.

    `transparent` (the mask ReMake completed) and `graspable` (sam3_masks_all.npy) are label images or None. A
    graspable mask joins the transparent mask it overlaps most if the overlap covers `match` of the smaller one, else
    it is a new opaque object. Transparent masks are never merged with each other, keep their labels, come first and
    win where masks disagree; "transparent" means the object's depth is ReMake's."""
    if graspable is None or (transparent is not None and graspable.shape != transparent.shape):
        if transparent is None:
            return None
        return transparent, {k: True for k in _present(transparent)}
    t_ids = [] if transparent is None else _present(transparent)
    width = int(graspable.max()) + 1
    t_map = np.zeros((max(t_ids) + 1) if t_ids else 1, np.int32)
    kinds = {}
    for label, t in enumerate(t_ids, start=1):
        t_map[t], kinds[label] = label, True
    if t_ids:
        both = (transparent > 0) & (graspable > 0)
        inter = np.bincount(transparent[both].astype(np.int64) * width + graspable[both],
                            minlength=len(t_map) * width).reshape(len(t_map), width)
        t_area = np.bincount(transparent.ravel(), minlength=len(t_map))
    a_area = np.bincount(graspable.ravel(), minlength=width)
    a_map = np.zeros(width, np.int32)
    for a in (k for k in range(1, width) if a_area[k]):
        t = int(np.argmax(inter[:, a])) if t_ids else 0
        if t and inter[t, a] >= match * min(t_area[t], a_area[a]):
            a_map[a] = t_map[t]
        else:
            label = len(kinds) + 1
            a_map[a], kinds[label] = label, False
    labels = a_map[graspable]
    if t_ids:
        labels = np.where(transparent > 0, t_map[transparent], labels)
    return labels.astype(np.int32), kinds

def scene_objects(live_dir, graspable=True, transparent_name="sam3_masks.npy"):
    """The run's mask objects for targets=prompt/transparent: the transparency mask and, with `graspable`, SAM 3's
    grasp-prompt masks, merged by merge_objects."""
    live_dir = Path(live_dir)
    return merge_objects(mask_labels(live_dir / transparent_name),
                         mask_labels(live_dir / "sam3_masks_all.npy") if graspable else None)

def target_masks(live_dir, dilate_px, graspable=True, objects=None):
    """The target objects as one boolean image dilated by `dilate_px`, or None when there are none.
    `objects` is the node's _scene_objects result; without it, scene_objects is loaded (~75 ms at 1280x720)."""
    objects = scene_objects(live_dir, graspable) if objects is None else objects
    if not objects:
        return None
    m = (objects[0] > 0).astype(np.uint8)
    if dilate_px > 0:
        import cv2
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        m = cv2.dilate(m, k)
    return m.astype(bool)

def target_labels(live_dir, dilate_px, graspable=True, objects=None):
    """The target objects as an int label image (1..N, 0 = none), each grown by `dilate_px` into the background
    (a pixel near two objects goes to the nearer), or None when there are none. `objects` as for target_masks.
    Per-object labels, not one union mask, so the NUC applies its keep-out box and zero target margin to the grasped
    object only, not to its neighbours (a union let a finger come down on a nearby mug handle)."""
    objects = scene_objects(live_dir, graspable) if objects is None else objects
    if not objects:
        return None
    lab = objects[0]
    if dilate_px > 0:
        from scipy.ndimage import distance_transform_edt
        dist, (iy, ix) = distance_transform_edt(lab == 0, return_indices=True)
        grown = lab[iy, ix]
        lab = np.where(dist <= dilate_px, grown, 0).astype(np.int32)
    return lab

def depth_blobs(depth_mm, K, exclude, field=None, band_m=0.015, min_height_m=0.02, min_area_m2=9e-4,
                min_width_m=0.02, open_px=5, border_frac=0.4, edge_px=4, min_inliers=0.3, z_min=0.15,
                z_max=1.5):
    """Objects standing on the table outside `exclude` (the known objects, grown): (int labels 1..N or None,
    [info per blob], table info with a count of what each rule "rejected").

    Candidates are pixels more than `band_m` above table_plane, opened by `open_px` (speckle, flying pixels) and
    split into connected components. A component is an object if its footprint is at least `min_area_m2`, its
    90th-percentile height at least `min_height_m`, it is `min_width_m` across somewhere, at most `border_frac` of the
    ring around it lies in `exclude` (else it is a known object's edge), and it is not within `edge_px` of the image
    border or of the depth camera's `field` (depth_coverage.npy; a half-seen object). No table: no blobs."""
    import cv2
    plane = table_plane(depth_mm, K, z_min=z_min, z_max=z_max)
    if plane is None or plane[2] < min_inliers:
        return None, [], {"found": False, "inlier_frac": None if plane is None else round(plane[2], 3)}
    n, d, frac = plane
    z = np.asarray(depth_mm, np.float32) / 1000.0
    h, w = z.shape
    vv, uu = np.mgrid[0:h, 0:w]
    ok = np.isfinite(z) & (z > z_min) & (z < z_max)
    height = (n[0] * (uu - K[0, 2]) / K[0, 0] + n[1] * (vv - K[1, 2]) / K[1, 1] + n[2]) * z + d
    cand = (ok & (height > band_m) & ~exclude).astype(np.uint8)
    if open_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_px + 1, 2 * open_px + 1))
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k)
    edge = np.zeros((h, w), bool)
    if edge_px > 0:
        edge[:edge_px], edge[-edge_px:], edge[:, :edge_px], edge[:, -edge_px:] = True, True, True, True
    if field is not None and np.shape(field) == (h, w):
        edge |= ~np.asarray(field, bool)
    rejected = {"small": 0, "low": 0, "thin": 0, "hugs_object": 0, "at_edge": 0}
    count, comp, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    inside = cv2.distanceTransform(cand, cv2.DIST_L2, 5)  # px to the nearest non-candidate
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    labels, infos = np.zeros((h, w), np.int32), []
    # Skip components too small to reach min_area_m2 even at z_max (most of them are specks).
    min_px = min_area_m2 / (z_max / K[0, 0]) / (z_max / K[1, 1])
    for c in np.nonzero(stats[1:, cv2.CC_STAT_AREA] >= min_px)[0] + 1:
        x0, y0, bw, bh = (int(v) for v in stats[c, :4])
        x0, y0 = max(x0 - 4, 0), max(y0 - 4, 0)                # room for the ring
        win = (slice(y0, min(y0 + bh + 8, h)), slice(x0, min(x0 + bw + 8, w)))
        blob = comp[win] == c
        zb = z[win][blob]
        area = float(((zb / K[0, 0]) * (zb / K[1, 1])).sum())
        top = float(np.percentile(height[win][blob], 90))
        width = 2.0 * float(inside[win][blob].max()) * float(np.median(zb)) / K[0, 0]
        why = "small" if area < min_area_m2 else "low" if top < min_height_m else "thin" if width < min_width_m else None
        if why is None:
            ring = cv2.dilate(blob.astype(np.uint8), ring_k).astype(bool) & ~blob
            hug = float((ring & exclude[win]).sum()) / max(int(ring.sum()), 1)
            why = "hugs_object" if hug > border_frac else "at_edge" if (ring & edge[win]).any() else None
        if why is not None:
            rejected[why] += 1
            continue
        labels[win][blob] = len(infos) + 1
        infos.append({"area_cm2": round(area * 1e4, 1), "height_mm": round(top * 1000.0, 1),
                      "width_mm": round(width * 1000.0, 1), "pixels": int(blob.sum()), "hug": round(hug, 2)})
    table = {"found": True, "inlier_frac": round(frac, 3), "normal": [round(float(x), 4) for x in n],
             "distance_m": round(d, 4), "rejected": rejected}
    return (labels if infos else None), infos, table

def seg_objects(seg, depth_mm, K, min_area_m2=9e-4):
    """targets=depth's transparent objects: the segmenter's components `seg` (int labels or None) whose footprint
    at the frame's median depth (they read no depth of their own) is at least `min_area_m2` -> (labels 1..N or
    None, {label: True}, specks dropped). A speck as a target would let through a grasp on the table beside it; on
    the rig objects were 13-170 cm2 and specks under 6 cm2."""
    if seg is None:
        return None, {}, 0
    z = np.asarray(depth_mm, np.float32)
    ok = np.isfinite(z) & (z > 150.0)
    zm = float(np.median(z[ok])) / 1000.0 if ok.any() else 0.5
    area = np.bincount(seg.ravel(), minlength=int(seg.max()) + 1)
    present = [k for k in range(1, len(area)) if area[k]]
    keep = [k for k in present if area[k] * (zm / K[0, 0]) * (zm / K[1, 1]) >= min_area_m2]
    if not keep:
        return None, {}, len(present)
    lut = np.zeros(len(area), np.int32)
    lut[keep] = np.arange(1, len(keep) + 1)
    return lut[seg], {k: True for k in range(1, len(keep) + 1)}, len(present) - len(keep)

def add_blobs(objects, blobs, infos, source="sam3"):
    """`objects` (merge_objects' or seg_objects' result, or empty) plus the depth blobs as further opaque objects:
    (labels, kinds, sources), or () with neither. sources[label] is {"source": source}, or a blob's info with
    "source": "depth"."""
    if objects:
        labels, kinds = objects[0].copy(), dict(objects[1])
    elif blobs is not None:
        labels, kinds = np.zeros(blobs.shape, np.int32), {}
    else:
        return ()
    sources = {k: {"source": source} for k in kinds}
    if blobs is not None:
        base = max(kinds) if kinds else 0
        for i, info in enumerate(infos, start=1):
            labels[(blobs == i) & (labels == 0)] = base + i
            kinds[base + i] = False
            sources[base + i] = dict(info, source="depth")
    return labels, kinds, sources

def grasp_instance(points_cam, K, labels):
    """The object a grasp is on: the label most of `points_cam` (TCP first, then the
    contacts) project onto, ties to the TCP's; 0 when none lands on an object."""
    h, w = labels.shape
    hits = []
    for x, y, z in np.asarray(points_cam, float).reshape(-1, 3):
        if z <= 0:
            hits.append(0)
            continue
        u, v = int(round(K[0, 0] * x / z + K[0, 2])), int(round(K[1, 1] * y / z + K[1, 2]))
        hits.append(int(labels[v, u]) if 0 <= u < w and 0 <= v < h else 0)
    found = [k for k in hits if k]
    if not found:
        return 0
    counts = {k: found.count(k) for k in set(found)}
    top = max(counts.values())
    best = [k for k, n in counts.items() if n == top]
    return hits[0] if hits[0] in best else min(best)

def on_target(points_cam, K, mask):
    """Does any of `points_cam` (camera frame, Nx3) project onto `mask`?"""
    h, w = mask.shape
    for x, y, z in np.asarray(points_cam, float).reshape(-1, 3):
        if z <= 0:
            continue
        u, v = int(round(K[0, 0] * x / z + K[0, 2])), int(round(K[1, 1] * y / z + K[1, 2]))
        if 0 <= u < w and 0 <= v < h and mask[v, u]:
            return True
    return False
