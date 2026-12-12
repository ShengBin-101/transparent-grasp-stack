"""What the pipeline's stages exchange: every file in the live folder, and what each stage reads and writes.

The stages share nothing but files in the live folder (data/live/, archived per run in runs/). A replacement
stage works if it reads and writes the files below in the formats below. check_file() and check_live_dir() test
a file against its entry and say what is wrong.

Conventions
  H, W     the colour image's size (720 x 1280 on the rig). Every image-sized array has this shape.
  depth    millimetres along the colour camera's view (z, not range), float32, 0 = no reading.
  masks    integer labels (int32 or uint8): 0 = background, 1..N = one label per object.
  frames   3-D points and axes are in the colour camera's optical frame (x right, y down, z forward), metres.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class FileSpec:
    kind: str          # image | depth | labels | bool_map | intrinsics | grasps | json
    what: str          # what it holds, in one line
    written_by: str    # the stage (service name) that writes it


FILES = {
    # written by the capture (pipeline/orchestrator.py, /live_pipeline/capture)
    "rgb.png": FileSpec("image", "the colour image", "capture"),
    "depth_aligned_mm.npy": FileSpec("depth", "the sensor's depth, warped into the colour camera's view", "capture"),
    "depth_coverage.npy": FileSpec("bool_map", "True where the depth camera can see at all (a hole inside it is a "
                                   "sensor miss)", "capture"),
    "color_intrinsics.npy": FileSpec("intrinsics", "the colour camera's 3x3 K", "capture"),
    "capture_tool.json": FileSpec("json", "the arm's pose (fr3_EE in fr3_link0) at the capture, or why it is not "
                                  "known", "capture"),
    # transparency masks
    "seg_masks.npy": FileSpec("labels", "the prompt-free segmenter's transparent objects", "segment_trans"),
    "sam3_masks.npy": FileSpec("labels", "SAM 3's transparent objects (text prompt)", "segment_sam3"),
    "sam3_masks_all.npy": FileSpec("labels", "SAM 3's graspable objects (grasp prompt), PEGG-Net's input",
                                   "segment_sam3_all"),
    # depth completion
    "remake_depth_mm.npy": FileSpec("depth", "the repaired depth: the model's inside the mask, the sensor's "
                                    "elsewhere", "depth_remake"),
    # grasp detection
    "grasps_sbg.json": FileSpec("grasps", "SBG's grasps", "grasps_sbg"),
    "grasps_peggnet.json": FileSpec("json", "PEGG-Net's top-down grasps, one per object", "grasps_peggnet"),
    # grasp poses
    "grasp_poses.json": FileSpec("json", "every grasp as a gripper pose, with why it is or is not executable",
                                 "grasp_poses"),
    "target_objects.npy": FileSpec("labels", "the target objects grasp_poses used, transparent and opaque",
                                   "grasp_poses"),
    # every stage
    "run_config.json": FileSpec("json", "each stage's settings and timing (pipeline/common.record_stage)", "every stage"),
}
# Also written, for people only (no stage reads them): the *.png overlays, remake_depth_net_mm.npy (ReMake's raw
# output), grasps_sbg.npy (SBG's raw array), sam3_meta.json.

# The fields of one grasp in grasps_sbg.json's "grasps" list that the next stage (grasp_poses) reads.
GRASP_REQUIRED = {
    "tcp_m": "[3] the fingertip centre, metres, camera optical frame",
    "rotation": "[3][3], camera optical frame: column 0 = approach, column 1 = jaw closing axis (only these two are "
                "used, made orthogonal by core/grasp_geometry.gripper_frame)",
    "width_m": "the object's width between the fingers, metres",
}
GRASP_OPTIONAL = {
    "score": "confidence, higher is better (ranks the grasps; default 0)",
    "accepted": "false if the detector itself rejects the grasp (default true)",
    "reject_reasons": "list of reasons when accepted is false",
    "width_saturated": "true if the width hit the gripper's limit (default false)",
    "rank": "the detector's own rank",
}

# Each stage: the files it reads and writes. "|" = one of, chosen by a setting; a file a setting does not
# use (no mask under RAW, no targets with TARGETS=none) is not read.
STAGES = {
    "capture": ([], ["rgb.png", "depth_aligned_mm.npy", "depth_coverage.npy", "color_intrinsics.npy",
                     "capture_tool.json"]),
    "segment_trans": (["rgb.png"], ["seg_masks.npy"]),
    "segment_sam3": (["rgb.png"], ["sam3_masks.npy"]),
    "segment_sam3_all": (["rgb.png"], ["sam3_masks_all.npy"]),
    "depth_remake": (["rgb.png", "depth_aligned_mm.npy", "depth_coverage.npy", "color_intrinsics.npy",
                      "seg_masks.npy|sam3_masks.npy"], ["remake_depth_mm.npy"]),
    "grasps_sbg": (["remake_depth_mm.npy|depth_aligned_mm.npy", "color_intrinsics.npy"], ["grasps_sbg.json"]),
    "grasps_peggnet": (["remake_depth_mm.npy", "depth_aligned_mm.npy", "sam3_masks_all.npy", "color_intrinsics.npy"],
                       ["grasps_peggnet.json"]),
    "grasp_poses": (["grasps_sbg.json|grasps_peggnet.json", "seg_masks.npy|sam3_masks_all.npy",
                     "seg_masks.npy|sam3_masks.npy", "remake_depth_mm.npy|depth_aligned_mm.npy", "depth_aligned_mm.npy",
                     "depth_coverage.npy", "color_intrinsics.npy"], ["grasp_poses.json", "target_objects.npy"]),
    "pointcloud": (["rgb.png", "depth_aligned_mm.npy", "remake_depth_mm.npy|depth_aligned_mm.npy",
                    "seg_masks.npy|sam3_masks.npy", "color_intrinsics.npy"], []),
}


def check_file(name, value, frame_hw=None):
    """Problems with `value` (an array, or parsed JSON for .json files) as the file `name`; [] if it fits.
    frame_hw: the colour image's (H, W), to check image-sized arrays against."""
    spec = FILES.get(name)
    if spec is None:
        return [f"{name}: not a pipeline file (pipeline/interfaces.py FILES)"]
    k, out = spec.kind, []

    def shape_ok(a, want):
        if a.shape != want:
            out.append(f"{name}: expected shape {want}, got {a.shape}")

    if k in ("image", "depth", "labels", "bool_map", "intrinsics"):
        a = np.asarray(value)
        if k == "image":
            if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
                out.append(f"{name}: expected an 8-bit 3-channel image, got {a.dtype} {a.shape}")
            if frame_hw and a.ndim >= 2:
                shape_ok(a[..., 0] if a.ndim == 3 else a, tuple(frame_hw))
        elif k == "depth":
            if a.dtype != np.float32:
                out.append(f"{name}: expected float32 millimetres, got {a.dtype}")
            if frame_hw:
                shape_ok(a, tuple(frame_hw))
            if a.size and np.issubdtype(a.dtype, np.number):
                if np.any(a < 0) or not np.all(np.isfinite(a)):
                    out.append(f"{name}: expected finite values >= 0 (0 = no reading)")
                elif a.max() and a.max() < 20:
                    out.append(f"{name}: largest value {a.max():.3g} looks like metres, expected millimetres")
        elif k == "labels":
            if a.dtype not in (np.int32, np.uint8):
                out.append(f"{name}: expected int32 or uint8 labels (0 = background, 1..N = objects), got {a.dtype}")
            if frame_hw:
                shape_ok(a, tuple(frame_hw))
            if a.size and np.issubdtype(a.dtype, np.integer) and a.min() < 0:
                out.append(f"{name}: expected labels >= 0")
        elif k == "bool_map":
            if a.dtype != bool:
                out.append(f"{name}: expected a bool map, got {a.dtype}")
            if frame_hw:
                shape_ok(a, tuple(frame_hw))
        elif k == "intrinsics":
            if a.shape != (3, 3) or not np.issubdtype(a.dtype, np.floating):
                out.append(f"{name}: expected a float 3x3 K, got {a.dtype} {a.shape}")
    elif k == "grasps":
        grasps = value.get("grasps") if isinstance(value, dict) else None
        if not isinstance(grasps, list):
            return [f'{name}: expected {{"grasps": [...]}}']
        for i, g in enumerate(grasps):
            missing = [f for f in GRASP_REQUIRED if f not in g]
            if missing:
                out.append(f"{name}: grasp {i} lacks {', '.join(missing)} (pipeline/interfaces.py GRASP_REQUIRED)")
                continue
            if np.asarray(g["tcp_m"], float).shape != (3,):
                out.append(f"{name}: grasp {i}: tcp_m must be [x, y, z] in metres")
            r = np.asarray(g["rotation"], float)
            if r.shape != (3, 3) or not np.all(np.isfinite(r)):
                out.append(f"{name}: grasp {i}: rotation must be a finite 3x3")
            elif min(np.linalg.norm(r[:, 0]), np.linalg.norm(r[:, 1])) < 1e-6 or \
                    np.linalg.norm(np.cross(r[:, 0], r[:, 1])) < 1e-6 * np.linalg.norm(r[:, 0]) * np.linalg.norm(r[:, 1]):
                out.append(f"{name}: grasp {i}: rotation's columns 0 (approach) and 1 (jaw) must be non-zero and "
                           f"not parallel")
            if g["width_m"] is not None and not 0 <= float(g["width_m"]) < 1:
                out.append(f"{name}: grasp {i}: width_m {g['width_m']} is not a width in metres")
    elif k == "json" and not isinstance(value, (dict, list)):
        out.append(f"{name}: expected a JSON object")
    return out


def load(path):
    """A pipeline file as check_file() takes it: an array, a colour image or parsed JSON."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    import cv2
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


def png_header(path):
    """(H, W, bit depth, colour type) from a PNG's header, without decoding the image. Colour type 2 = RGB."""
    with open(path, "rb") as f:
        head = f.read(26)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    return int.from_bytes(head[20:24], "big"), int.from_bytes(head[16:20], "big"), head[24], head[25]


def check_live_dir(live_dir, names=None):
    """Problems with the pipeline files present in a live or run folder (all of FILES, or `names`).
    The colour image is checked from its PNG header, so a check costs about one array load per file."""
    live_dir = Path(live_dir)
    rgb = live_dir / "rgb.png"
    header = png_header(rgb) if rgb.exists() else None
    frame_hw = header[:2] if header else None
    out = []
    for name in names or FILES:
        p = live_dir / name
        if not p.exists():
            continue
        if name == "rgb.png":
            if header is None or header[2:] != (8, 2):
                out.append("rgb.png: expected an 8-bit 3-channel PNG")
            continue
        out += check_file(name, load(p), frame_hw)
    return out
