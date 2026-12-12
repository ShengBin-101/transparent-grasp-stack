"""Turn SBG grasps into gripper poses, keep those on a target object, and build the scene for the NUC planner.

Service /live_pipeline/grasp_poses reads grasps_sbg.json (or grasps_peggnet.json), writes grasp_poses.json and
publishes, latched: grasp_poses (every executable grasp), grasp_pose_camera, grasp_pregrasp_best, grasp_width_camera
and grasp_best (the best grasp, camera frame; empty frame, -1 or "null" = none), grasp_candidates (every executable
grasp plus scene voxels, for the NUC planner) and grasp_pose_markers.

Gripper frame: z = approach, y = jaw closing axis. Widths are object widths (no clearance). A grasp is not
executable if its width is unknown, saturated or over max_aperture, it approaches from the side the camera did not
see, or (require_target) it is not on a target. Targets (`targets`): depth (default and the trials' rule, no
prompt: the segmenter's transparent objects plus whatever stands on the table in the raw depth), prompt (SAM 3's
grasp-prompt objects, PEGG-Net's input), transparent (the transparency mask's objects only, the rule before the
trials) or none (no target filter and no object labels: every grasp counts, as in a plain RGB-D pipeline;
pipeline:=raw).
"""
import json
import time
from pathlib import Path

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import Point, PoseArray, PoseStamped, Quaternion
from rclpy.node import Node
from std_msgs.msg import Float64, String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray

from remake_grasp.core.align import quat_to_rot
from remake_grasp.pipeline.common import CAMERA_FRAME, LIVE_DIR, declare, latched_qos, record_stage, run_node, stamp
from remake_grasp.core.grasp_geometry import best_index, confidence, from_peggnet, from_sbg, gripper_frame, rot_to_quat  # noqa: F401
from remake_grasp.core.scene import scene_voxels, table_plane  # noqa: F401
from remake_grasp.core.targets import (_present, add_blobs, depth_blobs, grasp_instance, mask_labels, merge_objects,  # noqa: F401
                                       on_target, scene_objects, seg_objects, target_labels, target_masks)


class GraspPoseNode(Node):
    """The /live_pipeline/grasp_poses service: grasps -> poses, target check, best grasp, planner scene."""

    def __init__(self):
        super().__init__("grasp_pose_node")
        p = declare(self, live_dir=str(LIVE_DIR), source="auto", base_frame=CAMERA_FRAME,
                    camera_frame=CAMERA_FRAME, approach_offset_mm=100.0, max_aperture_mm=70.0,
                    min_approach_z=0.0, scene_voxel_mm=10.0, tf_timeout=1.0,
                    require_target=True, target_dilate_px=15, target_voxel_px=20, targets="depth",
                    target_mask="seg_masks.npy", seg_min_area_cm2=9.0, graspable_targets=True,
                    transparent_mask="sam3_masks.npy", blob_depth="depth_aligned_mm.npy", depth_completed=True,
                    blob_min_height_mm=20.0, blob_min_area_cm2=9.0, blob_min_width_mm=12.0, blob_exclude_px=25)
        self.live_dir = Path(p["live_dir"])
        self.source, self.base_frame, self.camera_frame = p["source"], p["base_frame"], p["camera_frame"]
        self.approach_offset_m = p["approach_offset_mm"] / 1000.0
        self.max_aperture_m = p["max_aperture_mm"] / 1000.0
        self.min_approach_z = p["min_approach_z"]
        # 10 mm: the NUC checks the table as a plane, so the voxels are objects only and a coarser grid overstates them.
        self.scene_voxel_m = p["scene_voxel_mm"] / 1000.0
        self.tf_timeout = p["tf_timeout"]
        # SBG grasps the whole scene; a pick is for a target, so off-target grasps are not executable.
        self.require_target = bool(p["require_target"])
        # depth | prompt | transparent | none (module docstring). depth never reads ReMake's output, so every depth
        # model under test gets the same targets.
        self.targets = str(p["targets"])
        if self.targets not in ("depth", "prompt", "transparent", "none"):
            raise ValueError(f"targets={self.targets!r}; use depth, prompt, transparent or none")
        self.target_mask = str(p["target_mask"])
        # False under remake:=none (raw depth): nothing was completed, so every remade_frac is 0.
        self.depth_completed = bool(p["depth_completed"])
        self.seg_min_area_m2 = float(p["seg_min_area_cm2"]) / 1e4
        self.last_seg = None
        # targets=prompt: SAM 3's grasp-prompt masks (sam3_masks_all.npy) add the opaque objects.
        self.graspable_targets = bool(p["graspable_targets"])
        # The mask ReMake completed (sam3_masks.npy or seg_masks.npy), so "transparent" means "depth is ReMake's".
        self.transparent_mask = str(p["transparent_mask"])
        # Raw sensor depth, so the blobs do not change with the depth model under test.
        self.blob_depth = str(p["blob_depth"])
        self.blob_min_height_m = float(p["blob_min_height_mm"]) / 1000.0
        self.blob_min_area_m2 = float(p["blob_min_area_cm2"]) / 1e4
        # 12 mm (depth_blobs' own default is 20): the trials' tape roll is ~18 mm across its wall, and at
        # 20 it could never be a target.
        self.blob_min_width_m = float(p["blob_min_width_mm"]) / 1000.0
        self.blob_exclude_px = int(p["blob_exclude_px"])
        self.last_table = None
        self.target_dilate_px = int(p["target_dilate_px"])
        # Voxels within this of a target are marked for the NUC's target_margin; 20 px covers the ~12 px a transparent
        # rim's mask stops short of ReMake's completed edge.
        self.target_voxel_px = int(p["target_voxel_px"])
        self._tf_waited = False
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        q = latched_qos()
        self.pose_pub = self.create_publisher(PoseArray, "/live_pipeline/grasp_poses", q)
        self.best_pub = self.create_publisher(PoseStamped, "/live_pipeline/grasp_pose_camera", q)
        self.width_pub = self.create_publisher(Float64, "/live_pipeline/grasp_width_camera", q)
        self.pregrasp_pub = self.create_publisher(PoseStamped, "/live_pipeline/grasp_pregrasp_best", q)
        self.best_json_pub = self.create_publisher(String, "/live_pipeline/grasp_best", q)
        self.candidates_pub = self.create_publisher(String, "/live_pipeline/grasp_candidates", q)
        self.marker_pub = self.create_publisher(MarkerArray, "/live_pipeline/grasp_pose_markers", q)
        self.create_service(Trigger, "/live_pipeline/grasp_poses", self._handle)

    # ------------------------------------------------------------ inputs

    def _load(self):
        """The detector grasps (peggnet, sbg); with source=auto and both present, only the newer file's."""
        peg_path, sbg_path = self.live_dir / "grasps_peggnet.json", self.live_dir / "grasps_sbg.json"
        peg = json.loads(peg_path.read_text())["grasps"] if peg_path.exists() else []
        sbg = json.loads(sbg_path.read_text())["grasps"] if sbg_path.exists() else []
        if peg and sbg and self.source == "auto":
            if sbg_path.stat().st_mtime >= peg_path.stat().st_mtime:
                peg = []
            else:
                sbg = []
        return peg, sbg

    def _lookup(self):
        """(R, t) camera -> base, or None. Waits once at start-up, then never blocks."""
        if not self.base_frame or self.base_frame == self.camera_frame:
            return None
        wait = 0.0 if self._tf_waited else self.tf_timeout
        self._tf_waited = True
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.camera_frame, rclpy.time.Time(),
                                                 timeout=rclpy.duration.Duration(seconds=wait))
        except Exception:  # noqa: BLE001
            self.get_logger().warning(f"no {self.camera_frame} -> {self.base_frame} transform; "
                                      f"poses stay in the camera frame", once=True)
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return quat_to_rot(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z])

    def _depth_name(self):
        """The depth file the detector used (its JSON's depth_source), or None."""
        names = ("grasps_peggnet.json",) if self.source == "peggnet" else ("grasps_sbg.json", "grasps_peggnet.json")
        return next((json.loads((self.live_dir / n).read_text()).get("depth_source")
                     for n in names if (self.live_dir / n).exists()), None)

    def _scene_objects(self):
        """This run's target objects: (labels, kinds, sources), or () when there are none.
        depth: the segmenter's transparent objects plus the depth blobs outside its mask. prompt: SAM 3's objects
        (scene_objects). transparent: the transparency mask's.
        none: no objects, so no grasp is off target and the planner's scene is unlabelled."""
        self.last_table = self.last_seg = None
        if self.targets == "none":
            return ()
        if self.targets == "depth":
            return self._depth_targets()
        objects = scene_objects(self.live_dir, self.graspable_targets and self.targets == "prompt",
                                self.transparent_mask)
        return add_blobs(objects, None, [])

    def _depth_targets(self):
        """targets=depth: seg_objects of target_mask plus the depth blobs outside those objects (grown by
        blob_exclude_px). Each object gets remade_frac, its share inside the mask ReMake completed.

        Only the segmenter's objects (>= seg_min_area) are cut out of the blob region, not the specks it drops: specks
        on an opaque object (the trials' tape roll) sliced it into pieces under min_area, so whether it was a
        target changed from frame to frame."""
        path = self.live_dir / self.target_mask
        if not path.exists():
            raise RuntimeError(f"targets=depth needs {self.target_mask} (segment_trans in the chain, "
                               f"seg_node running)")
        seg = mask_labels(path)
        depth = np.load(self.live_dir / self.blob_depth)
        K = np.load(self.live_dir / "color_intrinsics.npy")
        labels, kinds, specks = seg_objects(seg, depth, K, self.seg_min_area_m2)
        self.last_seg = {"mask": self.target_mask, "objects": len(kinds), "specks_dropped": specks}
        out = self._with_blobs(None if labels is None else (labels, kinds), None if labels is None else labels > 0,
                               depth, source="seg")
        remade = mask_labels(self.live_dir / self.transparent_mask) if self.depth_completed else None
        if out and out[1]:
            n = max(out[1]) + 1
            area = np.bincount(out[0].ravel(), minlength=n)
            hit = (np.zeros(n, np.int64) if remade is None
                   else np.bincount(out[0][remade > 0].ravel(), minlength=n))
            for k in out[1]:
                out[2][k]["remade_frac"] = round(float(hit[k]) / max(int(area[k]), 1), 3)
        return out

    def _with_blobs(self, objects, mask, depth, source="sam3"):
        """`objects` plus the depth blobs of `depth` outside `mask` (bool, or None) grown by
        blob_exclude_px: add_blobs' result. The table fit goes to self.last_table."""
        import cv2
        K = np.load(self.live_dir / "color_intrinsics.npy")
        exclude = np.zeros(depth.shape, np.uint8) if mask is None else mask.astype(np.uint8)
        if self.blob_exclude_px > 0 and exclude.any():
            px = self.blob_exclude_px
            exclude = cv2.dilate(exclude, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)))
        field = self.live_dir / "depth_coverage.npy"
        field = np.load(field) if field.exists() else None
        blobs, infos, self.last_table = depth_blobs(depth, K, exclude.astype(bool), field,
                                                    min_height_m=self.blob_min_height_m,
                                                    min_area_m2=self.blob_min_area_m2,
                                                    min_width_m=self.blob_min_width_m)
        return add_blobs(objects, blobs, infos, source)

    def _build(self, objects=None):
        """Every detector grasp as a grasp_poses.json entry -> (entries, frame, xform). Each has its grasp and
        pregrasp pose (base frame if TF has it), width, the object it is on, and why it is not executable."""
        peg, sbg = self._load()
        xform = self._lookup()
        frame = self.base_frame if xform else self.camera_frame
        entries = []
        if self.source == "sbg" or (self.source == "auto" and sbg):
            for g in sbg:
                ok = bool(g.get("accepted", True))
                entries.append((None, "sbg", g, ok, "sbg" if ok else "+".join(g.get("reject_reasons") or ["reject"])))
        else:
            for g in peg:
                rec = g.get("recommendation", "peggnet")
                # source=peggnet trusts the quality gate; auto demands recommendation == peggnet.
                ok = bool(g.get("accepted", True)) if self.source == "peggnet" else rec == "peggnet"
                entries.append((g["label"], "peggnet", g, ok, rec))

        if objects is None:
            objects = self._scene_objects()
        mask = target_masks(self.live_dir, self.target_dilate_px, objects=objects) if self.require_target else None
        if mask is None and self.require_target and self.targets == "depth":
            # targets=depth found nothing: nothing is a target (not "no filter", as for a run without masks)
            mask = np.zeros(np.load(self.live_dir / self.blob_depth, mmap_mode="r").shape, bool)
        labels = target_labels(self.live_dir, self.target_dilate_px, objects=objects)
        kinds = objects[1] if objects else {}
        K = np.load(self.live_dir / "color_intrinsics.npy") if (mask is not None or labels is not None) else None
        out = []
        for label, use, g, ok, rec in entries:
            c, R, width = from_sbg(g) if use == "sbg" else from_peggnet(g)
            approach_z = float(R[2, 2])            # in the camera frame, before any transform
            targeted, instance = None, None
            half = 0.5 * (width or 0.0)
            probe = [c, c + half * R[:, 1], c - half * R[:, 1]]
            if mask is not None:
                targeted = on_target(probe, K, mask)
            if labels is not None:
                instance = grasp_instance(probe, K, labels)
            if xform is not None:
                c, R = xform[0] @ c + xform[1], xform[0] @ R
            saturated = bool(g.get("width_saturated", False))
            usual = rec in (None, "peggnet", "sbg")
            if width is None:
                ok, rec = False, "aperture_unknown" if usual else rec
            elif width > self.max_aperture_m or saturated:
                ok, rec = False, ("width_saturated" if saturated else "infeasible_gripper") if usual else rec
            if approach_z < self.min_approach_z:
                ok = False
                rec = "approach_from_unseen_side" if rec in (None, "peggnet", "sbg") else rec
            if targeted is False:
                ok = False
                rec = "not_on_target" if rec in (None, "peggnet", "sbg") else rec
            q = rot_to_quat(R)
            pre = c - R[:, 2] * self.approach_offset_m
            e = {"label": None if label is None else int(label), "source": use, "recommendation": rec,
                 "executable": bool(ok), "frame_id": frame, "transformed": xform is not None,
                 "width_m": None if width is None else float(width), "width_saturated": saturated,
                 "grasp_pose": {"position": c.tolist(), "orientation_xyzw": q.tolist()},
                 "pregrasp_pose": {"position": pre.tolist(), "orientation_xyzw": q.tolist()},
                 "approach_axis": R[:, 2].tolist(), "approach_camera_z": approach_z,
                 "jaw_axis": R[:, 1].tolist(), "on_target": targeted, "instance": instance,
                 "transparent": kinds.get(instance) if instance else None}
            if use == "sbg":
                e["score"], e["rank"] = float(g.get("score", 0.0)), g.get("rank")
            else:
                e["quality"] = float(g.get("quality", 0.0))
            out.append(e)
        return out, frame, xform

    def _objects(self, objects):
        """The run's objects for grasp_poses.json, and their merged labels saved beside it
        (target_objects.npy, undilated) so a replay labels the scene exactly as this run did."""
        if not objects:
            return []
        labels, kinds = objects[0], objects[1]
        sources = objects[2] if len(objects) > 2 else {}
        np.save(self.live_dir / "target_objects.npy", labels.astype(np.uint8 if labels.max() < 256 else np.int32))
        area = np.bincount(labels.ravel(), minlength=max(kinds) + 1)
        return [{"instance": k, "transparent": kinds[k], "pixels": int(area[k]),
                 **{key: v for key, v in sources.get(k, {"source": "sam3"}).items() if key != "pixels"}}
                for k in sorted(kinds)]

    def _obstacles(self, frame, xform, objects=None):
        """Scene voxels of the detector's depth in the candidates' frame, each marked with the target object it lies
        on (labels grown by target_voxel_px); None on any problem."""
        if not self.scene_voxel_m:
            return None
        try:
            src = self._depth_name()
            if not src:
                return None
            K = np.load(self.live_dir / "color_intrinsics.npy")
            pts, voxel = scene_voxels(np.load(self.live_dir / src), K, self.scene_voxel_m)
            labels = (target_labels(self.live_dir, self.target_voxel_px, self.graspable_targets, objects)
                      if self.target_voxel_px > 0 else None)
            flags = inst = None
            if labels is not None:
                z = pts[:, 2]
                u = np.round(K[0, 0] * pts[:, 0] / z + K[0, 2]).astype(int)
                v = np.round(K[1, 1] * pts[:, 1] / z + K[1, 2]).astype(int)
                ok = (z > 0) & (u >= 0) & (u < labels.shape[1]) & (v >= 0) & (v < labels.shape[0])
                inst = np.zeros(len(pts), np.int32)
                inst[ok] = labels[v[ok], u[ok]]
                flags = inst > 0
            if xform is not None:
                pts = pts @ np.asarray(xform[0]).T + xform[1]
            return {"frame_id": frame, "voxel_m": float(voxel), "depth_source": src,
                    "points": np.round(pts, 4).tolist(),
                    # "instance" for a NUC that splits the scene per candidate, "target" for one that does not
                    **({} if flags is None else {"target": flags.astype(int).tolist(),
                                                 "instance": inst.tolist(),
                                                 "target_px": self.target_voxel_px})}
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f"no scene for the planner: {exc}")
            return None

    # ------------------------------------------------------------ outputs

    def _pose_msg(self, pose_dict, frame, stamp_msg):
        msg = PoseStamped()
        msg.header.frame_id, msg.header.stamp = frame, stamp_msg
        x, y, z = pose_dict["position"]
        qx, qy, qz, qw = pose_dict["orientation_xyzw"]
        msg.pose.position, msg.pose.orientation = Point(x=x, y=y, z=z), Quaternion(x=qx, y=qy, z=qz, w=qw)
        return msg

    def _funnel(self, grasps):
        """How many grasps survived each stage so far: SBG's own counts, then this node's."""
        f = {}
        try:
            sbg = json.loads((self.live_dir / "grasps_sbg.json").read_text())
            for key in ("n_raw", "n_after_nms", "n_collision_free", "n_empty", "n_accepted"):
                if sbg.get(key) is not None:
                    f[key[2:]] = sbg[key]
        except (OSError, ValueError):
            pass
        reasons = [g["recommendation"] for g in grasps]
        f.update(unseen_side=reasons.count("approach_from_unseen_side"),
                 not_on_target=reasons.count("not_on_target"),
                 executable=sum(g["executable"] for g in grasps))
        return f

    def _publish(self, grasps, frame, obstacles):
        """Publish the executable poses, the best grasp, the planner's candidates (with the scene) and the markers,
        all with one stamp so the sequencer can match the candidates to the best grasp."""
        now = self.get_clock().now().to_msg()
        pa = PoseArray()
        pa.header.frame_id, pa.header.stamp = frame, now
        pa.poses = [self._pose_msg(g["grasp_pose"], frame, now).pose for g in grasps if g["executable"]]
        self.pose_pub.publish(pa)

        i = best_index(grasps)
        best, pre = PoseStamped(), PoseStamped()
        best.header.stamp = pre.header.stamp = now      # frame_id "" means "nothing executable"
        width, best_json = Float64(data=-1.0), String(data="null")
        if i is not None:
            g = grasps[i]
            best, pre = self._pose_msg(g["grasp_pose"], frame, now), self._pose_msg(g["pregrasp_pose"], frame, now)
            width.data = -1.0 if g["width_m"] is None else float(g["width_m"])
            best_json.data = json.dumps({**g, "index": i})
        self.best_pub.publish(best)
        self.pregrasp_pub.publish(pre)
        self.width_pub.publish(width)
        self.best_json_pub.publish(best_json)
        self.candidates_pub.publish(String(data=json.dumps({
            "frame_id": frame,
            "stamp": now.sec + now.nanosec * 1e-9,     # same stamp as grasp_pose_camera
            "best_index": i,
            "candidates": [{"index": j, "source": g["source"], "width_m": g["width_m"],
                            "confidence": confidence(g), "grasp_pose": g["grasp_pose"],
                            "pregrasp_pose": g["pregrasp_pose"], "instance": g.get("instance"),
                            "transparent": g.get("transparent")}
                           for j, g in enumerate(grasps) if g["executable"]],
            "funnel": self._funnel(grasps),
            **({} if obstacles is None else {"obstacles": obstacles})})))

        arr = MarkerArray()
        for k, g in enumerate(grasps):
            c = np.array(g["grasp_pose"]["position"])
            R = quat_to_rot(*g["grasp_pose"]["orientation_xyzw"])
            alpha = 0.9 if g["executable"] else 0.25
            for j, (axis, rgb, ns) in enumerate(((R[:, 2], (0.2, 0.4, 1.0), "approach"),
                                                 (R[:, 1], (0.2, 1.0, 0.3), "jaw"))):
                length = 0.05 if j == 0 else (g["width_m"] or 0.0) / 2
                tail, head = c - axis * length, (c if j == 0 else c + axis * length)
                m = Marker()
                m.header.frame_id, m.header.stamp = frame, now
                m.ns, m.id, m.type, m.action = f"grasp_{ns}", k, Marker.ARROW, Marker.ADD
                m.scale.x, m.scale.y, m.scale.z = 0.004, 0.008, 0.0
                m.color.r, m.color.g, m.color.b = rgb
                m.color.a = alpha
                m.points = [Point(x=float(tail[0]), y=float(tail[1]), z=float(tail[2])),
                            Point(x=float(head[0]), y=float(head[1]), z=float(head[2]))]
                m.lifetime.sec = 10
                arr.markers.append(m)
            t = Marker()
            t.header.frame_id, t.header.stamp = frame, now
            t.ns, t.id, t.type, t.action = "grasp_pose_text", k, Marker.TEXT_VIEW_FACING, Marker.ADD
            t.pose.position = Point(x=float(c[0]), y=float(c[1]), z=float(c[2]) - 0.04)
            t.pose.orientation.w = 1.0
            t.scale.z = 0.018
            t.color.r = t.color.g = t.color.b = 1.0
            t.color.a = 1.0 if g["executable"] else 0.4
            w = "?" if g["width_m"] is None else f"{g['width_m'] * 1000:.0f}mm"
            t.text = f"{g['label']} {g['source']} {w}" + ("" if g["executable"] else f" [{g['recommendation']}]")
            t.lifetime.sec = 10
            arr.markers.append(t)
        self.marker_pub.publish(arr)

    def _handle(self, request, response):
        """Service: find the targets, build the poses, write grasp_poses.json and the stage record, then publish."""
        t0 = time.time()
        try:
            objects = self._scene_objects()
            grasps, frame, xform = self._build(objects)
            if not grasps:
                raise RuntimeError(f"no grasps built from {self.live_dir}: the detector proposed nothing "
                                   f"(check the SAM 3 grasp prompt / sam3_meta_all.json)")
            best = best_index(grasps)
            found = self._objects(objects)
            payload = {"grasps": grasps, "best_index": best, "best": None if best is None else grasps[best],
                       "objects": found, "table": self.last_table, "seg": self.last_seg,
                       "frame_id": frame, "transformed": xform is not None, "source": self.source,
                       "approach_offset_m": self.approach_offset_m}
            if xform is None and self.base_frame != self.camera_frame:
                payload["warning"] = f"'{self.base_frame}' not in TF; poses are in the camera frame"
            settings = {"source": self.source, "base_frame": self.base_frame, "camera_frame": self.camera_frame,
                        "approach_offset_m": self.approach_offset_m, "max_aperture_m": self.max_aperture_m,
                        "require_target": self.require_target, "target_dilate_px": self.target_dilate_px,
                        "targets": self.targets, "transparent_mask": self.transparent_mask,
                        "depth_completed": self.depth_completed,
                        **({"target_mask": self.target_mask, "seg_min_area_m2": self.seg_min_area_m2}
                           if self.targets == "depth" else
                           {"graspable_targets": self.graspable_targets and self.targets == "prompt"}),
                        "blob_depth": self.blob_depth,
                        "blob_min_height_m": self.blob_min_height_m, "blob_min_area_m2": self.blob_min_area_m2,
                        "blob_min_width_m": self.blob_min_width_m, "blob_exclude_px": self.blob_exclude_px}
            stamp(payload, "grasp_poses", settings)
            (self.live_dir / "grasp_poses.json").write_text(json.dumps(payload, indent=2))
            record_stage(self.live_dir, "grasp_poses", settings, seconds=time.time() - t0,
                         extra={"n_poses": len(grasps), "transformed": xform is not None,
                                "n_executable": sum(g["executable"] for g in grasps),
                                "n_unseen_side": sum(g["recommendation"] == "approach_from_unseen_side"
                                                     for g in grasps),
                                "n_not_on_target": sum(g["recommendation"] == "not_on_target" for g in grasps),
                                "n_objects_transparent": sum(o["transparent"] for o in found),
                                "n_objects_opaque": sum(not o["transparent"] for o in found),
                                "n_objects_depth": sum(o.get("source") == "depth" for o in found),
                                # transparent targets ReMake did not complete (e.g. mask:=sam3 missed them)
                                "n_transparent_not_remade": sum(o["transparent"] and o.get("remade_frac", 1.0) < 0.5
                                                                for o in found),
                                "n_seg_specks": (self.last_seg or {}).get("specks_dropped"),
                                "n_executable_opaque": sum(g["executable"] and g["transparent"] is False
                                                           for g in grasps)})
            self._publish(grasps, frame, self._obstacles(frame, xform, objects))
            response.success = True
            response.message = json.dumps({**payload, "timing_s": round(time.time() - t0, 3)})
            self.get_logger().info(f"{len(grasps)} poses ({sum(g['executable'] for g in grasps)} executable) "
                                   f"in {frame}, best={'none' if best is None else '#%d' % best}")
        except Exception as exc:  # noqa: BLE001
            response.success, response.message = False, f"{type(exc).__name__}: {exc}"
            self.get_logger().error(response.message)
        return response


def main():
    run_node(GraspPoseNode)


if __name__ == "__main__":
    main()
